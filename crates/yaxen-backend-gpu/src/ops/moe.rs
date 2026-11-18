//! A mixture-of-experts layer: the router's choice of experts per token, the experts'
//! products for each (token, expert) pair with the integer GEMV over the expert's rows of
//! the stacked matrices, and their weighted sum with the shared expert's output.

use crate::commands::grid;
use crate::kernels::KernelId;
use crate::{Gpu, Tensor, Weight};

/// Activation planes of the experts' GEMVs (int16, as the decode GEMV).
const PLANES: usize = 2;

/// Pairs of a tile (the rows of the tiled GEMV), and the passes from which rows are tiled
/// (fewer take one GEMV row per pair: few of their pairs share an expert).
const TILE: usize = 8;
const TILED_ROWS: usize = 16;

/// The integer GEMM from `GEMM_PAIRS` pairs per expert on average, over tiles of `BIG` pairs
/// of one expert (`gemm_int`'s 8 rows a lane, 16 groups of lanes) and the rest of each
/// expert's pairs in tiles of 32 (4 rows, 8 groups). Gemma 4's routing is skewed: in a
/// pass of 512 rows a few experts take 400 to 500 pairs and half of them under 6 (HISTORY
/// 8.42; small tiles of 64 or 128 were slower, their many rows past the expert's last).
const GEMM_PLANES: usize = 1;
const GEMM_PAIRS: usize = 24;
const BIG: usize = 128;

/// A mixture-of-experts layer's weights and choices (`yaxen_qwen35::MoeWeights`).
pub struct MoeArgs<'a> {
    pub router: &'a Weight,
    pub gate_up: &'a Weight,
    pub down: &'a Weight,
    pub experts: usize,
    pub used: usize,
    /// GELU in place of SiLU.
    pub gelu: bool,
    /// A factor per expert on its output, `[experts]` f32.
    pub expert_scale: Option<&'a crate::Buf>,
    /// The router's last row is the shared expert's gate.
    pub shared_gate: bool,
}

impl Gpu {
    /// See `yaxen_qwen35::QwenOps::moe`: `router` `[experts + 1, h]`, `gate_up`
    /// `[experts * 2 ff, h]`, `down` `[experts * h, ff]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe(
        &mut self,
        x: &Tensor,
        router_x: &Tensor,
        w: &MoeArgs,
        shared: Option<&Tensor>,
        gemv: crate::Gemv,
    ) -> Tensor {
        let &MoeArgs { router, gate_up, down, experts, used, gelu, expert_scale, shared_gate } = w;
        let (rows, h) = (x.rows, x.cols);
        let (gu, dn) = (gate_up.matrix(), down.matrix());
        let ff = dn.k;
        assert_eq!((gu.n, gu.k, dn.n), (experts * 2 * ff, h, experts * h), "expert matrices of other shapes");
        assert!(
            gu.fmt.gemv_int().is_some() && dn.fmt.gemv_int().is_some(),
            "experts in a format the integer GEMV reads"
        );
        let logits = self.matmul(router_x, router, gemv);
        let pairs = rows * used;
        let ids = self.tensor(pairs, 1);
        let wts = self.tensor(pairs + rows, 1);
        let flags = expert_scale.is_some() as u32 | (shared_gate as u32) << 1;
        self.dispatch(
            KernelId::MoeRoute,
            &[ids.buf(), wts.buf(), logits.buf(), expert_scale.unwrap_or(logits.buf())],
            &[experts as u32, used as u32, logits.cols as u32, rows as u32, flags],
            (1, rows as u32),
        );
        let rw = self.tuning.gemvi_rows;
        let act = self.tensor(pairs, ff);
        let mut yd = self.tensor(pairs, h);
        let mut pinv: Option<Tensor> = None;
        let bind = |m: &crate::Matrix| m.bufs(crate::steps::Layout::Decode).cloned().collect::<Vec<_>>();
        // (16 lanes a row of the down projections where they have at most 16 blocks: 32 would
        // leave half of them idle)
        if rows < TILED_ROWS {
            // One row per pair: each pair reads its expert's rows.
            let gpp = ff.div_ceil(4 * rw);
            let k = KernelId::GemvMoe { fmt: gu.fmt, planes: PLANES, rw, glu: true, tile: 0, half: false, gelu };
            let imm = [ff, h, 1, 0, 2 * ff, used, gpp, pairs].map(|v| v as u32);
            let w = bind(gu);
            let bufs = [act.buf(), x.buf()].into_iter().chain(&w).chain([ids.buf()]).collect::<Vec<_>>();
            self.dispatch_matmul(k, &bufs, &imm, grid((pairs * gpp) as u32), (gu.n, gu.k));
            let half = ff <= 512;
            let gpp = h.div_ceil(if half { 16 } else { 8 } * rw);
            let k = KernelId::GemvMoe { fmt: dn.fmt, planes: PLANES, rw, glu: false, tile: 0, half, gelu: false };
            let imm = [h, ff, 1, 0, h, 1, gpp, pairs].map(|v| v as u32);
            let w = bind(dn);
            let bufs = [yd.buf(), act.buf()].into_iter().chain(&w).chain([ids.buf()]).collect::<Vec<_>>();
            self.dispatch_matmul(k, &bufs, &imm, grid((pairs * gpp) as u32), (dn.n, dn.k));
        } else if pairs >= GEMM_PAIRS * experts && gu.fmt.gemm_int().is_some() && dn.fmt.gemm_int().is_some() {
            let (yg, p) = self.moe_gemm(x, gu, dn, (experts, used, ff, gelu), &ids);
            (yd, pinv) = (yg, Some(p));
        } else {
            // The pairs grouped by expert into tiles of `TILE`: a tile reads its expert's rows
            // once for all its pairs.
            assert!(experts <= 1024, "{experts} experts");
            let most = pairs.div_ceil(TILE) + experts;
            let tab = self.tensor(1 + most * (TILE + 1), 1);
            let unused = self.tensor(pairs, 1);
            self.dispatch(
                KernelId::MoeTiles { tile: TILE },
                &[tab.buf(), ids.buf(), unused.buf()],
                &[experts as u32, pairs as u32],
                (1, 1),
            );
            let quant = |g: &mut Gpu, src: &Tensor, fmt: crate::Format| {
                let k = src.cols;
                let xq = g.tensor(src.rows, PLANES * k / 4);
                let xs = g.tensor(src.rows, k / 8);
                let xmode = fmt.gemv_int().unwrap().xmode;
                g.dispatch(
                    KernelId::XquantRows { planes: PLANES },
                    &[xq.buf(), src.buf(), xs.buf()],
                    &[k as u32, src.rows as u32, xmode, 0],
                    grid((src.rows * (k / 32)).div_ceil(64) as u32),
                );
                (xq, xs)
            };
            let (xq, xs) = quant(self, x, gu.fmt);
            let gpp = ff.div_ceil(4 * rw);
            let k = KernelId::GemvMoe { fmt: gu.fmt, planes: PLANES, rw, glu: true, tile: TILE, half: false, gelu };
            let imm = [ff, h, TILE, 0, 2 * ff, used, gpp, pairs].map(|v| v as u32);
            let w = bind(gu);
            let bufs = [act.buf(), xq.buf()].into_iter().chain(&w).chain([xs.buf(), tab.buf()]).collect::<Vec<_>>();
            self.dispatch_matmul(k, &bufs, &imm, grid((most * gpp) as u32), (gu.n, gu.k));
            let (aq, as_) = quant(self, &act, dn.fmt);
            let half = ff <= 512;
            let gpp = h.div_ceil(if half { 16 } else { 8 } * rw);
            let k = KernelId::GemvMoe { fmt: dn.fmt, planes: PLANES, rw, glu: false, tile: TILE, half, gelu: false };
            let imm = [h, ff, TILE, 0, h, 1, gpp, pairs].map(|v| v as u32);
            let w = bind(dn);
            let bufs = [yd.buf(), aq.buf()].into_iter().chain(&w).chain([as_.buf(), tab.buf()]).collect::<Vec<_>>();
            self.dispatch_matmul(k, &bufs, &imm, grid((most * gpp) as u32), (dn.n, dn.k));
        }
        self.rec.account(2.0 * (pairs * 3 * ff * h) as f64);
        let out = self.tensor(rows, h);
        self.dispatch(
            KernelId::MoeCombine,
            &[out.buf(), yd.buf(), wts.buf(), shared.unwrap_or(x).buf(), pinv.as_ref().unwrap_or(&wts).buf()],
            &[h as u32, used as u32, rows as u32, shared.is_some() as u32, pinv.is_some() as u32],
            (h.div_ceil(256) as u32, rows as u32),
        );
        out
    }

    /// The experts' products on the integer GEMM (int8 activations, as the prefill GEMM)
    /// over tiles of pairs of one expert: an expert's pairs fill big tiles (`BIG` rows,
    /// the GEMM's widest), the rest tiles of 32 (`MOE_TILES_GEMM`); `[rows, h]` and each pair's
    /// row in it. (The routing is skewed: in a pass of Gemma 4's 512 rows a few experts take
    /// 400 to 500 pairs and half of them under 6, HISTORY 8.42.)
    fn moe_gemm(
        &mut self,
        x: &Tensor,
        gu: &crate::Matrix,
        dn: &crate::Matrix,
        (experts, used, ff, gelu): (usize, usize, usize, bool),
        ids: &Tensor,
    ) -> (Tensor, Tensor) {
        let (pairs, h) = (ids.rows, x.cols);
        assert!(experts <= 1024, "{experts} experts");
        // (at most this many entries of 32 rows: each expert's pairs fill all but one)
        let ne = pairs.div_ceil(32) + experts;
        let trows = ne * 32;
        let tab = self.tensor(2 + ne * 33, 1);
        let pinv = self.tensor(pairs, 1);
        self.dispatch(
            KernelId::MoeTilesGemm { big: BIG / 32 },
            &[tab.buf(), ids.buf(), pinv.buf()],
            &[experts as u32, pairs as u32, ne as u32],
            (1, 1),
        );
        // The rows rounded for the GEMM (`gemm_int::xquant_source`'s layout, rows padded to
        // 128), gathered from `src` through the table (`gather`) or as they are.
        let quant = |g: &mut Gpu, src: &Tensor, fmt: crate::Format, gather: bool, div: usize| {
            let k = src.cols;
            let padded = trows.div_ceil(128) * 128;
            let xq = g.tensor(padded, GEMM_PLANES * k / 4);
            let xs = g.tensor(padded, k / 8);
            let xmode = fmt.gemm_int().unwrap().xmode;
            let mut bufs = vec![xq.buf(), src.buf(), xs.buf()];
            if gather {
                bufs.push(tab.buf());
            }
            g.dispatch(
                KernelId::XquantMoe { planes: GEMM_PLANES, tile: if gather { 32 } else { 0 } },
                &bufs,
                &[k as u32, trows as u32, xmode, div as u32, ne as u32, (BIG / 32) as u32],
                grid(((padded / 4) * (k / 32)).div_ceil(64) as u32),
            );
            (xq, xs)
        };
        let gemm = |g: &mut Gpu, m: &crate::Matrix, (xq, xs): &(Tensor, Tensor), n: usize| {
            let y = g.tensor(trows, n);
            let bufs: Vec<_> = [y.buf(), xq.buf()]
                .into_iter()
                .chain(m.bufs(crate::steps::Layout::Prefill))
                .chain([xs.buf(), tab.buf()])
                .collect();
            // (the big tiles, then the small ones from row `32 sb`)
            // (the big tiles from entry 0 up, then the small ones from entry `ne - 1` down)
            for (tn, groups, r0, most, cnt) in [(BIG / 16, 16, 0, pairs / BIG, 0), (4, 8, 32 * (ne - 1), ne, 1)] {
                if most == 0 {
                    continue;
                }
                let k = KernelId::GemmMoe { fmt: m.fmt, planes: GEMM_PLANES, tn, groups };
                let imm = [n, m.k, trows, r0, n, cnt].map(|v| v as u32);
                g.dispatch_matmul(k, &bufs, &imm, (n.div_ceil(64) as u32, most as u32), (m.n, m.k));
            }
            y
        };
        let xq = quant(self, x, gu.fmt, true, used);
        let gup = gemm(self, gu, &xq, 2 * ff);
        let act = if gelu { self.gelu_glu(&gup) } else { self.swiglu(&gup) };
        let aq = quant(self, &act, dn.fmt, false, 1);
        (gemm(self, dn, &aq, h), pinv)
    }
}
