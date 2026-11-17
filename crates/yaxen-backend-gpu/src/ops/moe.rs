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

impl Gpu {
    /// See `yaxen_qwen35::QwenOps::moe`: `router` `[experts + 1, h]`, `gate_up`
    /// `[experts * 2 ff, h]`, `down` `[experts * h, ff]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe(
        &mut self,
        x: &Tensor,
        router: &Weight,
        gate_up: &Weight,
        down: &Weight,
        experts: usize,
        used: usize,
        shared: &Tensor,
        gemv: crate::Gemv,
    ) -> Tensor {
        let (rows, h) = (x.rows, x.cols);
        let (gu, dn) = (gate_up.matrix(), down.matrix());
        let ff = dn.k;
        assert_eq!((gu.n, gu.k, dn.n), (experts * 2 * ff, h, experts * h), "expert matrices of other shapes");
        assert!(
            gu.fmt.gemv_int().is_some() && dn.fmt.gemv_int().is_some(),
            "experts in a format the integer GEMV reads"
        );
        let logits = self.matmul(x, router, gemv);
        let pairs = rows * used;
        let ids = self.tensor(pairs, 1);
        let wts = self.tensor(pairs + rows, 1);
        self.dispatch(
            KernelId::MoeRoute,
            &[ids.buf(), wts.buf(), logits.buf()],
            &[experts as u32, used as u32, logits.cols as u32, rows as u32],
            (1, rows as u32),
        );
        let rw = self.tuning.gemvi_rows;
        let act = self.tensor(pairs, ff);
        let yd = self.tensor(pairs, h);
        let bind = |m: &crate::Matrix| m.bufs(crate::steps::Layout::Decode).cloned().collect::<Vec<_>>();
        // (16 lanes a row of the down projections where they have at most 16 blocks: 32 would
        // leave half of them idle)
        if rows < TILED_ROWS {
            // One row per pair: each pair reads its expert's rows.
            let gpp = ff.div_ceil(4 * rw);
            let k = KernelId::GemvMoe { fmt: gu.fmt, planes: PLANES, rw, glu: true, tile: 0, half: false };
            let imm = [ff, h, 1, 0, 2 * ff, used, gpp, pairs].map(|v| v as u32);
            let w = bind(gu);
            let bufs = [act.buf(), x.buf()].into_iter().chain(&w).chain([ids.buf()]).collect::<Vec<_>>();
            self.dispatch_matmul(k, &bufs, &imm, grid((pairs * gpp) as u32), (gu.n, gu.k));
            let half = ff <= 512;
            let gpp = h.div_ceil(if half { 16 } else { 8 } * rw);
            let k = KernelId::GemvMoe { fmt: dn.fmt, planes: PLANES, rw, glu: false, tile: 0, half };
            let imm = [h, ff, 1, 0, h, 1, gpp, pairs].map(|v| v as u32);
            let w = bind(dn);
            let bufs = [yd.buf(), act.buf()].into_iter().chain(&w).chain([ids.buf()]).collect::<Vec<_>>();
            self.dispatch_matmul(k, &bufs, &imm, grid((pairs * gpp) as u32), (dn.n, dn.k));
        } else {
            // The pairs grouped by expert into tiles of `TILE`: a tile reads its expert's rows
            // once for all its pairs.
            assert!(experts <= 1024, "{experts} experts");
            let most = pairs.div_ceil(TILE) + experts;
            let tab = self.tensor(1 + most * (TILE + 1), 1);
            self.dispatch(
                KernelId::MoeTiles { tile: TILE },
                &[tab.buf(), ids.buf()],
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
            let k = KernelId::GemvMoe { fmt: gu.fmt, planes: PLANES, rw, glu: true, tile: TILE, half: false };
            let imm = [ff, h, TILE, 0, 2 * ff, used, gpp, pairs].map(|v| v as u32);
            let w = bind(gu);
            let bufs = [act.buf(), xq.buf()].into_iter().chain(&w).chain([xs.buf(), tab.buf()]).collect::<Vec<_>>();
            self.dispatch_matmul(k, &bufs, &imm, grid((most * gpp) as u32), (gu.n, gu.k));
            let (aq, as_) = quant(self, &act, dn.fmt);
            let half = ff <= 512;
            let gpp = h.div_ceil(if half { 16 } else { 8 } * rw);
            let k = KernelId::GemvMoe { fmt: dn.fmt, planes: PLANES, rw, glu: false, tile: TILE, half };
            let imm = [h, ff, TILE, 0, h, 1, gpp, pairs].map(|v| v as u32);
            let w = bind(dn);
            let bufs = [yd.buf(), aq.buf()].into_iter().chain(&w).chain([as_.buf(), tab.buf()]).collect::<Vec<_>>();
            self.dispatch_matmul(k, &bufs, &imm, grid((most * gpp) as u32), (dn.n, dn.k));
        }
        self.rec.account(2.0 * (pairs * 3 * ff * h) as f64);
        let out = self.tensor(rows, h);
        self.dispatch(
            KernelId::MoeCombine,
            &[out.buf(), yd.buf(), wts.buf(), shared.buf()],
            &[h as u32, used as u32, rows as u32],
            (h.div_ceil(256) as u32, rows as u32),
        );
        out
    }
}
