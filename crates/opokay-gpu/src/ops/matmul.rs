//! Matrix products: [`steps`] says which dispatches one takes, and `record` records
//! them.

use crate::commands::grid;
use crate::dev::Buf;
use crate::kernels::KernelId;
use crate::msl::GluAct;
use crate::plan::MatmulCase;
use crate::steps::{self, Binds, MatmulSteps};
use crate::{Gemv, Gpu, Matrix, Tensor, Weight};

impl Gpu {
    /// Whether `msl::gemv2` gives a row the same bits alone (the scalar kernel) and in
    /// passes of 8 and 16 rows (simdgroup matrices), on a Q8_0 matrix of varied values.
    /// The matrix kernel relies on the device multiplying 8x8 matrices as an `fma` chain
    /// in order, measured on the M2 only; a device that does not is left without gemv2.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gemv2_rows_agree(&mut self) -> bool {
        let (n, k, t) = (40, 512, 16);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut bytes = Vec::with_capacity(n * k / 32 * 34);
        for _ in 0..n * k / 32 {
            let d = half::f16::from_f32((1 + next() % 1000) as f32 * 1e-4);
            bytes.extend_from_slice(&d.to_le_bytes());
            bytes.extend((0..32).map(|_| next() as u8));
        }
        let x: Vec<f32> = (0..t * k)
            .map(|_| {
                let r = next();
                let v = (r >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                v * (1u64 << (r % 16)) as f32
            })
            .collect();
        let Some(m) = self.load_ggml(opokay_core::ggml::GgmlType::Q8_0, &bytes, n, k) else { return false };
        // (gemv2 itself, whatever the plan would take)
        let run = |g: &mut Gpu, r0: usize, rows: usize| {
            let xt = g.tensor(rows, k);
            g.rec.dev.write(xt.buf(), 0, bytemuck::cast_slice(&x[r0 * k..(r0 + rows) * k]));
            let case = MatmulCase { t: rows, n, k, fmt: m.fmt, gemm: g.gemm, gemv: Gemv::F32 };
            let pieces = crate::plan::gemv2_pieces(0, rows, None, &g.tuning.apple, m.fmt);
            let y = g.record(&xt, &m, &steps::of_pieces(&case, &pieces));
            g.to_host(&y)
        };
        let all = run(self, 0, t);
        let eight = run(self, 8, 8);
        let ones: Vec<f32> = [0, 9, 15].iter().flat_map(|&r| run(self, r, 1)).collect();
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits());
        same(&eight, &all[8 * n..])
            && [0, 9, 15].iter().enumerate().all(|(i, &r)| same(&ones[i * n..(i + 1) * n], &all[r * n..(r + 1) * n]))
    }

    /// `x · w^T`; passes of up to 16 rows (and more where the integer GEMVs win) take
    /// the kernels `gemv` says.
    pub(crate) fn matmul(&mut self, x: &Tensor, w: &Weight, gemv: Gemv) -> Tensor {
        let m = w.matrix();
        assert_eq!(x.cols, m.k, "matmul inner dim");
        let steps = steps::matmul(&self.case(x, m, gemv), &self.caps, &self.tuning);
        self.record(x, m, &steps)
    }

    /// `x · w^T` for each of `ws`: the products that round the rows of `x` the same way take
    /// the integer planes of the first one's rounding (the same bits as each alone).
    pub(crate) fn matmul_many(&mut self, x: &Tensor, ws: &[&Weight], gemv: Gemv) -> Vec<Tensor> {
        let mut shared: Option<(steps::Quantize, Tensor, Tensor)> = None;
        let mut out = Vec::with_capacity(ws.len());
        for w in ws {
            let m = w.matrix();
            assert_eq!(x.cols, m.k, "matmul inner dim");
            let steps = steps::matmul(&self.case(x, m, gemv), &self.caps, &self.tuning);
            let y = match steps.quantize {
                Some(q) => {
                    if !matches!(&shared, Some((sq, ..)) if *sq == q) {
                        let xq = self.tensor(q.rows, q.planes * m.k / 4);
                        let xs = self.tensor(q.rows, m.k / 8);
                        self.dispatch(q.kernel, &[xq.buf(), x.buf(), xs.buf()], &q.imm, q.groups);
                        shared = Some((q, xq, xs));
                    }
                    let (_, xq, xs) = shared.as_ref().expect("the planes just made");
                    self.record_planes(x, m, &steps, Some((xq, xs)))
                }
                None => self.record(x, m, &steps),
            };
            out.push(y);
        }
        out
    }

    /// [`Gpu::matmul`] with each row's result as it is alone, whatever the other rows of the
    /// pass (the f32 GEMV of `gemv_f32` up to 16 rows, kept for the small routers of the
    /// mixtures of experts: on the other f32 kernels a row's bits change with the pass, and a
    /// router's with them the experts and the rest; HISTORY 8.54).
    pub(crate) fn matmul_rows_alone(&mut self, x: &Tensor, w: &Weight, gemv: Gemv) -> Tensor {
        let m = w.matrix();
        assert_eq!(x.cols, m.k, "matmul inner dim");
        let tuning = self.rows_alone_tuning();
        let steps = steps::matmul(&self.case(x, m, gemv), &self.caps, &tuning);
        self.record(x, m, &steps)
    }

    /// The tuning of [`Gpu::matmul_rows_alone`].
    pub(crate) fn rows_alone_tuning(&self) -> crate::device::Tuning {
        let mut t = self.tuning.clone();
        t.gemv_f32 = true;
        t
    }

    /// `act(gate) * up` of `x · w^T` for a fused gate/up matrix.
    pub(crate) fn matmul_glu(&mut self, x: &Tensor, w: &Weight, gemv: Gemv, act: GluAct) -> Tensor {
        let m = w.matrix();
        assert_eq!(x.cols, m.k, "matmul inner dim");
        match steps::glu(&self.case(x, m, gemv), &self.caps, &self.tuning, act) {
            Some(steps) => self.record(x, m, &steps),
            None => {
                let gu = self.matmul(x, w, gemv);
                match act {
                    GluAct::Silu => self.swiglu(&gu),
                    GluAct::Gelu => self.gelu_glu(&gu),
                }
            }
        }
    }

    /// `down · act(gate_up · x)`: the product, the GLU and the product. Where both take the
    /// integer GEMM (one plane) the first one does the GLU and the rounding for the second at
    /// its end (as the experts' do): the `[rows, 2 ff]` product, the GLU's `[rows, ff]` and
    /// their rounding are not written and read.
    pub(crate) fn mlp_glu(&mut self, x: &Tensor, gate_up: &Weight, down: &Weight, gemv: Gemv, act: GluAct) -> Tensor {
        let (g, d) = (gate_up.matrix(), down.matrix());
        assert_eq!(x.cols, g.k, "matmul inner dim");
        assert_eq!(g.n, 2 * d.k, "a fused gate/up matrix");
        let cg = self.case(x, g, gemv);
        let cd = MatmulCase { t: x.rows, n: d.n, k: d.k, fmt: d.fmt, gemm: self.gemm, gemv };
        if !crate::plan::glu_gemm(&cg, &cd, &self.caps, &self.tuning) {
            let m = self.matmul_glu(x, gate_up, gemv, act);
            return self.matmul(&m, down, gemv);
        }
        let (t, ff) = (x.rows, d.k);
        // (the rows rounded as the first product does)
        let first = steps::matmul(&cg, &self.caps, &self.tuning);
        let q = first.quantize.expect("the integer GEMM rounds its rows");
        let xq = self.tensor(q.rows, q.planes * g.k / 4);
        let xs = self.tensor(q.rows, g.k / 8);
        self.dispatch(q.kernel, &[xq.buf(), x.buf(), xs.buf()], &q.imm, q.groups);
        // (the product with the GLU, over the tiles of the integer GEMM, into the planes `down` reads)
        let padded = t.div_ceil(128) * 128;
        let (yq, ys) = (self.tensor(padded, ff / 4), self.tensor(padded, ff / 8));
        let xmode = d.fmt.gemm_int().expect("an integer GEMM format").xmode;
        let tail = !(g.k / 32).is_multiple_of(crate::gemm_int::KC);
        let glu = if act == GluAct::Gelu { 2 } else { 1 };
        for (tn, r0, tiles) in crate::plan::gemm_int_tiles(t) {
            let bufs: Vec<&Buf> = [yq.buf(), xq.buf()]
                .into_iter()
                .chain(g.bufs(steps::Layout::Prefill))
                .chain([xs.buf(), ys.buf()])
                .collect();
            let imm = [ff, g.k, t, r0, xmode as usize].map(|v| v as u32);
            self.dispatch_matmul(
                KernelId::GemmGlu { fmt: g.fmt, tn, glu, tail },
                &bufs,
                &imm,
                ((ff / 32) as u32, tiles as u32),
                (g.n, g.k),
            );
        }
        self.rec.account(first.flops);
        let second = steps::matmul(&cd, &self.caps, &self.tuning);
        self.record_planes(x, d, &second, Some((&yq, &ys)))
    }

    /// Row `r` of `x` times the weight rows `ids[r c .. (r + 1) c]` of `w` (`c = ids.len() /
    /// x.rows`): a two-stage head's exact logits of its candidates, read back. On gemv2's
    /// gather kernel, with the arithmetic of a 1-row pass; `None` where it does not read `w`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gathered_logits(&mut self, x: &Tensor, w: &Weight, ids: &[u32]) -> Option<Vec<f32>> {
        let Weight::Matrix(m) = w else { return None };
        let a = &self.tuning.apple;
        let reads = crate::msl::gemv2_reads(m.fmt) && m.fmt != crate::Format::Q4;
        if !(self.caps.msl && a.gemv2 && a.gather_head && reads && m.k.is_multiple_of(32)) || ids.is_empty() {
            return None;
        }
        let (t, c) = (x.rows, ids.len() / x.rows);
        assert_eq!(ids.len(), t * c, "as many candidates for each row");
        assert_eq!(x.cols, m.k, "matmul inner dim");
        let it = self.tensor(t, c);
        self.rec.dev.write(it.buf(), 0, bytemuck::cast_slice(ids));
        let y = self.tensor(t, c);
        let groups = grid(c.div_ceil(4 * 2) as u32);
        for r in 0..t {
            let bufs: Vec<&crate::dev::Buf> =
                [y.buf(), x.buf()].into_iter().chain(m.bufs(crate::steps::Layout::Decode)).chain([it.buf()]).collect();
            self.dispatch_matmul(
                KernelId::Gemv2Gather(m.fmt),
                &bufs,
                &[c as u32, m.k as u32, 1, r as u32],
                groups,
                (c, m.k),
            );
        }
        Some(self.to_host(&y))
    }

    fn case(&self, x: &Tensor, m: &Matrix, gemv: Gemv) -> MatmulCase {
        MatmulCase { t: x.rows, n: m.n, k: m.k, fmt: m.fmt, gemm: self.gemm, gemv }
    }

    /// Records `steps` on `x` and `m`, into a new output.
    fn record(&mut self, x: &Tensor, m: &Matrix, steps: &MatmulSteps) -> Tensor {
        self.record_planes(x, m, steps, None)
    }

    /// [`Gpu::record`], with the rows' integer planes `given` (a GEMM's output of them, in the
    /// layout of `quantize`) in place of rounding `x`.
    fn record_planes(
        &mut self,
        x: &Tensor,
        m: &Matrix,
        steps: &MatmulSteps,
        given: Option<(&Tensor, &Tensor)>,
    ) -> Tensor {
        let y = self.tensor_padded(steps.rows, steps.cols, steps.out_rows);
        let made = match (given, steps.quantize) {
            (None, Some(q)) => {
                let xq = self.tensor(q.rows, q.planes * m.k / 4);
                let xs = self.tensor(q.rows, m.k / 8);
                self.dispatch(q.kernel, &[xq.buf(), x.buf(), xs.buf()], &q.imm, q.groups);
                Some((xq, xs))
            }
            _ => None,
        };
        let planes = given.or(made.as_ref().map(|(xq, xs)| (xq, xs)));
        for d in &steps.dispatches {
            let bufs: Vec<&Buf> = match (d.binds, planes) {
                (Binds::Rows(layout), _) => [y.buf(), x.buf()].into_iter().chain(m.bufs(layout)).collect(),
                (Binds::Planes(layout), Some((xq, xs))) => {
                    [y.buf(), xq.buf()].into_iter().chain(m.bufs(layout)).chain([xs.buf()]).collect()
                }
                (Binds::Planes(_), None) => unreachable!("the steps of integer planes quantize first"),
            };
            self.dispatch_matmul(d.kernel, &bufs, &d.imm, d.groups, (m.n, m.k));
        }
        self.rec.account(steps.flops);
        y
    }

    pub(crate) fn swiglu(&mut self, x: &Tensor) -> Tensor {
        let inter = x.cols / 2;
        let y = self.tensor(x.rows, inter);
        let total = x.rows * inter;
        self.dispatch(
            KernelId::Swiglu,
            &[y.buf(), x.buf()],
            &[inter as u32, total as u32],
            grid(total.div_ceil(256) as u32),
        );
        y
    }

    /// `gelu(gate) * up` of rows `[gate | up]`.
    pub(crate) fn gelu_glu(&mut self, x: &Tensor) -> Tensor {
        let inter = x.cols / 2;
        let y = self.tensor(x.rows, inter);
        let total = x.rows * inter;
        self.dispatch(
            KernelId::GeluGlu,
            &[y.buf(), x.buf()],
            &[inter as u32, total as u32],
            grid(total.div_ceil(256) as u32),
        );
        y
    }
}
