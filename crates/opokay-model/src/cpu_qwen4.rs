//! Qwen4 on the CPU: hyper-connections, the PLE layer and the indexed attention, in plain loops
//! that follow HF's `modeling_qwen4_moe.py` (`tests/qwen4.rs` checks them against it).

use opokay_core::PAGE;
use rayon::prelude::*;

use crate::backend::{HcWeights, IndexerWeights, PleWeights, Qkv, Qwen4Ops, QwenOps};
use crate::cpu::{Cpu, PleState, Store, Tensor, Weight, attend_set, ensure_len, rope_neox, rope_table, tensor};
use crate::ops::{dot, matmul, rmsnorm_row, sigmoid, silu};

/// RMSNorm over each group of `h` values of `x` on its own, scaled by `1 + w` (`w` as long as `x`).
fn grouped_rms(x: &[f32], h: usize, w: &[f32], eps: f32, out: &mut [f32]) {
    for ((xg, wg), og) in x.chunks(h).zip(w.chunks(h)).zip(out.chunks_mut(h)) {
        rmsnorm_row(xg, wg, 1.0, eps, og);
    }
}

impl Qwen4Ops for Cpu {
    fn qwen4(&self) -> bool {
        true
    }

    fn repeat_cols(&mut self, x: &Tensor, n: usize) -> Tensor {
        let data = x.data.chunks(x.cols).flat_map(|r| (0..n).flat_map(move |_| r.iter().copied())).collect();
        tensor(x.rows, n * x.cols, data)
    }

    fn hc_mix(&mut self, x: &Tensor, w: &HcWeights<Weight>, eps: f32) -> (Tensor, Option<Tensor>) {
        let (hc, rows) = (w.hc, x.rows);
        let h = x.cols / hc;
        let mut normed = vec![0f32; x.data.len()];
        for (xr, nr) in x.data.chunks(x.cols).zip(normed.chunks_mut(x.cols)) {
            grouped_rms(xr, h, w.norm.vec(), eps, nr);
        }
        let normed = tensor(rows, x.cols, normed);
        // silu(down · normed / hc), then the gate sigmoid(up · that)
        let mut low = self.matmul(&normed, &w.down);
        low.data.iter_mut().for_each(|v| *v = silu(*v / hc as f32));
        let mut gate = self.matmul(&low, &w.up);
        gate.data.iter_mut().for_each(|v| *v = sigmoid(*v));
        let mut mixed = vec![0f32; rows * h];
        for r in 0..rows {
            for s in 0..hc {
                let at = r * x.cols + s * h;
                for j in 0..h {
                    mixed[r * h + j] += gate.data[at + j] * normed.data[at + j];
                }
            }
        }
        mixed.iter_mut().for_each(|v| *v /= hc as f32);
        let inject = w.inject.as_ref().map(|iw| {
            let mut t = self.matmul(&normed, iw);
            t.data.iter_mut().for_each(|v| *v = 2.0 * sigmoid(*v / hc as f32));
            t
        });
        (tensor(rows, h, mixed), inject)
    }

    fn hc_combine(&mut self, res: &Tensor, y: &Tensor, inject: &Tensor) -> Tensor {
        let hc = inject.cols;
        let h = y.cols;
        assert_eq!(res.cols, hc * h);
        let mut out = res.data.clone();
        for r in 0..res.rows {
            for s in 0..hc {
                let (g, at) = (inject.data[r * hc + s], r * res.cols + s * h);
                for j in 0..h {
                    out[at + j] += y.data[r * h + j] * g;
                }
            }
        }
        tensor(res.rows, res.cols, out)
    }

    fn ple(&mut self, store: &mut Store, w: &PleWeights<Weight>, res: &Tensor, eps: f32) -> Tensor {
        let (hc, h) = (store.cfg.qwen4().expect("a Qwen4 model").hc, store.cfg.hidden_size);
        let p = store.cfg.qwen4().and_then(|q| q.ple.clone()).expect("a PLE layer");
        let (kern, dil, ctx) = (p.conv_kernel, p.ngram, p.ngram - 1);
        let (wide, row_dim) = (hc * h, p.row_dim());
        let (table, conv_w) = (w.table.mat(), w.conv.vec());
        let hist_rows = (kern - 1) * dil;
        let mut out = res.data.clone();
        for (ri, (r0, n)) in self.pass.runs().into_iter().enumerate() {
            let st = &mut store.ple[self.pass.slot[r0] as usize];
            // the tokens before the run's first, then the run's
            let mut hist = st.ids.clone();
            hist.extend_from_slice(&self.pass.meta.ids[r0..r0 + n]);
            // the gated values of each row (added as they are, and normed as the convolution's input)
            let mut gated = vec![0f32; n * wide];
            // the convolution's input: the stored rows, then each row's
            let mut seq = st.conv.clone();
            let mut emb = vec![0f32; p.embed_dim];
            for t in 0..n {
                for (head, &row) in p.rows_of(&hist, ctx + t).iter().enumerate() {
                    table.row_into(row, &mut emb[head * row_dim..(head + 1) * row_dim]);
                }
                let key = matmul(&emb, 1, w.key.mat());
                let value = matmul(&emb, 1, w.value.mat());
                let (mut kn, mut qn) = (vec![0f32; wide], vec![0f32; wide]);
                grouped_rms(&key, h, w.norm_key.vec(), eps, &mut kn);
                grouped_rms(&res.data[(r0 + t) * wide..(r0 + t + 1) * wide], h, w.norm_query.vec(), eps, &mut qn);
                let g = &mut gated[t * wide..(t + 1) * wide];
                for s in 0..hc {
                    let a = dot(&kn[s * h..(s + 1) * h], &qn[s * h..(s + 1) * h]) / (h as f32).sqrt();
                    // sqrt(|a|) with the sign of a, |a| at least 1e-6
                    let a = a.abs().max(1e-6).sqrt() * if a == 0.0 { 0.0 } else { a.signum() };
                    let sg = sigmoid(a);
                    for j in 0..h {
                        g[s * h + j] = sg * value[j];
                    }
                }
                let mut normed = vec![0f32; wide];
                grouped_rms(g, h, w.norm_conv.vec(), eps, &mut normed);
                seq.extend_from_slice(&normed);
            }
            // out[t] += gated[t] + silu(causal conv with a dilation of `ngram`)
            for t in 0..n {
                let i = hist_rows + t;
                for c in 0..wide {
                    let acc: f32 =
                        (0..kern).map(|j| conv_w[c * kern + j] * seq[(i - (kern - 1 - j) * dil) * wide + c]).sum();
                    out[(r0 + t) * wide + c] += gated[t * wide + c] + silu(acc);
                }
            }
            if self.pass.ckpt {
                // (the state after each of the first rows, for a rollback to it)
                for j in 0..n.min(crate::backend::MAX_CHECKPOINTS) {
                    store.ple_ck[ri * crate::backend::MAX_CHECKPOINTS + j] = PleState {
                        conv: seq[(j + 1) * wide..(j + 1 + hist_rows) * wide].to_vec(),
                        ids: hist[j + 1..j + 1 + ctx].to_vec(),
                    };
                }
            }
            st.conv = seq[n * wide..].to_vec();
            st.ids = hist[n..].to_vec();
        }
        tensor(res.rows, res.cols, out)
    }

    fn indexed_attention(
        &mut self,
        store: &mut Store,
        full: usize,
        &Qkv { q: q_all, k: k_all, v: v_all, norms }: &Qkv<Tensor, Weight>,
        idx: &IndexerWeights<Weight>,
        iqk: &Tensor,
    ) -> Tensor {
        let c = &store.cfg;
        let q4 = c.qwen4().expect("a Qwen4 model");
        let (nh, nkv, hd, eps) = (c.num_heads, c.num_kv_heads, c.head_dim, c.rms_norm_eps);
        let (ih, id, ratio, budget) = (q4.idx_heads, q4.idx_dim, q4.ratio, q4.budget);
        let (t, kv_dim, meta) = (q_all.rows, nkv * hd, &self.pass.meta);
        let half = c.rotary_dim / 2;
        assert_eq!(q_all.cols, nh * 2 * hd, "a gate after each head's query");
        let (q_norm, k_norm) = norms.expect("Qwen4 norms q and k");
        let (q_norm, k_norm) = (q_norm.vec(), k_norm.vec());
        let top = meta.kv_slot.iter().copied().max().unwrap_or(0) as usize + 1;
        let cap = store.kv_pages * PAGE;
        ensure_len(&mut store.k[full], top * kv_dim, cap * kv_dim);
        ensure_len(&mut store.v[full], top * kv_dim, cap * kv_dim);
        ensure_len(&mut store.ik[full], top * id, cap * id);
        let mut q = vec![0f32; t * nh * hd];
        let mut gate = vec![0f32; t * nh * hd];
        // the indexer's queries, normed and rotated
        let mut iq = vec![0f32; t * ih * id];
        for ti in 0..t {
            let (cos, sin) = rope_table(&store.inv_freq, half, meta.pos[ti]);
            for hh in 0..nh {
                let src = &q_all.data[(ti * nh + hh) * 2 * hd..(ti * nh + hh + 1) * 2 * hd];
                let dst = &mut q[(ti * nh + hh) * hd..(ti * nh + hh + 1) * hd];
                rmsnorm_row(&src[..hd], q_norm, 1.0, eps, dst);
                rope_neox(dst, &cos, &sin);
                gate[(ti * nh + hh) * hd..(ti * nh + hh + 1) * hd].copy_from_slice(&src[hd..]);
            }
            let at = meta.kv_slot[ti] as usize * kv_dim;
            for hh in 0..nkv {
                let src = &k_all.data[(ti * nkv + hh) * hd..(ti * nkv + hh + 1) * hd];
                let dst = &mut store.k[full][at + hh * hd..at + (hh + 1) * hd];
                rmsnorm_row(src, k_norm, 1.0, eps, dst);
                rope_neox(dst, &cos, &sin);
            }
            store.v[full][at..at + kv_dim].copy_from_slice(&v_all.data[ti * kv_dim..(ti + 1) * kv_dim]);
            // the indexer: queries (normed per head, rotated) and the key, kept raw
            let row = &iqk.data[ti * (ih + 1) * id..(ti + 1) * (ih + 1) * id];
            for hh in 0..ih {
                let dst = &mut iq[(ti * ih + hh) * id..(ti * ih + hh + 1) * id];
                rmsnorm_row(&row[hh * id..(hh + 1) * id], idx.q_norm.vec(), 1.0, eps, dst);
                rope_neox(dst, &cos, &sin);
            }
            let at = meta.kv_slot[ti] as usize * id;
            store.ik[full][at..at + id].copy_from_slice(&row[ih * id..]);
        }

        // Each sequence's pooled keys (the mean of `ratio` raw keys, normed, rotated to the first
        // position of their group), as many as its last row has groups complete.
        let runs = self.pass.runs();
        let pooled: Vec<Vec<Vec<f32>>> = runs
            .iter()
            .map(|&(r0, n)| {
                let groups = (meta.pos[r0 + n - 1] as usize + 1) / ratio;
                (0..groups)
                    .map(|g| {
                        let mut mean = vec![0f32; id];
                        for m in 0..ratio {
                            let at = meta.slot(r0, g * ratio + m) * id;
                            mean.iter_mut().zip(&store.ik[full][at..at + id]).for_each(|(a, &b)| *a += b);
                        }
                        mean.iter_mut().for_each(|v| *v /= ratio as f32);
                        let mut key = vec![0f32; id];
                        rmsnorm_row(&mean, idx.k_norm.vec(), 1.0, eps, &mut key);
                        let (cos, sin) = rope_table(&store.inv_freq, half, (g * ratio) as u32);
                        rope_neox(&mut key, &cos, &sin);
                        key
                    })
                    .collect()
            })
            .collect();
        let run_of = |ti: usize| runs.iter().position(|&(r0, n)| ti >= r0 && ti < r0 + n).expect("a row of a run");

        // The positions each row attends to: the `budget / ratio` best-scoring groups of the ones
        // complete before it, and the positions of the group it is in.
        let picked: Vec<Vec<usize>> = (0..t)
            .into_par_iter()
            .map(|ti| {
                let len = meta.pos[ti] as usize + 1;
                let complete = len / ratio;
                let keys = &pooled[run_of(ti)];
                let mut order: Vec<usize> = (0..complete).collect();
                if complete > budget / ratio {
                    let score = |g: usize| -> f32 {
                        (0..ih)
                            .map(|hh| dot(&iq[(ti * ih + hh) * id..(ti * ih + hh + 1) * id], &keys[g]).max(0.0))
                            .sum::<f32>()
                            / (id as f32).sqrt()
                    };
                    let scores: Vec<f32> = (0..complete).map(score).collect();
                    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                    order.truncate(budget / ratio);
                    order.sort_unstable();
                }
                let mut pos: Vec<usize> = order.iter().flat_map(|&g| g * ratio..(g + 1) * ratio).collect();
                pos.extend(complete * ratio..len);
                pos
            })
            .collect();

        let (kc, vc) = (&store.k[full], &store.v[full]);
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let heads: Vec<Vec<f32>> = (0..t * nh)
            .into_par_iter()
            .map(|idx| {
                let (ti, hh) = (idx / nh, idx % nh);
                let kvh = hh / group;
                let qh = &q[idx * hd..(idx + 1) * hd];
                let key = |j: usize| meta.slot(ti, j) * kv_dim + kvh * hd;
                let mut o = attend_set(qh, kc, vc, &picked[ti], key, scale);
                let g = &gate[idx * hd..(idx + 1) * hd];
                o.iter_mut().zip(g).for_each(|(ov, &gv)| *ov *= sigmoid(gv));
                o
            })
            .collect();
        tensor(t, nh * hd, heads.concat())
    }
}
