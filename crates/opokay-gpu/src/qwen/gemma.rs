//! [`QwenGpu`]: Gemma 4's operations (`opokay_model::GemmaOps`), its attention with the kernels of
//! `shaders_gemma` and the shared prefill ones.

use anyhow::Result;
use opokay_core::TensorRef;
use opokay_model::{AttnSpec, GemmaOps};

use super::attention::{KeySplit, Prefill};
use super::gpu::{QwenGpu, vector};
use super::key_split::target_wgs;
use super::store::QwenStore;
use crate::plan::{AttentionFamily, decode_attention};
use crate::qwen::kernels::ModelKernel;
use crate::{Buf, Kv, MetaBuf, Tensor, Weight};

/// The rows' slots and the page tables in `layer`'s arena: the pass's, or those of the
/// sliding-window layers' arena.
fn kv_meta(g: &crate::Gpu, kv: &Kv, layer: usize) -> (Buf, Buf) {
    match kv.windowed(layer) {
        true => (g.meta_buf(MetaBuf::WRows), g.meta_buf(MetaBuf::WPages)),
        false => (g.meta_buf(MetaBuf::Rows), g.meta_buf(MetaBuf::Pages)),
    }
}

impl QwenGpu {
    /// [`GemmaOps::attention`], or without `kv` (the layer's K projection, V projection and K
    /// norm) [`GemmaOps::attention_shared`]: the queries attend to what is in `layer`'s arena.
    fn attend(
        &mut self,
        store: &mut QwenStore,
        layer: usize,
        spec: &AttnSpec,
        q: &Tensor,
        q_norm: &Weight,
        kv: Option<(&Tensor, Option<&Tensor>, &Weight)>,
    ) -> Tensor {
        let c = &store.cfg;
        let &AttnSpec { heads: nh, kv_heads: nkv, head_dim: hd, window, global_rope, scale } = spec;
        let (t, kvd) = (q.rows, store.kv.dim(layer));
        let rope = store.rope_for(layer, global_rope);
        let mut g = self.gpu.g();
        assert!(g.pass.max_pos < store.max_pos, "position beyond the RoPE table");
        let (rows, pages) = kv_meta(&g, &store.kv, layer);
        let (kc, vc) = (store.kv.k[layer].clone(), store.kv.v[layer].clone());
        let qo = g.tensor(t, nh * hd);
        // (without K and V of its own, the query heads' workgroups alone: `q` and its norm stand
        // in at the bindings of the K and V the kernel then does not read)
        let (k, v, k_norm) = kv.map_or((q, None, q_norm), |(k, v, k_norm)| (k, v, k_norm));
        g.dispatch(
            ModelKernel::GmPrep { f16: store.kv.f16 },
            &[
                qo.buf(),
                &kc,
                &vc,
                q.buf(),
                k.buf(),
                v.unwrap_or(k).buf(),
                vector(q_norm),
                vector(k_norm),
                &rope.buf,
                &rows,
            ],
            &[
                nh as u32,
                nkv as u32,
                hd as u32,
                c.rms_norm_eps.to_bits(),
                rope.half as u32,
                store.max_pos as u32,
                kvd as u32,
                v.is_some() as u32,
            ],
            ((nh + if kv.is_some() { nkv } else { 0 }) as u32, t as u32),
        );
        let o = g.tensor(t, nh * hd);
        // Prefill passes on matrix units (Qwen's kernels without the gate, within the window);
        // the rest split the keys.
        let call = Prefill {
            o: &o,
            qo: &qo,
            kc: &kc,
            vc: &vc,
            rows: &rows,
            pages: &pages,
            gate: qo.buf(),
            gated: false,
            heads: nh,
            kv_heads: nkv,
            head_dim: hd,
            kv_f16: store.kv.f16,
            kv_dim: kvd,
            first_key: 0,
            window: window.unwrap_or(0),
            scale,
            runs: self.pass.runs.len(),
        };
        if call.run(&mut g, AttentionFamily::Gemma, self.coop_attention) {
            return o;
        }
        // Apple GPUs: the rows that see few keys on `msl::decode`, the others (if any) on the
        // split kernel, dispatched first (HISTORY 8.103).
        let keys = (g.pass.max_pos + 1).min(window.unwrap_or(usize::MAX));
        let a = g.tuning.apple;
        let dec = decode_attention(&g.caps, &a, hd, nh / nkv, store.kv.f16);
        if dec.is_none() || keys > a.attn_dec_keys {
            Self::split_attention(&mut g, &o, &qo, (&kc, &vc, &rows, &pages), spec, keys, store.kv.f16, kvd);
        }
        if let Some(k) = dec {
            g.dispatch(
                ModelKernel::GmAttnDec(k),
                &[o.buf(), qo.buf(), &kc, &vc, &rows, &pages],
                &[
                    nh as u32,
                    nkv as u32,
                    a.attn_dec_keys as u32,
                    scale.to_bits(),
                    0,
                    0,
                    window.unwrap_or(0) as u32,
                    kvd as u32,
                ],
                ((nh / k.gt) as u32, t as u32),
            );
        }
        o
    }

    /// Gemma 4's split attention (`GmAttention`, then `GmAttnCombine` when the keys are split)
    /// of the pass's rows into `o`, over the arena `kv`: its K and V, and the rows' slots and
    /// page tables in it.
    #[allow(clippy::too_many_arguments)]
    fn split_attention(
        g: &mut crate::Gpu,
        o: &Tensor,
        qo: &Tensor,
        (kc, vc, rows, pages): (&Buf, &Buf, &Buf, &Buf),
        spec: &AttnSpec,
        keys: usize,
        f16: bool,
        kvd: usize,
    ) {
        let &AttnSpec { heads: nh, kv_heads: nkv, head_dim: hd, window, scale, .. } = spec;
        let t = qo.rows;
        // Split the keys when the rows alone give few workgroups (decode).
        let ks = KeySplit::new(g, keys, t, (nh, nkv, hd), target_wgs(false));
        g.dispatch(
            ModelKernel::GmAttention { g: nh / nkv, hd, f16 },
            &[o.buf(), qo.buf(), kc, vc, rows, pages, ks.po.buf(), ks.pml.buf()],
            &[
                nh as u32,
                nkv as u32,
                ks.splits as u32,
                scale.to_bits(),
                ks.span as u32,
                0,
                window.unwrap_or(0) as u32,
                kvd as u32,
            ],
            ((nkv * ks.splits) as u32, t as u32),
        );
        if ks.is_split() {
            g.dispatch(
                ModelKernel::GmAttnCombine,
                &[o.buf(), ks.po.buf(), ks.pml.buf()],
                &[nh as u32, nkv as u32, ks.splits as u32, hd as u32],
                (nh as u32, t as u32),
            );
        }
    }
}

impl GemmaOps for QwenGpu {
    fn load_lookup(&mut self, t: &TensorRef) -> Result<Weight> {
        self.gpu.load_lookup(t)
    }
    fn lookup(&mut self, table: &Weight) -> Tensor {
        self.gpu.lookup(table)
    }
    fn gelu_mul_cols(&mut self, a: &mut Tensor, p: &Tensor, off: usize) {
        self.gpu.gelu_mul_cols(a, p, off)
    }
    fn add_normed_rmsnorm(&mut self, x: &mut Tensor, d: &Tensor, wd: &Weight, w: &Weight, eps: f32) -> Tensor {
        self.gpu.add_norm(x, d, wd, 1.0, w, 1.0, eps)
    }
    fn gemma_tail(
        &mut self,
        x: &mut Tensor,
        m: &Tensor,
        e: &Tensor,
        ws: (&Weight, &Weight, &Weight),
        scale: f32,
        next: Option<&Weight>,
        eps: f32,
    ) -> Option<Tensor> {
        self.gpu.gemma_tail(x, m, e, ws, scale, next, eps)
    }
    fn add_normed_scaled(
        &mut self,
        x: &mut Tensor,
        d: &Tensor,
        wd: &Weight,
        scale: f32,
        next: Option<&Weight>,
        eps: f32,
    ) -> Option<Tensor> {
        self.gpu.add_norm_scale(x, d, wd, scale, next, eps)
    }
    fn mlp_gelu_glu(&mut self, x: &Tensor, gate_up: &Weight, down: &Weight) -> Tensor {
        self.gpu.mlp_gelu_glu(x, gate_up, down)
    }
    fn attention(
        &mut self,
        store: &mut QwenStore,
        layer: usize,
        spec: &AttnSpec,
        q: &Tensor,
        k: &Tensor,
        v: Option<&Tensor>,
        q_norm: &Weight,
        k_norm: &Weight,
    ) -> Tensor {
        self.attend(store, layer, spec, q, q_norm, Some((k, v, k_norm)))
    }
    fn store_kv(
        &mut self,
        store: &mut QwenStore,
        layer: usize,
        spec: &AttnSpec,
        k: &Tensor,
        v: Option<&Tensor>,
        k_norm: &Weight,
    ) {
        // (`attend`'s preparation without query heads: its K and V workgroups alone, the
        // queries' bindings filled by what they do not read)
        let c = &store.cfg;
        let &AttnSpec { kv_heads: nkv, head_dim: hd, global_rope, .. } = spec;
        let rope = store.rope_for(layer, global_rope);
        let mut g = self.gpu.g();
        assert!(g.pass.max_pos < store.max_pos, "position beyond the RoPE table");
        let (rows, _) = kv_meta(&g, &store.kv, layer);
        let (kc, vc) = (store.kv.k[layer].clone(), store.kv.v[layer].clone());
        let none = g.tensor(1, 1);
        g.dispatch(
            ModelKernel::GmPrep { f16: store.kv.f16 },
            &[
                none.buf(),
                &kc,
                &vc,
                k.buf(),
                k.buf(),
                v.unwrap_or(k).buf(),
                vector(k_norm),
                vector(k_norm),
                &rope.buf,
                &rows,
            ],
            &[
                0,
                nkv as u32,
                hd as u32,
                c.rms_norm_eps.to_bits(),
                rope.half as u32,
                store.max_pos as u32,
                store.kv.dim(layer) as u32,
                v.is_some() as u32,
            ],
            (nkv as u32, k.rows as u32),
        );
    }
    fn attention_shared(
        &mut self,
        store: &mut QwenStore,
        layer: usize,
        spec: &AttnSpec,
        q: &Tensor,
        q_norm: &Weight,
    ) -> Tensor {
        self.attend(store, layer, spec, q, q_norm, None)
    }
}
