//! Weights and the forward pass of the qwen35 architecture, in f32 on the CPU.
//!
//! One forward call takes `T` consecutive tokens of one sequence, starting at `State::pos`,
//! and returns the logits of the last token (or of all of them). The state of the sequence
//! is the KV cache of the full-attention layers and, for each Gated DeltaNet layer, the
//! convolution window and the recurrent matrices. Feeding a sequence in one call or in
//! several gives the same result; this is also how decoding works (`T = 1`).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use yaxen_model::{TensorRef, Weights, gguf::Gguf};

use crate::config::{Config, LayerKind};
use crate::ops::{Mat, dot, l2norm, matmul, rmsnorm, rmsnorm_row, sigmoid, silu, softplus};

struct Linear {
    qkv: Mat,
    z: Mat,
    b: Mat,
    a: Mat,
    /// `[conv_dim, kernel]`
    conv: Vec<f32>,
    /// `-exp(A_log)`
    a_neg: Vec<f32>,
    dt_bias: Vec<f32>,
    /// The gated RMSNorm's weight (used as it is, without the `1 +` of the other norms).
    norm: Vec<f32>,
    out: Mat,
}

struct Full {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

enum Mixer {
    Linear(Box<Linear>),
    Full(Box<Full>),
}

struct Layer {
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer,
    gate: Mat,
    up: Mat,
    down: Mat,
}

pub struct Model {
    pub cfg: Config,
    embed: Mat,
    /// `None` when the output matrix is the embedding table.
    lm_head: Option<Mat>,
    final_norm: Vec<f32>,
    layers: Vec<Layer>,
    inv_freq: Vec<f32>,
}

enum LayerState {
    Linear {
        /// The last `kernel - 1` inputs of each channel, oldest first: `[conv_dim, kernel - 1]`.
        conv: Vec<f32>,
        /// `[v_heads, k_dim, v_dim]`
        rec: Vec<f32>,
    },
    Full {
        /// `[pos, kv_heads * head_dim]`
        k: Vec<f32>,
        v: Vec<f32>,
    },
}

/// Everything a sequence carries from one forward call to the next.
pub struct State {
    layers: Vec<LayerState>,
    /// Tokens consumed so far.
    pub pos: usize,
}

pub struct Forward {
    /// Number of logits rows: all the tokens, or one.
    pub rows: usize,
    /// `[rows, vocab]`
    pub logits: Vec<f32>,
    /// With `trace`: the activations `[T, hidden]` entering each layer, then the final norm's
    /// output (`layers + 1` entries, like HF's `hidden_states`).
    pub hidden: Vec<Vec<f32>>,
}

/// Tensors by name, with the naming of either checkpoint format.
struct Source {
    map: HashMap<String, TensorRef>,
    gguf: bool,
}

impl Source {
    fn get(&self, hf: &str, gg: &str) -> Result<&TensorRef> {
        let name = if self.gguf { gg } else { hf };
        self.map.get(name).with_context(|| format!("tensor {name} missing"))
    }

    fn mat(&self, hf: &str, gg: &str) -> Result<Mat> {
        Mat::from_tensor(self.get(hf, gg)?)
    }

    fn vec(&self, hf: &str, gg: &str) -> Result<Vec<f32>> {
        Ok(self.get(hf, gg)?.to_f32_vec())
    }

    /// An RMSNorm weight as the HF checkpoint has it (the layer computes `1 + w`); llama.cpp's
    /// converter adds the 1 to the stored weight, so it is taken off again.
    fn norm(&self, hf: &str, gg: &str) -> Result<Vec<f32>> {
        let mut v = self.vec(hf, gg)?;
        if self.gguf {
            v.iter_mut().for_each(|x| *x -= 1.0);
        }
        Ok(v)
    }
}

impl Model {
    /// A model from an HF checkpoint directory (`config.json` and safetensors) or a GGUF file.
    pub fn open(path: &Path) -> Result<Self> {
        if path.is_dir() {
            let cfg = Config::from_hf_json(&std::fs::read_to_string(path.join("config.json"))?)?;
            let w = Weights::open(path)?;
            let map = w.names().map(|n| (n.to_string(), w.get(n).unwrap().clone())).collect();
            Self::build(cfg, Source { map, gguf: false })
        } else {
            let g = Gguf::open(path)?;
            let cfg = Config::from_gguf(&g)?;
            Self::build(cfg, Source { map: g.tensors.into_iter().collect(), gguf: true })
        }
    }

    fn build(cfg: Config, s: Source) -> Result<Self> {
        let hf = "model.language_model.";
        let embed = s.mat(&format!("{hf}embed_tokens.weight"), "token_embd.weight")?;
        ensure!(embed.n == cfg.vocab_size && embed.k == cfg.hidden_size, "embedding table has the wrong shape");
        let lm_head = if cfg.tie_embeddings { None } else { Some(s.mat("lm_head.weight", "output.weight")?) };
        let final_norm = s.norm(&format!("{hf}norm.weight"), "output_norm.weight")?;
        let mut layers = Vec::new();
        for (i, kind) in cfg.layers.iter().enumerate() {
            let (p, b) = (format!("{hf}layers.{i}."), format!("blk.{i}."));
            let n = |a: &str, g: &str| (format!("{p}{a}"), format!("{b}{g}"));
            let mat = |a: &str, g: &str| {
                let (x, y) = n(a, g);
                s.mat(&x, &y)
            };
            let vec = |a: &str, g: &str| {
                let (x, y) = n(a, g);
                s.vec(&x, &y)
            };
            let norm = |a: &str, g: &str| {
                let (x, y) = n(a, g);
                s.norm(&x, &y)
            };
            let mixer = match kind {
                LayerKind::Linear => {
                    let (x, y) = n("linear_attn.A_log", "ssm_a");
                    let mut a_neg = s.vec(&x, &y)?;
                    if !s.gguf {
                        a_neg.iter_mut().for_each(|v| *v = -v.exp());
                    }
                    let conv = vec("linear_attn.conv1d.weight", "ssm_conv1d.weight")?;
                    ensure!(conv.len() == cfg.conv_dim() * cfg.conv_kernel, "layer {i}: conv1d has the wrong size");
                    Mixer::Linear(Box::new(Linear {
                        qkv: mat("linear_attn.in_proj_qkv.weight", "attn_qkv.weight")?,
                        z: mat("linear_attn.in_proj_z.weight", "attn_gate.weight")?,
                        b: mat("linear_attn.in_proj_b.weight", "ssm_beta.weight")?,
                        a: mat("linear_attn.in_proj_a.weight", "ssm_alpha.weight")?,
                        conv,
                        a_neg,
                        dt_bias: vec("linear_attn.dt_bias", "ssm_dt.bias")?,
                        norm: vec("linear_attn.norm.weight", "ssm_norm.weight")?,
                        out: mat("linear_attn.out_proj.weight", "ssm_out.weight")?,
                    }))
                }
                LayerKind::Full => Mixer::Full(Box::new(Full {
                    q: mat("self_attn.q_proj.weight", "attn_q.weight")?,
                    k: mat("self_attn.k_proj.weight", "attn_k.weight")?,
                    v: mat("self_attn.v_proj.weight", "attn_v.weight")?,
                    o: mat("self_attn.o_proj.weight", "attn_output.weight")?,
                    q_norm: norm("self_attn.q_norm.weight", "attn_q_norm.weight")?,
                    k_norm: norm("self_attn.k_norm.weight", "attn_k_norm.weight")?,
                })),
            };
            layers.push(Layer {
                in_norm: norm("input_layernorm.weight", "attn_norm.weight")?,
                post_norm: norm("post_attention_layernorm.weight", "post_attention_norm.weight")?,
                mixer,
                gate: mat("mlp.gate_proj.weight", "ffn_gate.weight")?,
                up: mat("mlp.up_proj.weight", "ffn_up.weight")?,
                down: mat("mlp.down_proj.weight", "ffn_down.weight")?,
            });
        }
        // As torch computes it: `1 / base ** (arange(0, dim, 2) / dim)` in f32.
        let dim = cfg.rotary_dim as f32;
        let inv_freq =
            (0..cfg.rotary_dim).step_by(2).map(|i| 1.0 / (cfg.rope_theta as f32).powf(i as f32 / dim)).collect();
        Ok(Model { cfg, embed, lm_head, final_norm, layers, inv_freq })
    }

    /// Bytes of the matrices held (bf16 ones are borrowed from the memory map).
    pub fn weight_bytes(&self) -> usize {
        let mut n = self.embed.bytes() + self.lm_head.as_ref().map_or(0, Mat::bytes);
        for l in &self.layers {
            n += l.gate.bytes() + l.up.bytes() + l.down.bytes();
            n += match &l.mixer {
                Mixer::Linear(m) => m.qkv.bytes() + m.z.bytes() + m.b.bytes() + m.a.bytes() + m.out.bytes(),
                Mixer::Full(m) => m.q.bytes() + m.k.bytes() + m.v.bytes() + m.o.bytes(),
            };
        }
        n
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let layers = c
            .layers
            .iter()
            .map(|k| match k {
                LayerKind::Linear => LayerState::Linear {
                    conv: vec![0.0; c.conv_dim() * (c.conv_kernel - 1)],
                    rec: vec![0.0; c.lin_v_heads * c.lin_k_dim * c.lin_v_dim],
                },
                LayerKind::Full => LayerState::Full { k: Vec::new(), v: Vec::new() },
            })
            .collect();
        State { layers, pos: 0 }
    }

    /// Feeds `ids` (at positions `st.pos..`) through the model.
    pub fn forward(&self, st: &mut State, ids: &[u32], all_logits: bool, trace: bool) -> Forward {
        assert!(!ids.is_empty());
        let (t, h, eps) = (ids.len(), self.cfg.hidden_size, self.cfg.rms_norm_eps);
        let pos0 = st.pos;
        let mut x = vec![0f32; t * h];
        for (row, &id) in x.chunks_mut(h).zip(ids) {
            self.embed.row_into(id as usize, row);
        }
        let mut hidden = Vec::new();
        if trace {
            hidden.push(x.clone());
        }
        for (li, layer) in self.layers.iter().enumerate() {
            let n = rmsnorm(&x, h, &layer.in_norm, 1.0, eps);
            let y = match (&layer.mixer, &mut st.layers[li]) {
                (Mixer::Linear(m), LayerState::Linear { conv, rec }) => self.linear(m, &n, t, conv, rec),
                (Mixer::Full(m), LayerState::Full { k, v }) => self.full(m, &n, t, pos0, k, v),
                _ => unreachable!("the state was made for these layers"),
            };
            add_assign(&mut x, &y);
            let n = rmsnorm(&x, h, &layer.post_norm, 1.0, eps);
            let (g, u) = (matmul(&n, t, &layer.gate), matmul(&n, t, &layer.up));
            let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
            add_assign(&mut x, &matmul(&act, t, &layer.down));
            if trace && li + 1 < self.layers.len() {
                hidden.push(x.clone());
            }
        }
        st.pos += t;
        let xn = rmsnorm(&x, h, &self.final_norm, 1.0, eps);
        if trace {
            hidden.push(xn.clone());
        }
        let (rows, src) = if all_logits { (t, xn) } else { (1, xn[(t - 1) * h..].to_vec()) };
        let logits = matmul(&src, rows, self.lm_head.as_ref().unwrap_or(&self.embed));
        Forward { rows, logits, hidden }
    }

    /// Gated DeltaNet over `t` tokens.
    fn linear(&self, m: &Linear, x: &[f32], t: usize, conv_state: &mut [f32], rec: &mut [f32]) -> Vec<f32> {
        let c = &self.cfg;
        let (nv, dk, dv, kern, cd) = (c.lin_v_heads, c.lin_k_dim, c.lin_v_dim, c.conv_kernel, c.conv_dim());
        let key_dim = c.lin_k_heads * dk;
        let (qkv, z, b, a) = (matmul(x, t, &m.qkv), matmul(x, t, &m.z), matmul(x, t, &m.b), matmul(x, t, &m.a));

        // Causal depthwise convolution over [previous kernel-1 inputs, the new ones], then SiLU.
        let hist = kern - 1;
        let per_channel: Vec<(Vec<f32>, Vec<f32>)> = (0..cd)
            .into_par_iter()
            .map(|ch| {
                let mut ext = vec![0f32; hist + t];
                ext[..hist].copy_from_slice(&conv_state[ch * hist..(ch + 1) * hist]);
                for ti in 0..t {
                    ext[hist + ti] = qkv[ti * cd + ch];
                }
                let w = &m.conv[ch * kern..(ch + 1) * kern];
                let out = (0..t).map(|ti| silu((0..kern).map(|j| w[j] * ext[ti + j]).sum::<f32>())).collect();
                (out, ext[t..].to_vec())
            })
            .collect();
        let mut conv_out = vec![0f32; t * cd];
        for (ch, (out, new_hist)) in per_channel.iter().enumerate() {
            for ti in 0..t {
                conv_out[ti * cd + ch] = out[ti];
            }
            conv_state[ch * hist..(ch + 1) * hist].copy_from_slice(new_hist);
        }

        // The delta rule, one value head at a time (their states are independent):
        //   S = S * exp(g);  delta = (v - S^T k) * beta;  S += k delta^T;  o = S^T q
        let scale = 1.0 / (dk as f32).sqrt();
        let per_head: Vec<Vec<f32>> = rec
            .par_chunks_mut(dk * dv)
            .enumerate()
            .map(|(h, s)| {
                let kh = c.key_head(h);
                let (mut q, mut k) = (vec![0f32; dk], vec![0f32; dk]);
                let (mut kv_mem, mut delta) = (vec![0f32; dv], vec![0f32; dv]);
                let mut out = vec![0f32; t * dv];
                for ti in 0..t {
                    let row = &conv_out[ti * cd..(ti + 1) * cd];
                    q.copy_from_slice(&row[kh * dk..(kh + 1) * dk]);
                    k.copy_from_slice(&row[key_dim + kh * dk..key_dim + (kh + 1) * dk]);
                    l2norm(&mut q, 1e-6);
                    q.iter_mut().for_each(|v| *v *= scale);
                    l2norm(&mut k, 1e-6);
                    let v = &row[2 * key_dim + h * dv..2 * key_dim + (h + 1) * dv];
                    let g = m.a_neg[h] * softplus(a[ti * nv + h] + m.dt_bias[h]);
                    let beta = sigmoid(b[ti * nv + h]);
                    let decay = g.exp();
                    s.iter_mut().for_each(|x| *x *= decay);
                    kv_mem.fill(0.0);
                    for (i, &ki) in k.iter().enumerate() {
                        for (km, &sv) in kv_mem.iter_mut().zip(&s[i * dv..(i + 1) * dv]) {
                            *km += sv * ki;
                        }
                    }
                    for j in 0..dv {
                        delta[j] = (v[j] - kv_mem[j]) * beta;
                    }
                    let o = &mut out[ti * dv..(ti + 1) * dv];
                    for (i, (&ki, &qi)) in k.iter().zip(&q).enumerate() {
                        for (j, sv) in s[i * dv..(i + 1) * dv].iter_mut().enumerate() {
                            *sv += ki * delta[j];
                            o[j] += *sv * qi;
                        }
                    }
                }
                out
            })
            .collect();

        // Gated RMSNorm per value head: norm(o) * w * silu(z).
        let eps = c.rms_norm_eps;
        let val_dim = nv * dv;
        let mut core = vec![0f32; t * val_dim];
        for ti in 0..t {
            for (h, out) in per_head.iter().enumerate() {
                let o = &out[ti * dv..(ti + 1) * dv];
                let r = 1.0 / (o.iter().map(|v| v * v).sum::<f32>() / dv as f32 + eps).sqrt();
                let at = ti * val_dim + h * dv;
                for j in 0..dv {
                    core[at + j] = o[j] * r * m.norm[j] * silu(z[at + j]);
                }
            }
        }
        matmul(&core, t, &m.out)
    }

    /// Gated attention over `t` tokens at positions `pos0..`.
    fn full(&self, m: &Full, x: &[f32], t: usize, pos0: usize, kc: &mut Vec<f32>, vc: &mut Vec<f32>) -> Vec<f32> {
        let c = &self.cfg;
        let (nh, nkv, hd, eps) = (c.num_heads, c.num_kv_heads, c.head_dim, c.rms_norm_eps);
        let q_all = matmul(x, t, &m.q); // per head: [q (hd), gate (hd)]
        let (k_all, v_all) = (matmul(x, t, &m.k), matmul(x, t, &m.v));

        let half = c.rotary_dim / 2;
        let rope = |row: &mut [f32], cos: &[f32], sin: &[f32]| {
            for i in 0..half {
                let (x1, x2) = (row[i], row[i + half]);
                row[i] = x1 * cos[i] - x2 * sin[i];
                row[i + half] = x2 * cos[i] + x1 * sin[i];
            }
        };
        let mut q = vec![0f32; t * nh * hd];
        let mut gate = vec![0f32; t * nh * hd];
        for ti in 0..t {
            let (mut cos, mut sin) = (vec![0f32; half], vec![0f32; half]);
            for (i, &f) in self.inv_freq.iter().enumerate() {
                let ang = (pos0 + ti) as f32 * f;
                (cos[i], sin[i]) = ((ang as f64).cos() as f32, (ang as f64).sin() as f32);
            }
            for hh in 0..nh {
                let src = &q_all[(ti * nh + hh) * 2 * hd..(ti * nh + hh + 1) * 2 * hd];
                let dst = &mut q[(ti * nh + hh) * hd..(ti * nh + hh + 1) * hd];
                rmsnorm_row(&src[..hd], &m.q_norm, 1.0, eps, dst);
                rope(dst, &cos, &sin);
                gate[(ti * nh + hh) * hd..(ti * nh + hh + 1) * hd].copy_from_slice(&src[hd..]);
            }
            let mut krow = vec![0f32; nkv * hd];
            for hh in 0..nkv {
                let src = &k_all[(ti * nkv + hh) * hd..(ti * nkv + hh + 1) * hd];
                let dst = &mut krow[hh * hd..(hh + 1) * hd];
                rmsnorm_row(src, &m.k_norm, 1.0, eps, dst);
                rope(dst, &cos, &sin);
            }
            kc.extend_from_slice(&krow);
        }
        vc.extend_from_slice(&v_all);

        let (kc, vc) = (&*kc, &*vc);
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let heads: Vec<Vec<f32>> = (0..t * nh)
            .into_par_iter()
            .map(|idx| {
                let (ti, hh) = (idx / nh, idx % nh);
                let kvh = hh / group;
                let qh = &q[idx * hd..(idx + 1) * hd];
                let len = pos0 + ti + 1;
                let mut p: Vec<f32> =
                    (0..len).map(|j| dot(qh, &kc[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd]) * scale).collect();
                let mx = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for v in p.iter_mut() {
                    *v = (*v - mx).exp();
                    sum += *v;
                }
                let mut o = vec![0f32; hd];
                for (j, &w) in p.iter().enumerate() {
                    let vj = &vc[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                    for (ov, &vv) in o.iter_mut().zip(vj) {
                        *ov += w / sum * vv;
                    }
                }
                let g = &gate[idx * hd..(idx + 1) * hd];
                o.iter_mut().zip(g).for_each(|(ov, &gv)| *ov *= sigmoid(gv));
                o
            })
            .collect();
        matmul(&heads.concat(), t, &m.o)
    }

    /// Greedy continuation of `ids` by `n` tokens (the prompt in one call, then one token at a
    /// time).
    pub fn generate(&self, ids: &[u32], n: usize) -> Vec<u32> {
        let mut st = self.new_state();
        let mut f = self.forward(&mut st, ids, false, false);
        let mut out = Vec::new();
        while out.len() < n {
            let tok = argmax(&f.logits[f.logits.len() - self.cfg.vocab_size..]);
            out.push(tok);
            if out.len() < n {
                f = self.forward(&mut st, &[tok], false, false);
            }
        }
        out
    }
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn add_assign(a: &mut [f32], b: &[f32]) {
    a.iter_mut().zip(b).for_each(|(x, &y)| *x += y);
}
