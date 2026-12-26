//! The weights of a layer, as the models but Qwen4 have it (`qwen4` has its own, of the same mixers
//! and experts), and how many of their bytes a token reads.

use crate::backend::{AttnSpec, DeltaNetWeights, MoeWeights};

pub(super) enum Mixer<W> {
    Linear {
        qkv: W,
        z: W,
        /// `[b; a]`
        ba: W,
        out: W,
        small: DeltaNetWeights<W>,
    },
    /// Qwen3.5's gated attention (`q` holds each head's query and gate) and, with `bias` and no
    /// norms, Qwen2's plain attention.
    Full {
        q: W,
        k: W,
        v: W,
        o: W,
        q_norm: Option<W>,
        k_norm: Option<W>,
        /// Qwen2's biases of q, k and v.
        bias: Option<[W; 3]>,
    },
    /// Gemma 4's attention (`GemmaOps::attention`): no output gate; `v` absent in 26B-A4B's
    /// global layers (the keys' projection serves). `kv`: the layer's own K projection and its
    /// norm, or (E2B, E4B's last layers) the layer whose K and V it reads.
    Attn { spec: AttnSpec, q: W, kv: Result<(W, W), usize>, v: Option<W>, o: W, q_norm: W },
}

/// The MLP of a layer, or its experts.
pub(super) enum Ffn<W> {
    Dense {
        /// `[gate; up]`
        gate_up: W,
        down: W,
    },
    Moe {
        experts: MoeWeights<W>,
        /// The shared expert: `[gate; up]` and down.
        gate_up: W,
        down: W,
    },
    /// Gemma 4's: an MLP and the experts side by side, each normed before and after, their
    /// sum normed again. The router reads the layer's input normed by `router_norm` (`1 +
    /// router_norm` = its scale over `sqrt(hidden)`), the experts read it normed by `pre_moe`.
    Gemma { gate_up: W, down: W, post_mlp: W, experts: MoeWeights<W>, router_norm: W, pre_moe: W, post_moe: W, post: W },
    /// Gemma 4's without experts (12B, 31B, E2B, E4B): the MLP, normed before (`ffn_norm`) and
    /// after (`post`).
    GemmaDense { gate_up: W, down: W, post: W },
}

/// A Gemma 4 layer's use of its per-layer input `p` (E2B, E4B), after the MLP's residual:
/// `x += rmsnorm(proj · (gelu(gate · x) * p), post)`.
pub(super) struct PerLayer<W> {
    pub(super) gate: W,
    pub(super) proj: W,
    pub(super) post: W,
}

/// Gemma 4's per-layer inputs (E2B, E4B): for a token and a layer, `dim` values, the token's
/// row of `table` (every layer's side by side) times `sqrt(dim / 2)` plus the same slice of
/// `rmsnorm(proj · x / sqrt(hidden), norm) / sqrt(2)`, `x` being the scaled embedding.
pub(super) struct PerLayerInputs<W> {
    pub(super) table: W,
    pub(super) proj: W,
    /// `norm / sqrt(2) - 1` (as `QwenOps::rmsnorm` takes it).
    pub(super) norm: W,
    pub(super) dim: usize,
}

pub(super) struct Layer<W> {
    pub(super) in_norm: W,
    /// After the mixer (qwen35: with the residual, before the FFN; Gemma 4: on the mixer's
    /// output, before the residual).
    pub(super) post_norm: W,
    pub(super) mixer: Mixer<W>,
    pub(super) ffn: Ffn<W>,
    /// Gemma 4: the norm before the MLP (`ffn_norm`).
    pub(super) ffn_norm: Option<W>,
    /// Gemma 4 E2B, E4B.
    pub(super) per_layer: Option<PerLayer<W>>,
    /// A factor on the layer's output (Gemma 4's `layer_output_scale`, else 1).
    pub(super) out_scale: f32,
}

/// Bytes a token reads of some weights.
#[derive(Clone, Copy, Default)]
pub(super) struct Read {
    pub(super) all: usize,
    /// Those of the experts among them, which each row of a pass takes of its own.
    pub(super) experts: usize,
}

impl std::ops::AddAssign for Read {
    fn add_assign(&mut self, o: Self) {
        self.all += o.all;
        self.experts += o.experts;
    }
}

impl std::iter::Sum for Read {
    fn sum<I: Iterator<Item = Self>>(it: I) -> Self {
        it.fold(Read::default(), |mut a, r| {
            a += r;
            a
        })
    }
}

impl<W> Mixer<W> {
    pub(super) fn matrices(&self) -> Vec<&W> {
        match self {
            Mixer::Linear { qkv, z, ba, out, .. } => vec![qkv, z, ba, out],
            Mixer::Full { q, k, v, o, .. } => vec![q, k, v, o],
            Mixer::Attn { q, kv, v, o, .. } => {
                [q, o].into_iter().chain(kv.as_ref().ok().map(|(k, _)| k)).chain(v.as_ref()).collect()
            }
        }
    }
}

impl<W> Ffn<W> {
    pub(super) fn experts(&self) -> Option<&MoeWeights<W>> {
        match self {
            Ffn::Moe { experts, .. } | Ffn::Gemma { experts, .. } => Some(experts),
            Ffn::Dense { .. } | Ffn::GemmaDense { .. } => None,
        }
    }

    /// What a token reads: the MLP (or the shared expert), and of the experts the router and
    /// `used` of them. `size`: a weight's bytes.
    pub(super) fn read(&self, size: &impl Fn(&W) -> usize) -> Read {
        let (Ffn::Dense { gate_up, down }
        | Ffn::GemmaDense { gate_up, down, .. }
        | Ffn::Moe { gate_up, down, .. }
        | Ffn::Gemma { gate_up, down, .. }) = self;
        let mlp = size(gate_up) + size(down);
        let Some(e) = self.experts() else { return Read { all: mlp, experts: 0 } };
        let experts = (size(&e.gate_up) + size(&e.down)) * e.used / e.experts;
        Read { all: mlp + size(&e.router) + experts, experts }
    }
}

impl<W> Layer<W> {
    pub(super) fn read(&self, size: &impl Fn(&W) -> usize) -> Read {
        let mut r = self.ffn.read(size);
        r.all += self.mixer.matrices().into_iter().map(size).sum::<usize>();
        r.all += self.per_layer.as_ref().map_or(0, |p| size(&p.gate) + size(&p.proj));
        r
    }
}
