//! Sampling the next token from logits: penalties, temperature, top-k, top-p, min-p.
//!
//! The defaults of `SamplerConfig::default()` are those of Qwen3.8's `generation_config.json`
//! (temperature 1.0, top-k 20, top-p 0.95). Temperature 0 is greedy. The random numbers come from a
//! small generator seeded by the config, so a run repeats exactly.

#[derive(Debug, Clone)]
pub struct SamplerConfig {
    /// 0 picks the most likely token.
    pub temperature: f32,
    /// Keep this many most likely tokens (0 keeps all).
    pub top_k: usize,
    /// Keep the smallest set of tokens whose probabilities add up to this (1 keeps all).
    pub top_p: f32,
    /// Drop tokens less likely than this fraction of the most likely one (0 keeps all).
    pub min_p: f32,
    /// Divides the positive logits (and multiplies the negative ones) of tokens seen before (1 is off).
    pub repetition_penalty: f32,
    /// Subtracted once from the logit of every token seen before (0 is off).
    pub presence_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        SamplerConfig {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            seed: 0,
        }
    }
}

impl SamplerConfig {
    pub fn greedy() -> Self {
        SamplerConfig { temperature: 0.0, ..Default::default() }
    }
}

/// A drafted token and the distribution it was drawn from (`q`: tokens with probabilities that
/// add up to 1; a draft taken as the most likely token is one-hot).
#[derive(Debug, Clone)]
pub struct Draft {
    pub token: u32,
    pub q: Vec<(u32, f32)>,
}

impl Draft {
    pub fn one_hot(token: u32) -> Self {
        Draft { token, q: vec![(token, 1.0)] }
    }

    fn q_of(&self, t: u32) -> f32 {
        self.q.iter().find(|x| x.0 == t).map_or(0.0, |x| x.1)
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    state: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let state = cfg.seed;
        Sampler { cfg, state }
    }

    /// SplitMix64.
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform number in `[0, 1)`.
    fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// The next token. `seen` are the tokens the penalties look at (usually the generated ones).
    pub fn sample(&mut self, logits: &[f32], seen: &[u32]) -> u32 {
        match self.distribution(logits, seen) {
            Dist::One(t) => t,
            Dist::Probs { idx, p } => {
                let norm: f32 = p.iter().sum();
                let mut r = self.uniform() * norm;
                for (i, &x) in p.iter().enumerate() {
                    r -= x;
                    if r < 0.0 {
                        return idx[i];
                    }
                }
                idx[p.len() - 1]
            }
        }
    }

    /// A draft from a draft model's logits: drawn as [`Sampler::sample`] would (greedy: the
    /// most likely token, one-hot), with the distribution it came from.
    pub fn draft(&mut self, logits: &[f32], seen: &[u32]) -> Draft {
        match self.distribution(logits, seen) {
            Dist::One(t) => Draft::one_hot(t),
            Dist::Probs { idx, p } => {
                let norm: f32 = p.iter().sum();
                let mut r = self.uniform() * norm;
                let mut token = idx[p.len() - 1];
                for (i, &x) in p.iter().enumerate() {
                    r -= x;
                    if r < 0.0 {
                        token = idx[i];
                        break;
                    }
                }
                Draft { token, q: idx.into_iter().zip(p.into_iter().map(|x| x / norm)).collect() }
            }
        }
    }

    /// The next token when a draft model proposed `draft`: the draft is kept with probability
    /// `min(1, p / q)` of it (`p` this sampler's, `q` the draft's), and otherwise a token is
    /// drawn from `max(0, p - q)`, so that the tokens are distributed as with
    /// [`Sampler::sample`] (speculative sampling). Returns the token and whether it is the draft.
    pub fn sample_draft(&mut self, logits: &[f32], seen: &[u32], draft: &Draft) -> (u32, bool) {
        match self.distribution(logits, seen) {
            Dist::One(t) => (t, t == draft.token),
            Dist::Probs { idx, p } => {
                let norm: f32 = p.iter().sum();
                let pd = idx.iter().position(|&t| t == draft.token).map_or(0.0, |i| p[i] / norm);
                let qd = draft.q_of(draft.token);
                if self.uniform() * qd < pd {
                    return (draft.token, true);
                }
                let rest: Vec<f32> = idx.iter().zip(&p).map(|(&t, &x)| (x / norm - draft.q_of(t)).max(0.0)).collect();
                let total: f32 = rest.iter().sum();
                if total <= 0.0 {
                    // (p and q the same up to rounding, and the draft lost: draw from p)
                    let t = self.sample(logits, seen);
                    return (t, t == draft.token);
                }
                let mut r = self.uniform() * total;
                for (i, &x) in rest.iter().enumerate() {
                    r -= x;
                    if r < 0.0 && x > 0.0 {
                        return (idx[i], false);
                    }
                }
                let last = rest.iter().rposition(|&x| x > 0.0).expect("some of the rest is left");
                (idx[last], false)
            }
        }
    }

    /// What `sample` draws from: one token (greedy), or the kept candidates, most likely
    /// first, with their unnormalised probabilities.
    fn distribution(&self, logits: &[f32], seen: &[u32]) -> Dist {
        let c = &self.cfg;
        let mut l = logits.to_vec();
        if c.repetition_penalty != 1.0 || c.presence_penalty != 0.0 {
            let mut done = std::collections::HashSet::new();
            for &t in seen {
                if (t as usize) < l.len() && done.insert(t) {
                    let x = &mut l[t as usize];
                    if c.repetition_penalty != 1.0 {
                        *x = if *x > 0.0 { *x / c.repetition_penalty } else { *x * c.repetition_penalty };
                    }
                    *x -= c.presence_penalty;
                }
            }
        }
        if c.temperature <= 0.0 {
            return Dist::One(crate::argmax(&l));
        }
        // Candidates, most likely first.
        let mut idx: Vec<u32> = (0..l.len() as u32).collect();
        let by_logit = |a: &u32, b: &u32| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b));
        if c.top_k > 0 && c.top_k < idx.len() {
            idx.select_nth_unstable_by(c.top_k - 1, by_logit);
            idx.truncate(c.top_k);
        }
        idx.sort_unstable_by(by_logit);
        let max = l[idx[0] as usize];
        let mut p: Vec<f32> = idx.iter().map(|&i| ((l[i as usize] - max) / c.temperature).exp()).collect();
        let total: f32 = p.iter().sum();
        p.iter_mut().for_each(|x| *x /= total);
        let mut keep = p.len();
        if c.top_p < 1.0 {
            let mut acc = 0.0;
            keep = p
                .iter()
                .position(|&x| {
                    acc += x;
                    acc >= c.top_p
                })
                .map_or(p.len(), |i| i + 1);
        }
        if c.min_p > 0.0 {
            let floor = p[0] * c.min_p;
            keep = keep.min(p.iter().position(|&x| x < floor).unwrap_or(p.len()));
        }
        idx.truncate(keep);
        p.truncate(keep);
        Dist::Probs { idx, p }
    }
}

enum Dist {
    One(u32),
    Probs { idx: Vec<u32>, p: Vec<f32> },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(f: impl FnOnce(&mut SamplerConfig)) -> Sampler {
        let mut c = SamplerConfig::default();
        f(&mut c);
        Sampler::new(c)
    }

    #[test]
    fn greedy_and_top_k_one_pick_the_largest() {
        let l = [0.1, 2.0, -1.0, 1.9];
        assert_eq!(Sampler::new(SamplerConfig::greedy()).sample(&l, &[]), 1);
        assert_eq!(cfg(|c| c.top_k = 1).sample(&l, &[]), 1);
    }

    #[test]
    fn the_same_seed_repeats() {
        let l: Vec<f32> = (0..100).map(|i| (i % 7) as f32).collect();
        let run = |seed| {
            let mut s = cfg(|c| {
                c.seed = seed;
                c.top_k = 0;
                c.top_p = 1.0;
            });
            (0..20).map(|_| s.sample(&l, &[])).collect::<Vec<_>>()
        };
        assert_eq!(run(1), run(1));
        assert_ne!(run(1), run(2));
    }

    #[test]
    fn frequencies_follow_the_probabilities() {
        // softmax([ln 1, ln 2, ln 7]) = [0.1, 0.2, 0.7]
        let l = [0.0f32, 2f32.ln(), 7f32.ln()];
        let mut s = cfg(|c| {
            c.top_k = 0;
            c.top_p = 1.0;
        });
        let mut n = [0usize; 3];
        for _ in 0..20_000 {
            n[s.sample(&l, &[]) as usize] += 1;
        }
        for (got, want) in n.iter().zip([0.1, 0.2, 0.7]) {
            assert!((*got as f64 / 20_000.0 - want).abs() < 0.015, "{n:?}");
        }
    }

    #[test]
    fn top_p_and_min_p_cut_the_tail() {
        let l = [0.0f32, 2f32.ln(), 7f32.ln()];
        // top_p 0.7: the most likely token alone reaches it.
        let mut s = cfg(|c| {
            c.top_k = 0;
            c.top_p = 0.7;
        });
        assert!((0..200).all(|_| s.sample(&l, &[]) == 2));
        // min_p 0.25: 0.2 / 0.7 > 0.25 stays, 0.1 / 0.7 < 0.25 goes.
        let mut s = cfg(|c| {
            c.top_k = 0;
            c.top_p = 1.0;
            c.min_p = 0.25;
        });
        assert!((0..500).all(|_| s.sample(&l, &[]) != 0));
    }

    /// With a draft, the tokens come out as often as without: kept with the draft's
    /// probability, else drawn from the others.
    #[test]
    fn drafts_keep_the_distribution() {
        let l = [0.0f32, 2f32.ln(), 7f32.ln()];
        for draft in [0u32, 1, 2] {
            let mut s = cfg(|c| {
                c.top_k = 0;
                c.top_p = 1.0;
            });
            let (mut n, mut kept) = ([0usize; 3], 0);
            for _ in 0..30_000 {
                let (t, k) = s.sample_draft(&l, &[], &Draft::one_hot(draft));
                n[t as usize] += 1;
                kept += k as usize;
                assert_eq!(k, t == draft);
            }
            for (got, want) in n.iter().zip([0.1, 0.2, 0.7]) {
                assert!((*got as f64 / 30_000.0 - want).abs() < 0.015, "draft {draft}: {n:?}");
            }
            let pd = [0.1, 0.2, 0.7][draft as usize];
            assert!((kept as f64 / 30_000.0 - pd).abs() < 0.015);
        }
        // Greedy: the draft is kept when it is the largest.
        let mut g = Sampler::new(SamplerConfig::greedy());
        assert_eq!(g.sample_draft(&l, &[], &Draft::one_hot(2)), (2, true));
        assert_eq!(g.sample_draft(&l, &[], &Draft::one_hot(1)), (2, false));
    }

    /// Drafts drawn from another distribution `q`: the tokens still follow `p`, and a draft is
    /// kept as often as `sum min(p, q)`.
    #[test]
    fn sampled_drafts_keep_the_distribution() {
        let p = [0.1f32, 0.2, 0.7];
        let l = p.map(f32::ln);
        let q = [0.5f32, 0.3, 0.2];
        let ql = q.map(f32::ln);
        let mut s = cfg(|c| {
            c.top_k = 0;
            c.top_p = 1.0;
        });
        let (mut n, mut kept) = ([0usize; 3], 0);
        let runs = 40_000;
        for _ in 0..runs {
            let d = s.draft(&ql, &[]);
            let (t, k) = s.sample_draft(&l, &[], &d);
            assert_eq!(k, t == d.token);
            n[t as usize] += 1;
            kept += k as usize;
        }
        for (got, want) in n.iter().zip(p) {
            assert!((*got as f64 / runs as f64 - want as f64).abs() < 0.012, "{n:?}");
        }
        let want: f32 = p.iter().zip(q).map(|(a, b)| a.min(b)).sum();
        assert!((kept as f64 / runs as f64 - want as f64).abs() < 0.012, "kept {kept}");
    }

    #[test]
    fn penalties_push_seen_tokens_down() {
        let l = [3.0f32, 2.9, -1.0];
        let mut s = Sampler::new(SamplerConfig { repetition_penalty: 1.5, ..SamplerConfig::greedy() });
        assert_eq!(s.sample(&l, &[0]), 1);
        let mut s = Sampler::new(SamplerConfig { presence_penalty: 0.5, ..SamplerConfig::greedy() });
        assert_eq!(s.sample(&l, &[0, 0, 0]), 1);
        // Negative logits are multiplied: the seen token gets less likely, not more.
        let l = [-1.0f32, -1.1];
        let mut s = Sampler::new(SamplerConfig { repetition_penalty: 2.0, ..SamplerConfig::greedy() });
        assert_eq!(s.sample(&l, &[0]), 1);
    }
}
