//! How many drafts a speculative round verifies: the drafts from the context
//! ([`context_drafts`]), each sequence's estimate of how often drafts are kept ([`Rate`]),
//! what a verification costs ([`DraftCost`]: a share of a step per draft with the MTP head,
//! measured passes without it, [`PassTimes`]) and the choice that gives the most tokens per
//! unit of time ([`DraftPolicy`]). The engine runs the rounds; this module only decides.

use std::time::Instant;

use crate::backend::MAX_CHECKPOINTS;
use crate::model::ROW_COST;

/// Drafts from the context (prompt lookup): the tokens that followed the latest earlier
/// occurrence of the last [`CONTEXT_MATCH`] tokens of `prompt` + `out`, at most `max`.
pub fn context_drafts(prompt: &[u32], out: &[u32], max: usize) -> Vec<u32> {
    let n = CONTEXT_MATCH;
    let len = prompt.len() + out.len();
    let at = |i: usize| if i < prompt.len() { prompt[i] } else { out[i - prompt.len()] };
    if len <= n || max == 0 {
        return Vec::new();
    }
    let key: Vec<u32> = (len - n..len).map(at).collect();
    // (the latest start s < len - n whose n tokens are the key)
    for s in (0..len - n).rev() {
        if at(s + n - 1) == key[n - 1] && (0..n - 1).all(|i| at(s + i) == key[i]) {
            return (s + n..(s + n + max).min(len)).map(at).collect();
        }
    }
    Vec::new()
}

/// Tokens a context draft has to follow (HISTORY 8.26: with 3 the drafts were right 56-82% of
/// the time they were found in a rewrite of code and in thinking, with 2 less often).
pub const CONTEXT_MATCH: usize = 3;

/// How often a sequence's drafts are kept: the drafts kept and tried, decayed by round.
#[derive(Debug, Clone, Copy)]
pub struct Rate {
    kept: f64,
    tried: f64,
}

impl Rate {
    /// What a round's counts weigh against the earlier ones'.
    const DECAY: f64 = 0.9;

    /// A prior: `kept` drafts of `tried`.
    pub fn prior(kept: f64, tried: f64) -> Self {
        Rate { kept, tried }
    }

    /// The chance a draft is kept.
    pub fn estimate(&self) -> f64 {
        self.kept / self.tried
    }

    /// Counts a round that kept `kept` drafts of the `tried` it looked at.
    pub fn observe(&mut self, kept: usize, tried: usize) {
        self.kept = self.kept * Self::DECAY + kept as f64;
        self.tried = self.tried * Self::DECAY + tried as f64;
    }

    /// Counts the drafts `drafts` against the tokens chosen `chosen` (as far as both go):
    /// kept up to the first that differs, tried up to and with it.
    /// No drafts: nothing is counted.
    pub fn observe_tokens(&mut self, drafts: &[u32], chosen: &[u32]) {
        if drafts.is_empty() {
            return;
        }
        let same = drafts.iter().zip(chosen).take_while(|(x, y)| x == y).count();
        self.observe(same, (same + 1).min(chosen.len().min(drafts.len())));
    }
}

/// What a verification costs by the drafts it carries, in passes of one row.
pub trait DraftCost {
    fn of(&self, drafts: usize) -> f64;
}

/// A cost estimated from shares of a step: `1 + fixed + per_draft * drafts` (the MTP head's
/// drafts, by the bytes they read).
#[derive(Debug, Clone, Copy)]
pub struct Linear {
    pub fixed: f64,
    pub per_draft: f64,
}

impl DraftCost for Linear {
    fn of(&self, drafts: usize) -> f64 {
        1.0 + self.fixed + self.per_draft * drafts as f64
    }
}

/// The number of drafts in `ks` that gives the most tokens per unit of time when each is kept
/// with chance `a` (until the first one that is not): `(1 + a + … + a^k) / cost.of(k)`, and
/// that rate.
pub fn best_k(a: f64, ks: std::ops::RangeInclusive<usize>, cost: &dyn DraftCost) -> (usize, f64) {
    ks.map(|k| (k, (0..=k).map(|i| a.powi(i as i32)).sum::<f64>() / cost.of(k)))
        .max_by(|x, y| x.1.total_cmp(&y.1))
        .unwrap_or((0, 1.0))
}

/// The number of drafts in `1..=max` that gives the most tokens per unit of time when each
/// draft is kept with chance `a` (until the first one that is not) and costs `cost` of a
/// step: `(1 + a + ... + a^k) / (1 + cost * k)`.
pub fn best_drafts(a: f64, cost: f64, max: usize) -> usize {
    best_k(a, 1..=max.max(1), &Linear { fixed: 0.0, per_draft: cost }).0
}

/// What a pass of `n` rows of one sequence takes (ms, decayed), measured as the engine decodes:
/// drafts from the context are verified when they promise more tokens per second. Until a size is
/// measured, a row is taken to cost [`ROW_COST`] of a pass of one. The first pass of a size is not
/// counted (it may compile kernels).
#[derive(Debug, Clone)]
pub struct PassTimes {
    ms: [f64; MAX_CHECKPOINTS + 2],
    seen: [u32; MAX_CHECKPOINTS + 2],
}

impl Default for PassTimes {
    fn default() -> Self {
        PassTimes { ms: [0.0; MAX_CHECKPOINTS + 2], seen: [0; MAX_CHECKPOINTS + 2] }
    }
}

impl PassTimes {
    /// Counts a pass of `rows` rows that took `ms`.
    pub fn record(&mut self, rows: usize, ms: f64) {
        let Some(seen) = self.seen.get_mut(rows) else { return };
        *seen += 1;
        match *seen {
            1 => {}
            2 => self.ms[rows] = ms,
            _ => self.ms[rows] = 0.8 * self.ms[rows] + 0.2 * ms,
        }
    }

    /// Counts a pass of `rows` rows that began at `start`.
    pub fn record_since(&mut self, rows: usize, start: Instant) {
        self.record(rows, start.elapsed().as_secs_f64() * 1e3);
    }

    /// What a pass of `rows` rows costs, in passes of one row: the measured cost, or that of the
    /// most rows measured below it and one row's [`ROW_COST`] more for each row past them, and
    /// not less than that of fewer rows.
    pub fn cost(&self, rows: usize) -> f64 {
        let measured = |r: usize| r > 1 && self.seen[1] >= 2 && self.seen[r] >= 2;
        (2..=rows).fold(1.0, |c, r| if measured(r) { f64::max(c, self.ms[r] / self.ms[1]) } else { c + ROW_COST })
    }

    /// The number of drafts in `0..=max` that gives the most tokens per unit of time when each is
    /// kept with chance `a` (until the first one that is not), and that many tokens per pass of
    /// one row. A pass is at most one row longer than the longest tried: the costs of longer
    /// ones are not known, and trying them from the longest down cost more than they gained
    /// (Gemma 4 E4B on the M2, HISTORY 8.109).
    pub fn best(&self, a: f64, max: usize) -> (usize, f64) {
        let tried = (1..self.seen.len()).rev().find(|&r| self.seen[r] > 0).unwrap_or(1);
        best_k(a, 0..=max.min(MAX_CHECKPOINTS).min(tried), self)
    }
}

impl DraftCost for PassTimes {
    /// A pass of the sequence's token and `drafts` drafts.
    fn of(&self, drafts: usize) -> f64 {
        self.cost(drafts + 1)
    }
}

/// A sequence's estimates of how often drafts are kept.
#[derive(Debug, Clone, Copy)]
pub struct Acceptance {
    /// The MTP head's drafts.
    pub mtp: Rate,
    /// Drafts from the context, counted at every round against the tokens chosen, whichever
    /// drafts the round took.
    pub ctx: Rate,
}

impl Default for Acceptance {
    fn default() -> Self {
        // (a prior of 0.7 over a few drafts for the head's, 0.6 for the context's)
        Acceptance { mtp: Rate::prior(2.1, 3.0), ctx: Rate::prior(1.8, 3.0) }
    }
}

/// The drafts of a sequence's speculative round with the MTP head.
#[derive(Debug, Clone)]
pub struct DraftPlan {
    /// The head's drafts (when the context's are not taken).
    pub mtp_k: usize,
    /// The drafts the context offers.
    pub ctx: Vec<u32>,
    /// How many of them the round takes instead of the head's (0: the head's).
    pub given: usize,
}

impl DraftPlan {
    /// The rows the round verifies: the last token and the drafts (at least one of the head's,
    /// as `Model::spec_rounds` drafts).
    pub fn rows(&self, max: usize) -> usize {
        1 + if self.given > 0 { self.given } else { self.mtp_k.clamp(1, max) }
    }
}

/// How the engine drafts.
#[derive(Debug, Clone)]
pub struct DraftPolicy {
    /// The most tokens the MTP head drafts per round (0: no speculation). Used when the model
    /// has the head.
    pub drafts: usize,
    /// Choose the drafts of each round by the sequence's recent acceptance ([`best_drafts`]);
    /// otherwise always `drafts`.
    pub adaptive: bool,
    /// Draw the drafts from the head's distribution (by the request's sampler) rather than take
    /// its most likely token: more of them are kept with a temperature (HISTORY 8.25).
    pub sampled: bool,
    /// The most drafts taken from the context in a round (0: none), when they promise more
    /// than the head's (HISTORY 8.26).
    pub context_drafts: usize,
    /// Without the head: what passes of one sequence take, by rows.
    pub pass_times: PassTimes,
}

impl Default for DraftPolicy {
    fn default() -> Self {
        DraftPolicy {
            drafts: 3,
            adaptive: true,
            sampled: true,
            context_drafts: MAX_CHECKPOINTS,
            pass_times: PassTimes::default(),
        }
    }
}

impl DraftPolicy {
    /// The drafts the context offers after `prompt` + `out`.
    pub fn context(&self, prompt: &[u32], out: &[u32]) -> Vec<u32> {
        context_drafts(prompt, out, self.context_drafts.min(MAX_CHECKPOINTS))
    }

    /// The most drafts the head makes in a round.
    pub fn max_mtp(&self) -> usize {
        self.drafts.min(MAX_CHECKPOINTS)
    }

    /// A round with the MTP head for a sequence with `left` tokens to go: the head's drafts,
    /// or the context's when they promise more. `head`: what each head's draft costs;
    /// `ctx`: what the context's cost (they are verified, but the head's input is fed too).
    pub fn mtp_plan(
        &self,
        acc: &Acceptance,
        ctx: Vec<u32>,
        left: usize,
        head: &dyn DraftCost,
        given_cost: &dyn DraftCost,
    ) -> DraftPlan {
        let max = self.max_mtp();
        let (k, mtp_rate) =
            if self.adaptive { best_k(acc.mtp.estimate(), 1..=max.max(1), head) } else { (max, f64::INFINITY) };
        let mtp_k = k.min(left);
        let mut given = 0;
        if !ctx.is_empty() {
            let (kc, r) = best_k(acc.ctx.estimate(), 1..=ctx.len().min(left).max(1), given_cost);
            if r > mtp_rate {
                given = kc;
            }
        }
        DraftPlan { mtp_k, ctx, given }
    }

    /// Without the head, for the sequence generating alone with `left` tokens to go: how many of
    /// the context's drafts `ctx` to verify (0: a pass of its token alone).
    pub fn lookup_k(&self, acc: &Acceptance, ctx: &[u32], left: usize) -> usize {
        if ctx.is_empty() {
            return 0;
        }
        // (the last token of the reply is chosen from the last row: drafts past `left - 1` are
        // not needed)
        self.pass_times.best(acc.ctx.estimate(), ctx.len().min(left - 1)).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_drafts_follow_the_latest_match() {
        // prompt: 1 2 3 4 5 | 1 2 3 9; out: 7 1 2 3 -> after the latest "1 2 3": 9
        let prompt = [1, 2, 3, 4, 5, 1, 2, 3, 9];
        assert_eq!(context_drafts(&prompt, &[7, 1, 2, 3], 4), vec![9, 7, 1, 2]);
        assert_eq!(context_drafts(&prompt, &[7, 1, 2, 3], 1), vec![9]);
        // the match may run into the reply, and end with the context
        assert_eq!(context_drafts(&[5, 6], &[7, 5, 6, 7, 5, 6, 7], 9), vec![5, 6, 7]);
        assert!(context_drafts(&prompt, &[8, 8], 4).is_empty());
        assert!(context_drafts(&[1, 2], &[], 4).is_empty());
    }

    #[test]
    fn drafts_by_what_passes_take() {
        let mut t = PassTimes::default();
        // (nothing tried: one draft, a row longer than a pass of one)
        assert_eq!(t.best(0.9, 7).0, 1);
        assert_eq!(t.best(0.9, 0), (0, 1.0));
        // (a row longer than the longest tried, by ROW_COST from the longest measured)
        t.record(1, 1000.0); // (the first is not counted)
        t.record(1, 42.0);
        t.record(2, 1000.0);
        t.record(2, 50.4);
        assert!((t.cost(2) - 1.2).abs() < 1e-9);
        assert!((t.cost(4) - (1.2 + 2.0 * ROW_COST)).abs() < 1e-9);
        assert_eq!(t.best(0.9, 7).0, 2);
        // M2's Gemma 4 E4B (HISTORY 8.98): 2 rows as 1, 3 rows 1.4, 4 rows 2.1 passes of one
        let mut t = PassTimes::default();
        for (rows, ms) in [(1, 42.0), (2, 43.0), (3, 59.0), (4, 90.0), (8, 100.0)] {
            t.record(rows, 1000.0);
            t.record(rows, ms);
        }
        assert!((t.cost(2) - 43.0 / 42.0).abs() < 1e-9);
        assert!((t.cost(6) - (90.0 / 42.0 + 2.0 * ROW_COST)).abs() < 1e-9);
        assert_eq!(t.best(0.6, 7).0, 1);
        assert_eq!(t.best(0.95, 3).0, 2);
        // (drafts seldom kept: none)
        assert_eq!(t.best(0.02, 7).0, 0);
    }

    #[test]
    fn more_drafts_when_they_are_kept() {
        // (a draft costing a quarter of a step, as on the 9B)
        assert_eq!(best_drafts(0.9, 0.24, 3), 3);
        assert_eq!(best_drafts(0.5, 0.24, 3), 1);
        assert_eq!(best_drafts(0.9, 0.24, 1), 1);
        // (cheap drafts, as on the 27B)
        assert!(best_drafts(0.6, 0.12, 3) > best_drafts(0.6, 0.3, 3));
    }

    #[test]
    fn rates_count_up_to_the_first_draft_not_kept() {
        let mut r = Rate::prior(1.0, 2.0);
        r.observe_tokens(&[1, 2, 3], &[1, 2, 9, 4]);
        // (kept 2, tried 3: 1 * 0.9 + 2 over 2 * 0.9 + 3)
        assert!((r.estimate() - 2.9 / 4.8).abs() < 1e-12);
        // (the chosen tokens end first: tried as far as they go)
        let mut r = Rate::prior(1.0, 2.0);
        r.observe_tokens(&[1, 2, 3], &[1]);
        assert!((r.estimate() - 1.9 / 2.8).abs() < 1e-12);
        // (no drafts: not counted, not decayed)
        r.observe_tokens(&[], &[5]);
        assert!((r.estimate() - 1.9 / 2.8).abs() < 1e-12);
    }
}
