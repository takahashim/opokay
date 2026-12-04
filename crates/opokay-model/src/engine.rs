//! Many generations on one model: [`Engine`] admits requests, feeds their prompts in pieces
//! of `Model::chunk` tokens, and advances every generating sequence by one token per pass
//! (all of them in one pass, `Model::forward_batch`). While a prompt is fed and others
//! generate, a piece of it goes in their pass (`Model::forward_batch_with`,
//! `Model::spec_rounds_with`): the weights are read once for both. Each request has its own sampler and
//! stop tokens; its tokens go to a sink, which can end it early by returning `false`.
//!
//! A prompt starts from the longest snapshot it begins with (`Model::resume`), and the state
//! at the end of the prompt and at the end of the reply is kept as a snapshot, so that the
//! next turn of a conversation feeds only what follows.
//!
//! With the model's MTP head loaded and `Engine::drafts` > 0, a sequence generating alone is
//! decoded speculatively (`Model::spec_round`): the head drafts tokens, one pass verifies
//! them, and the sampler keeps them with their probability (`Sampler::sample_draft`), so the
//! tokens are distributed as without drafts. Sequences generating side by side are decoded
//! one token per pass, as without the head.
//!
//! Without the head, a sequence generating alone takes drafts from the context
//! ([`context_drafts`]) and verifies them in one pass (`Model::lookup_round`) when they promise
//! more tokens per second than a pass of one row; what a pass of `n` rows costs is measured as
//! the engine goes ([`PassTimes`]), since it depends on the model and the device (HISTORY 8.109).

use std::collections::VecDeque;
use std::time::Instant;

use anyhow::Result;

use crate::backend::{MAX_CHECKPOINTS, QwenOps};
use crate::model::{Model, Pending, Piece, SpecRound, State};
use crate::sampler::{Draft, Sampler, SamplerConfig};

pub struct Request {
    pub prompt: Vec<u32>,
    pub sampler: SamplerConfig,
    /// At most this many new tokens.
    pub max_new: usize,
    /// Tokens that end the reply (not sent).
    pub stop: Vec<u32>,
    /// Keep the state after this many prompt tokens as a snapshot: a beginning later prompts
    /// share (a system prompt), which they then start from instead of reading it. The state
    /// at the end of the prompt and of the reply is then not kept (their snapshots would
    /// push this one out).
    pub keep: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// A stop token.
    Stop,
    /// `max_new` tokens.
    Length,
    /// The sink returned `false`.
    Cancelled,
}

#[derive(Debug, Clone)]
pub enum Event {
    Token(u32),
    Done {
        finish: Finish,
        prompt_tokens: usize,
        /// Prompt tokens taken from a snapshot instead of computed.
        reused: usize,
        completion_tokens: usize,
    },
    Error(String),
}

/// Receives a request's events; returning `false` cancels it.
pub type Sink = Box<dyn FnMut(Event) -> bool + Send>;

struct Prefill {
    req: Request,
    sink: Sink,
    st: State,
    reused: usize,
}

struct Active<T> {
    req: Request,
    sink: Sink,
    st: State,
    sampler: Sampler,
    reused: usize,
    out: Vec<u32>,
    /// The token to feed next.
    next: u32,
    /// What a speculative round continues from (`None` once the sequence has been decoded
    /// with others, without the head).
    pend: Option<Pending<T>>,
    /// The drafts kept and tried, decayed by round (an estimate of a draft's chance).
    kept: f64,
    tried: f64,
    /// The same for drafts from the context ([`context_drafts`]), counted at every round
    /// against the tokens chosen, whichever drafts the round took.
    ctx_kept: f64,
    ctx_tried: f64,
}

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

/// Tokens per unit of time with `k` drafts kept with chance `a` (until the first one that is
/// not), a fixed cost `fixed` and `cost` per draft (shares of a step).
fn rate(a: f64, k: usize, fixed: f64, cost: f64) -> f64 {
    (0..=k).map(|i| a.powi(i as i32)).sum::<f64>() / (1.0 + fixed + cost * k as f64)
}

/// The number of drafts in `1..=max` that gives the most tokens per unit of time when each
/// draft is kept with chance `a` (until the first one that is not) and costs `cost` of a
/// step: `(1 + a + ... + a^k) / (1 + cost * k)`.
pub fn best_drafts(a: f64, cost: f64, max: usize) -> usize {
    best(a, 0.0, cost, max).0
}

/// The `k` in `1..=max` with the best [`rate`], and that rate.
fn best(a: f64, fixed: f64, cost: f64, max: usize) -> (usize, f64) {
    (1..=max.max(1)).map(|k| (k, rate(a, k, fixed, cost))).max_by(|x, y| x.1.total_cmp(&y.1)).unwrap_or((1, 0.0))
}

/// What a pass of `n` rows of one sequence takes (ms, decayed), measured as the engine decodes:
/// drafts from the context are verified when they promise more tokens per second. Until a size is
/// measured, a row is taken to cost [`crate::model::ROW_COST`] of a pass of one. The first pass of
/// a size is not counted (it may compile kernels).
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

    /// What a pass of `rows` rows costs, in passes of one row: the measured cost, or that of the
    /// most rows measured below it and one row's [`crate::model::ROW_COST`] more for each row
    /// past them, and not less than that of fewer rows.
    pub fn cost(&self, rows: usize) -> f64 {
        let measured = |r: usize| r > 1 && self.seen[1] >= 2 && self.seen[r] >= 2;
        (2..=rows).fold(1.0, |c, r| {
            if measured(r) { f64::max(c, self.ms[r] / self.ms[1]) } else { c + crate::model::ROW_COST }
        })
    }

    /// The number of drafts in `0..=max` that gives the most tokens per unit of time when each is
    /// kept with chance `a` (until the first one that is not), and that many tokens per pass of
    /// one row. A pass is at most one row longer than the longest tried: the costs of longer
    /// ones are not known, and trying them from the longest down cost more than they gained
    /// (Gemma 4 E4B on the M2, HISTORY 8.109).
    pub fn best(&self, a: f64, max: usize) -> (usize, f64) {
        let tried = (1..self.seen.len()).rev().find(|&r| self.seen[r] > 0).unwrap_or(1);
        (0..=max.min(MAX_CHECKPOINTS).min(tried))
            .map(|k| (k, (0..=k).map(|i| a.powi(i as i32)).sum::<f64>() / self.cost(k + 1)))
            .max_by(|x, y| x.1.total_cmp(&y.1))
            .unwrap_or((0, 1.0))
    }
}

pub struct Engine<B: QwenOps> {
    pub model: Model<B>,
    /// Requests not yet started (no state slot yet).
    queue: VecDeque<(Request, Sink)>,
    /// The request whose prompt is being fed.
    prefill: Option<Prefill>,
    active: Vec<Active<B::Tensor>>,
    /// The most sequences generating at once.
    pub max_active: usize,
    /// The most tokens the MTP head drafts per round (0: no speculation). Used when the model
    /// has the head.
    pub drafts: usize,
    /// Choose the drafts of each round by the sequence's recent acceptance ([`best_drafts`]);
    /// otherwise always `drafts`.
    pub adaptive: bool,
    /// Draw the drafts from the head's distribution (by the request's sampler) rather than take
    /// its most likely token: more of them are kept with a temperature (HISTORY 8.25).
    pub sampled_drafts: bool,
    /// The most drafts taken from the context in a round (0: none), when they promise more
    /// than the head's (HISTORY 8.26).
    pub context_drafts: usize,
    /// Speculative rounds so far by the sequences they took (`[n]`: rounds of `n`).
    pub rounds_of: Vec<usize>,
    /// Feed a piece of the prompt being prefilled in the generating sequences' pass (the
    /// piece then as long as the pass has room for, `Model::chunk` rows in all); otherwise in
    /// a pass of its own.
    pub mix: bool,
    /// Passes that took a piece of a prompt with other sequences' tokens.
    pub mixed_passes: usize,
    /// Without the head: what passes of one sequence take, by rows.
    pub pass_times: PassTimes,
    /// Without the head: rounds that verified drafts from the context, and drafts kept.
    pub lookup_rounds: usize,
    pub lookup_kept: usize,
}

/// A sequence's sampler in a speculative round.
struct Spec<'a> {
    sampler: &'a mut Sampler,
    seen: Vec<u32>,
    sampled: bool,
}

impl crate::model::Speculate for Spec<'_> {
    fn draft(&mut self, logits: &[f32]) -> Draft {
        if self.sampled { self.sampler.draft(logits, &self.seen) } else { Draft::one_hot(crate::argmax(logits)) }
    }

    fn choose(&mut self, logits: &[f32], draft: Option<&Draft>) -> (u32, bool) {
        let r = match draft {
            Some(d) => self.sampler.sample_draft(logits, &self.seen, d),
            None => (self.sampler.sample(logits, &self.seen), false),
        };
        self.seen.push(r.0);
        r
    }
}

impl<B: QwenOps> Engine<B> {
    pub fn new(model: Model<B>, max_active: usize) -> Self {
        Engine {
            model,
            queue: VecDeque::new(),
            prefill: None,
            active: Vec::new(),
            max_active: max_active.max(1),
            drafts: 3,
            adaptive: true,
            sampled_drafts: true,
            context_drafts: MAX_CHECKPOINTS,
            rounds_of: Vec::new(),
            mix: true,
            mixed_passes: 0,
            pass_times: PassTimes::default(),
            lookup_rounds: 0,
            lookup_kept: 0,
        }
    }

    pub fn submit(&mut self, req: Request, sink: Sink) {
        self.queue.push_back((req, sink));
    }

    /// Whether there is work for [`Engine::step`].
    pub fn busy(&self) -> bool {
        !self.queue.is_empty() || self.prefill.is_some() || !self.active.is_empty()
    }

    /// One piece of work: a piece of a prompt, then a decode pass of every generating
    /// sequence. A request's failure ends it with [`Event::Error`]; an `Err` means the model
    /// itself failed (every request in flight is then ended).
    pub fn step(&mut self) -> Result<()> {
        if let Err(e) = self.step_inner() {
            let msg = format!("{e:#}");
            for (_, mut sink) in self.queue.drain(..) {
                sink(Event::Error(msg.clone()));
            }
            if let Some(mut p) = self.prefill.take() {
                (p.sink)(Event::Error(msg.clone()));
                self.model.free_state(p.st);
            }
            for mut a in self.active.drain(..) {
                (a.sink)(Event::Error(msg.clone()));
                self.model.free_state(a.st);
            }
            return Err(e);
        }
        Ok(())
    }

    fn step_inner(&mut self) -> Result<()> {
        self.admit();
        if !self.decode()? {
            self.feed_prompt()?;
        }
        Ok(())
    }

    /// Starts the next queued request when a sequence may be added.
    fn admit(&mut self) {
        if self.prefill.is_some() || self.active.len() >= self.max_active {
            return;
        }
        let Some((req, mut sink)) = self.queue.pop_front() else { return };
        if req.prompt.is_empty() {
            sink(Event::Error("empty prompt".into()));
            return;
        }
        match self.model.resume(&req.prompt) {
            Ok(st) => {
                let reused = st.pos;
                self.prefill = Some(Prefill { req, sink, st, reused });
            }
            Err(e) => {
                sink(Event::Error(format!("{e:#}")));
            }
        }
    }

    /// Feeds the next piece of the prompt being prefilled, in a pass of its own.
    fn feed_prompt(&mut self) -> Result<()> {
        let spec = self.spec_on();
        let Some(p) = &mut self.prefill else { return Ok(()) };
        let p0 = p.st.pos;
        let end = Self::piece_end(&p.req, p0, p0 + self.model.chunk);
        let piece = p.req.prompt[p0..end].to_vec();
        let row = [piece.len() - 1];
        let rows: &[usize] = if end == p.req.prompt.len() { &row } else { &[] };
        let fed = if spec {
            self.model.forward_hidden(&mut p.st, &piece, rows).map(|(l, h)| (l, Some(h)))
        } else {
            self.model.forward_rows(&mut p.st, &piece, rows).map(|l| (l, None))
        };
        match fed {
            Ok((logits, h)) => self.piece_fed(p0, end, logits, h),
            Err(e) => {
                self.prefill_failed(e);
                Ok(())
            }
        }
    }

    /// Ends the request being prefilled with an error.
    fn prefill_failed(&mut self, e: anyhow::Error) {
        let mut p = self.prefill.take().expect("a prefill");
        (p.sink)(Event::Error(format!("{e:#}")));
        self.model.free_state(p.st);
    }

    /// Where the next piece of the prompt being prefilled goes in a pass of `rows` other rows
    /// (`spec`: a verification, whose runs the store keeps checkpoints of): `p0..end` of the
    /// prompt, or `None` (no prompt, or no room: it goes in a pass of its own).
    fn piece_plan(&self, rows: usize, spec: bool) -> Option<(usize, usize)> {
        let p = self.prefill.as_ref().filter(|_| self.mix)?;
        if spec && self.active.len() + 1 > self.model.spec_seqs() {
            return None;
        }
        let room = self.model.chunk.saturating_sub(rows);
        if room == 0 {
            return None;
        }
        let p0 = p.st.pos;
        Some((p0, Self::piece_end(&p.req, p0, p0 + room)))
    }

    /// Where a piece of `req`'s prompt from `p0` ends, at most at `end`: the prompt's end, or
    /// where its state is to be kept ([`Request::keep`]) if the piece would pass it.
    fn piece_end(req: &Request, p0: usize, end: usize) -> usize {
        let end = end.min(req.prompt.len());
        match req.keep {
            Some(k) if p0 < k && k < end => k,
            _ => end,
        }
    }

    /// After the piece `p0..end` of the prompt being prefilled was fed (`logits`: of its last
    /// row at the prompt's end; `h`: its rows' hidden states, with the head): the head takes
    /// its pairs (each row with the token after it; the last piece's wait for the token chosen
    /// after the prompt), and at the prompt's end the first token is sampled and the request
    /// moves to the generating ones.
    fn piece_fed(&mut self, p0: usize, end: usize, logits: Vec<f32>, h: Option<B::Tensor>) -> Result<()> {
        let p = self.prefill.as_mut().expect("a prefill");
        let last = end == p.req.prompt.len();
        let mut pend = None;
        if let Some(h) = h {
            if last {
                pend = Some(Pending { h, next: p.req.prompt[p0 + 1..end].to_vec(), first_pos: p0 + 1 });
            } else if let Err(e) = self.model.mtp(&p.st, &h, &p.req.prompt[p0 + 1..=end], p0 + 1) {
                self.prefill_failed(e);
                return Ok(());
            }
        }
        if !last {
            if p.req.keep == Some(end) {
                self.model.snapshot(&p.st)?;
            }
            return Ok(());
        }
        let p = self.prefill.take().unwrap();
        if p.req.keep.is_none() {
            self.model.snapshot(&p.st)?;
        }
        let mut a = Active {
            sampler: Sampler::new(p.req.sampler.clone()),
            req: p.req,
            sink: p.sink,
            st: p.st,
            reused: p.reused,
            out: Vec::new(),
            next: 0,
            pend: None,
            // (a prior of 0.7 over a few drafts)
            kept: 2.1,
            tried: 3.0,
            ctx_kept: 1.8,
            ctx_tried: 3.0,
        };
        if let Some(finish) = Self::take(&mut a, &logits) {
            self.finish(a, finish, true)?;
        } else {
            a.pend = pend.map(|p| p.then(a.next));
            self.active.push(a);
        }
        Ok(())
    }

    fn spec_on(&self) -> bool {
        self.drafts > 0 && self.model.has_mtp()
    }

    /// Whether the sequence generating alone, without the head, may take drafts from the
    /// context.
    fn lookup_on(&self) -> bool {
        self.drafts > 0 && self.context_drafts > 0 && !self.model.has_mtp() && self.active.len() == 1
    }

    /// The drafts from the context of the sequence generating alone, and how many of them to
    /// verify (0: a pass of its token alone).
    fn lookup_plan(&self) -> (Vec<u32>, usize) {
        let a = &self.active[0];
        let ctx = context_drafts(&a.req.prompt, &a.out, self.context_drafts.min(MAX_CHECKPOINTS));
        if ctx.is_empty() {
            return (ctx, 0);
        }
        let left = a.req.max_new.saturating_sub(a.out.len()).max(1);
        // (the last token of the reply is chosen from the last row: drafts past `left - 1` are
        // not needed)
        let (k, _) = self.pass_times.best(a.ctx_kept / a.ctx_tried, ctx.len().min(left - 1));
        (ctx, k)
    }

    /// Counts the context's drafts `ctx` against the tokens chosen `new` (as far as they go).
    fn count_context(a: &mut Active<B::Tensor>, ctx: &[u32], new: &[u32]) {
        if ctx.is_empty() {
            return;
        }
        let decay = 0.9;
        let same = ctx.iter().zip(new).take_while(|(x, y)| x == y).count();
        let seen = new.len().min(ctx.len());
        a.ctx_kept = a.ctx_kept * decay + same as f64;
        a.ctx_tried = a.ctx_tried * decay + (same + 1).min(seen) as f64;
    }

    /// A round of the sequence generating alone that verifies `k` drafts of `ctx` (no piece of a
    /// prompt goes in its pass).
    fn lookup_decode(&mut self, ctx: Vec<u32>, k: usize) -> Result<bool> {
        let mut a = self.active.pop().expect("one sequence");
        let mut sp = Spec { sampler: &mut a.sampler, seen: a.out.clone(), sampled: false };
        let t = Instant::now();
        let new = self.model.lookup_round(&mut a.st, a.next, &ctx[..k], &mut sp);
        let new = match new {
            Ok(new) => new,
            Err(e) => {
                self.active.push(a);
                return Err(e);
            }
        };
        self.pass_times.record(k + 1, t.elapsed().as_secs_f64() * 1e3);
        self.lookup_rounds += 1;
        self.lookup_kept += new.len() - 1;
        Self::count_context(&mut a, &ctx, &new);
        for (i, &tok) in new.iter().enumerate() {
            // (only the round's last token is not fed: a stop before it leaves the state past
            // the reply, which is then not kept)
            if let Some(finish) = Self::emit(&mut a, tok) {
                self.finish(a, finish, i + 1 == new.len())?;
                return Ok(false);
            }
        }
        self.active.push(a);
        Ok(false)
    }

    /// One token for every generating sequence, in one pass (with a piece of the prompt being
    /// prefilled, if there is room). Whether it took the piece.
    fn decode(&mut self) -> Result<bool> {
        if self.active.is_empty() {
            return Ok(false);
        }
        // (speculation while every sequence has kept the head's input, as many as a round
        // takes; once one is decoded without the head, it goes on without)
        let all = self.active.iter().all(|a| a.pend.is_some());
        if self.spec_on() && all && self.active.len() <= self.model.spec_seqs() {
            return self.spec_decode();
        }
        let lookup = self.lookup_on().then(|| self.lookup_plan());
        if let Some((ctx, k)) = lookup.as_ref().filter(|(_, k)| *k > 0) {
            return self.lookup_decode(ctx.clone(), *k);
        }
        for a in &mut self.active {
            a.pend = None;
        }
        let toks: Vec<[u32; 1]> = self.active.iter().map(|a| [a.next]).collect();
        let plan = self.piece_plan(toks.len(), false);
        let hidden = self.spec_on();
        let t = Instant::now();
        let (logits, piece_out) = {
            let mut items: Vec<(&mut State, &[u32])> =
                self.active.iter_mut().zip(&toks).map(|(a, t)| (&mut a.st, &t[..])).collect();
            let piece = Self::piece(&mut self.prefill, plan, hidden);
            self.model.forward_batch_with(&mut items, piece)?
        };
        if lookup.is_some() && piece_out.is_none() {
            self.pass_times.record(1, t.elapsed().as_secs_f64() * 1e3);
        }
        let mut still = Vec::with_capacity(self.active.len());
        for (mut a, l) in std::mem::take(&mut self.active).into_iter().zip(logits) {
            match Self::take(&mut a, &l) {
                Some(finish) => self.finish(a, finish, true)?,
                None => {
                    if let Some((ctx, _)) = &lookup {
                        let tok = a.next;
                        Self::count_context(&mut a, ctx, &[tok]);
                    }
                    still.push(a)
                }
            }
        }
        self.active = still;
        self.after_piece(plan, piece_out)
    }

    /// The piece `plan` of the prompt being prefilled, for a pass.
    fn piece<'a>(prefill: &'a mut Option<Prefill>, plan: Option<(usize, usize)>, hidden: bool) -> Option<Piece<'a>> {
        let ((p0, end), p) = (plan?, prefill.as_mut()?);
        Some(Piece { st: &mut p.st, ids: &p.req.prompt[p0..end], logits: end == p.req.prompt.len(), hidden })
    }

    /// Finishes the piece a pass took, if it took one; whether it did.
    fn after_piece(
        &mut self,
        plan: Option<(usize, usize)>,
        out: Option<crate::model::PieceOut<B::Tensor>>,
    ) -> Result<bool> {
        let (Some((p0, end)), Some(out)) = (plan, out) else { return Ok(false) };
        self.mixed_passes += 1;
        self.piece_fed(p0, end, out.logits, out.h)?;
        Ok(true)
    }

    /// A speculative round for the generating sequences (in one [`Model::spec_rounds_with`],
    /// with a piece of the prompt being prefilled if there is room). Whether it took the piece.
    fn spec_decode(&mut self) -> Result<bool> {
        let max = self.drafts.min(MAX_CHECKPOINTS);
        let cost = self.model.draft_cost();
        let fixed = self.model.mtp_feed_cost();
        let mut pends = Vec::with_capacity(self.active.len());
        // Each one's drafts: the head's, or the context's when they promise more.
        let mut plans: Vec<(usize, Vec<u32>, usize)> = Vec::with_capacity(self.active.len());
        for a in &mut self.active {
            pends.push(a.pend.take().expect("a pending round"));
            let left = a.req.max_new.saturating_sub(a.out.len()).max(1);
            let (k, mtp_rate) =
                if self.adaptive { best(a.kept / a.tried, 0.0, cost, max) } else { (max, f64::INFINITY) };
            let k = k.min(left);
            let ctx = context_drafts(&a.req.prompt, &a.out, self.context_drafts.min(MAX_CHECKPOINTS));
            let mut given = 0;
            if !ctx.is_empty() {
                let (kc, r) = best(a.ctx_kept / a.ctx_tried, fixed, crate::model::ROW_COST, ctx.len().min(left));
                if r > mtp_rate {
                    given = kc;
                }
            }
            plans.push((k, ctx, given));
        }
        // (the verification's rows: each one's last token and its drafts, as `spec_rounds`)
        let rows: usize = plans.iter().map(|&(k, _, given)| 1 + if given > 0 { given } else { k.clamp(1, max) }).sum();
        let plan = self.piece_plan(rows, true);
        let (news, piece_out) = {
            let sampled = self.sampled_drafts;
            // (each sequence's state and sampler, borrowed apart)
            let (sts, mut sps): (Vec<&mut State>, Vec<Spec>) = self
                .active
                .iter_mut()
                .map(|a| (&mut a.st, Spec { sampler: &mut a.sampler, seen: a.out.clone(), sampled }))
                .unzip();
            let mut rounds: Vec<SpecRound<B::Tensor>> = sts
                .into_iter()
                .zip(sps.iter_mut())
                .zip(pends.iter_mut())
                .zip(&plans)
                .map(|(((st, sp), pend), plan)| SpecRound {
                    st,
                    pend,
                    k: plan.0,
                    given: &plan.1[..plan.2],
                    sp: sp as &mut dyn crate::model::Speculate,
                })
                .collect();
            let n = rounds.len();
            if self.rounds_of.len() <= n {
                self.rounds_of.resize(n + 1, 0);
            }
            self.rounds_of[n] += 1;
            let piece = Self::piece(&mut self.prefill, plan, true);
            self.model.spec_rounds_with(&mut rounds, piece)?
        };
        let decay = 0.9;
        let mut still = Vec::with_capacity(self.active.len());
        for ((mut a, (new, pend)), (k, ctx, given)) in
            std::mem::take(&mut self.active).into_iter().zip(news.into_iter().zip(pends)).zip(plans)
        {
            // (drafts kept: all but the last token; tried: up to the first not kept)
            if given == 0 {
                let kept = new.len() - 1;
                a.kept = a.kept * decay + kept as f64;
                a.tried = a.tried * decay + (kept + 1).min(k) as f64;
            }
            Self::count_context(&mut a, &ctx, &new);
            let mut ended = None;
            for (i, &tok) in new.iter().enumerate() {
                // (only the round's last token is not fed: a stop before it leaves the state
                // past the reply, which is then not kept)
                if let Some(finish) = Self::emit(&mut a, tok) {
                    ended = Some((finish, i + 1 == new.len()));
                    break;
                }
            }
            match ended {
                Some((finish, clean)) => self.finish(a, finish, clean)?,
                None => {
                    a.pend = Some(pend);
                    still.push(a);
                }
            }
        }
        self.active = still;
        self.after_piece(plan, piece_out)
    }

    /// Samples from a sequence's last logits and sends the token; the reason it ends, if it
    /// does.
    fn take(a: &mut Active<B::Tensor>, logits: &[f32]) -> Option<Finish> {
        let tok = a.sampler.sample(logits, &a.out);
        Self::emit(a, tok)
    }

    /// Sends a chosen token; the reason the reply ends, if it does.
    fn emit(a: &mut Active<B::Tensor>, tok: u32) -> Option<Finish> {
        if a.req.stop.contains(&tok) {
            return Some(Finish::Stop);
        }
        a.out.push(tok);
        if !(a.sink)(Event::Token(tok)) {
            return Some(Finish::Cancelled);
        }
        a.next = tok;
        (a.out.len() >= a.req.max_new).then_some(Finish::Length)
    }

    /// Ends a reply; `clean`: the state holds exactly the prompt and the reply (not tokens
    /// fed past a stop), so that it can be kept as a snapshot.
    fn finish(&mut self, mut a: Active<B::Tensor>, finish: Finish, clean: bool) -> Result<()> {
        // (the last token is sent but not fed; the snapshot ends with the tokens fed)
        if finish == Finish::Stop && clean && a.req.keep.is_none() {
            self.model.snapshot(&a.st)?;
        }
        (a.sink)(Event::Done {
            finish,
            prompt_tokens: a.req.prompt.len(),
            reused: a.reused,
            completion_tokens: a.out.len(),
        });
        self.model.free_state(a.st);
        Ok(())
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn context_drafts_follow_the_latest_match() {
        use super::context_drafts;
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
        use super::PassTimes;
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
        assert!((t.cost(4) - (1.2 + 2.0 * crate::model::ROW_COST)).abs() < 1e-9);
        assert_eq!(t.best(0.9, 7).0, 2);
        // M2's Gemma 4 E4B (HISTORY 8.98): 2 rows as 1, 3 rows 1.4, 4 rows 2.1 passes of one
        let mut t = PassTimes::default();
        for (rows, ms) in [(1, 42.0), (2, 43.0), (3, 59.0), (4, 90.0), (8, 100.0)] {
            t.record(rows, 1000.0);
            t.record(rows, ms);
        }
        assert!((t.cost(2) - 43.0 / 42.0).abs() < 1e-9);
        assert!((t.cost(6) - (90.0 / 42.0 + 2.0 * crate::model::ROW_COST)).abs() < 1e-9);
        assert_eq!(t.best(0.6, 7).0, 1);
        assert_eq!(t.best(0.95, 3).0, 2);
        // (drafts seldom kept: none)
        assert_eq!(t.best(0.02, 7).0, 0);
    }

    use super::best_drafts;

    #[test]
    fn more_drafts_when_they_are_kept() {
        // (a draft costing a quarter of a step, as on the 9B)
        assert_eq!(best_drafts(0.9, 0.24, 3), 3);
        assert_eq!(best_drafts(0.5, 0.24, 3), 1);
        assert_eq!(best_drafts(0.9, 0.24, 1), 1);
        // (cheap drafts, as on the 27B)
        assert!(best_drafts(0.6, 0.12, 3) > best_drafts(0.6, 0.3, 3));
    }
}
