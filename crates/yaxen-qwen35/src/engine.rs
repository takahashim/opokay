//! Many generations on one model: [`Engine`] admits requests, feeds their prompts in pieces
//! of `Model::chunk` tokens, and advances every generating sequence by one token per pass
//! (all of them in one pass, `Model::forward_batch`). Each request has its own sampler and
//! stop tokens; its tokens go to a sink, which can end it early by returning `false`.
//!
//! A prompt starts from the longest snapshot it begins with (`Model::resume`), and the state
//! at the end of the prompt and at the end of the reply is kept as a snapshot, so that the
//! next turn of a conversation feeds only what follows.

use std::collections::VecDeque;

use anyhow::Result;

use crate::backend::QwenOps;
use crate::model::{Model, State};
use crate::sampler::{Sampler, SamplerConfig};

pub struct Request {
    pub prompt: Vec<u32>,
    pub sampler: SamplerConfig,
    /// At most this many new tokens.
    pub max_new: usize,
    /// Tokens that end the reply (not sent).
    pub stop: Vec<u32>,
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

struct Pending {
    req: Request,
    sink: Sink,
    st: State,
    reused: usize,
}

struct Active {
    req: Request,
    sink: Sink,
    st: State,
    sampler: Sampler,
    reused: usize,
    out: Vec<u32>,
    /// The token to feed next.
    next: u32,
}

pub struct Engine<B: QwenOps> {
    pub model: Model<B>,
    /// Requests not yet started (no state slot yet).
    queue: VecDeque<(Request, Sink)>,
    /// The request whose prompt is being fed.
    prefill: Option<Pending>,
    active: Vec<Active>,
    /// The most sequences generating at once.
    pub max_active: usize,
}

impl<B: QwenOps> Engine<B> {
    pub fn new(model: Model<B>, max_active: usize) -> Self {
        Engine { model, queue: VecDeque::new(), prefill: None, active: Vec::new(), max_active: max_active.max(1) }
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
        self.feed_prompt()?;
        self.decode()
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
                self.prefill = Some(Pending { req, sink, st, reused });
            }
            Err(e) => {
                sink(Event::Error(format!("{e:#}")));
            }
        }
    }

    /// Feeds the next piece of the prompt being prefilled; at its end, samples the first
    /// token and moves the request to the generating ones.
    fn feed_prompt(&mut self) -> Result<()> {
        let Some(p) = &mut self.prefill else { return Ok(()) };
        let end = (p.st.pos + self.model.chunk).min(p.req.prompt.len());
        let piece = p.req.prompt[p.st.pos..end].to_vec();
        let last = end == p.req.prompt.len();
        let row = [piece.len() - 1];
        let rows: &[usize] = if last { &row } else { &[] };
        let logits = match self.model.forward_rows(&mut p.st, &piece, rows) {
            Ok(l) => l,
            Err(e) => {
                let mut p = self.prefill.take().unwrap();
                (p.sink)(Event::Error(format!("{e:#}")));
                self.model.free_state(p.st);
                return Ok(());
            }
        };
        if !last {
            return Ok(());
        }
        let p = self.prefill.take().unwrap();
        self.model.snapshot(&p.st)?;
        let mut a = Active {
            sampler: Sampler::new(p.req.sampler.clone()),
            req: p.req,
            sink: p.sink,
            st: p.st,
            reused: p.reused,
            out: Vec::new(),
            next: 0,
        };
        if let Some(finish) = Self::take(&mut a, &logits) {
            self.finish(a, finish)?;
        } else {
            self.active.push(a);
        }
        Ok(())
    }

    /// One token for every generating sequence, in one pass.
    fn decode(&mut self) -> Result<()> {
        if self.active.is_empty() {
            return Ok(());
        }
        let toks: Vec<[u32; 1]> = self.active.iter().map(|a| [a.next]).collect();
        let logits = {
            let mut items: Vec<(&mut State, &[u32])> =
                self.active.iter_mut().zip(&toks).map(|(a, t)| (&mut a.st, &t[..])).collect();
            self.model.forward_batch(&mut items)?
        };
        let mut still = Vec::with_capacity(self.active.len());
        for (mut a, l) in std::mem::take(&mut self.active).into_iter().zip(logits) {
            match Self::take(&mut a, &l) {
                Some(finish) => self.finish(a, finish)?,
                None => still.push(a),
            }
        }
        self.active = still;
        Ok(())
    }

    /// Samples from a sequence's last logits and sends the token; the reason it ends, if it
    /// does.
    fn take(a: &mut Active, logits: &[f32]) -> Option<Finish> {
        let tok = a.sampler.sample(logits, &a.out);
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

    fn finish(&mut self, mut a: Active, finish: Finish) -> Result<()> {
        // (the last token is sent but not fed; the snapshot ends with the tokens fed)
        if finish == Finish::Stop {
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
