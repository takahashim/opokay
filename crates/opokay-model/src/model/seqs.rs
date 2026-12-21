//! The sequences a model holds: their KV pages, their state slots, and the snapshots kept for
//! later prompts that begin the same way.

use anyhow::{Result, ensure};
use opokay_core::{KvCache, KvFull, PageCopy, PassRows, SeqId};

use super::State;
use crate::backend::QwenOps;

/// The state of a sequence at the end of its tokens, kept for a later prompt that starts
/// with them. A DeltaNet state cannot be wound back, so a prompt reuses a snapshot only as
/// a whole.
struct Snapshot {
    seq: SeqId,
    slot: u32,
    /// Last use (a counter).
    used: u64,
}

/// The KV arena and the state slots, shared by live sequences and snapshots: a snapshot gives
/// way (least recently used first) when a sequence needs a slot or pages.
pub(super) struct SeqPool {
    pub(super) kv: KvCache,
    free_slots: Vec<u32>,
    snapshots: Vec<Snapshot>,
    max_snapshots: usize,
    clock: u64,
}

/// Copies the KV pages `copies` lists (the arena's copy on write) in the backend's store.
pub(super) fn apply_copies<B: QwenOps>(b: &mut B, store: &mut B::Store, copies: &[PageCopy]) {
    for c in copies {
        b.copy_kv_page(store, c.src, c.dst, c.window);
    }
}

impl SeqPool {
    /// `slots` state slots for sequences and snapshots, at most `max_snapshots` of them kept.
    pub(super) fn new(kv: KvCache, slots: usize, max_snapshots: usize) -> Self {
        SeqPool { kv, free_slots: (0..slots as u32).rev().collect(), snapshots: Vec::new(), max_snapshots, clock: 0 }
    }

    /// The state slots (every sequence freed and every snapshot dropped).
    pub(super) fn slots(&self) -> usize {
        self.free_slots.len()
    }

    /// Whether no sequence holds KV pages.
    pub(super) fn idle(&self) -> bool {
        self.kv.free_pages() == self.kv.total_pages()
    }

    /// A new, empty sequence.
    pub(super) fn new_state<B: QwenOps>(&mut self, b: &mut B, store: &mut B::Store) -> Result<State> {
        let slot = self.take_slot()?;
        b.clear_slot(store, slot);
        Ok(State { seq: self.kv.new_seq(), slot, pos: 0 })
    }

    /// A free state slot, evicting the least recently used snapshot if there is none.
    fn take_slot(&mut self) -> Result<u32> {
        if let Some(s) = self.free_slots.pop() {
            return Ok(s);
        }
        ensure!(self.evict_snapshot(), "every state slot is in use");
        Ok(self.free_slots.pop().expect("an evicted snapshot frees its slot"))
    }

    /// Drops the least recently used snapshot; `false` when there is none.
    fn evict_snapshot(&mut self) -> bool {
        let Some(i) = (0..self.snapshots.len()).min_by_key(|&i| self.snapshots[i].used) else { return false };
        let s = self.snapshots.swap_remove(i);
        self.kv.free_seq(s.seq);
        self.free_slots.push(s.slot);
        true
    }

    /// Drops every snapshot.
    pub(super) fn drop_snapshots(&mut self) {
        while self.evict_snapshot() {}
    }

    /// Keeps the state of `st` (its tokens so far) for a later prompt that starts with them.
    /// Returns `false` when no room could be made for it.
    pub(super) fn snapshot<B: QwenOps>(&mut self, b: &mut B, store: &mut B::Store, st: &State) -> Result<bool> {
        if self.max_snapshots == 0 || st.pos == 0 {
            return Ok(false);
        }
        self.clock += 1;
        let tokens = self.kv.seq_tokens(st.seq);
        if let Some(s) = self.snapshots.iter_mut().find(|s| self.kv.seq_tokens(s.seq) == tokens) {
            s.used = self.clock;
            return Ok(true);
        }
        if self.snapshots.len() >= self.max_snapshots {
            self.evict_snapshot();
        }
        let Ok(slot) = self.take_slot() else { return Ok(false) };
        let mut copies = Vec::new();
        let seq = loop {
            match self.kv.fork(st.seq, st.pos, &mut copies) {
                Ok(seq) => break seq,
                // (the KV arena is full: older snapshots go first)
                Err(e) if e.is::<KvFull>() && self.evict_snapshot() => continue,
                Err(_) => {
                    self.free_slots.push(slot);
                    return Ok(false);
                }
            }
        };
        apply_copies(b, store, &copies);
        b.copy_slot(store, st.slot, slot);
        self.snapshots.push(Snapshot { seq, slot, used: self.clock });
        Ok(true)
    }

    /// A sequence for `prompt` that starts from the longest snapshot whose tokens begin it
    /// (leaving at least one token to feed), or an empty one.
    pub(super) fn resume<B: QwenOps>(&mut self, b: &mut B, store: &mut B::Store, prompt: &[u32]) -> Result<State> {
        let best = (0..self.snapshots.len())
            .filter(|&i| {
                let t = self.kv.seq_tokens(self.snapshots[i].seq);
                t.len() < prompt.len() && prompt.starts_with(t)
            })
            .max_by_key(|&i| self.kv.seq_len(self.snapshots[i].seq));
        let Some(i) = best else { return self.new_state(b, store) };
        self.clock += 1;
        self.snapshots[i].used = self.clock;
        let (src_seq, src_slot) = (self.snapshots[i].seq, self.snapshots[i].slot);
        let len = self.kv.seq_len(src_seq);
        // (a slot for the new sequence: a free one, or one of another snapshot)
        let slot = match self.free_slots.pop() {
            Some(s) => s,
            None => {
                let other = (0..self.snapshots.len()).filter(|&j| j != i).min_by_key(|&j| self.snapshots[j].used);
                let Some(j) = other else {
                    // The only snapshot becomes the sequence itself.
                    let s = self.snapshots.swap_remove(i);
                    return Ok(State { seq: s.seq, slot: s.slot, pos: len });
                };
                let s = self.snapshots.swap_remove(j);
                self.kv.free_seq(s.seq);
                s.slot
            }
        };
        let mut copies = Vec::new();
        let seq = match self.kv.fork(src_seq, len, &mut copies) {
            Ok(seq) => seq,
            Err(e) => {
                self.free_slots.push(slot);
                return Err(e);
            }
        };
        apply_copies(b, store, &copies);
        b.copy_slot(store, src_slot, slot);
        Ok(State { seq, slot, pos: len })
    }

    /// Ends a sequence, freeing its KV pages and state slot.
    pub(super) fn free_state(&mut self, st: State) {
        self.kv.free_seq(st.seq);
        self.free_slots.push(st.slot);
    }

    /// Appends `seqs`' tokens to their sequences (making room by dropping snapshots) and
    /// copies the pages they share, for a pass that computes them.
    pub(super) fn append<B: QwenOps>(
        &mut self,
        b: &mut B,
        store: &mut B::Store,
        seqs: &[(SeqId, &[u32])],
    ) -> Result<PassRows> {
        let mut copies = Vec::new();
        let rows = loop {
            match self.kv.append(seqs, &mut copies) {
                Ok(rows) => break rows,
                // (the KV arena is full: snapshots go first)
                Err(e) if e.is::<KvFull>() && self.evict_snapshot() => copies.clear(),
                Err(e) => return Err(e),
            }
        };
        apply_copies(b, store, &copies);
        Ok(rows)
    }
}
