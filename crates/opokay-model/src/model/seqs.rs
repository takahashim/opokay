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
    kv: KvCache,
    free_slots: Vec<u32>,
    snapshots: Vec<Snapshot>,
    max_snapshots: usize,
    clock: u64,
}

/// Copies the KV pages `copies` lists (the arena's copy on write) in the backend's store.
fn apply_copies<B: QwenOps>(b: &mut B, store: &mut B::Store, copies: &[PageCopy]) {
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
        self.evict_but(None)
    }

    /// [`SeqPool::evict_snapshot`], but not the one of the sequence `keep`.
    fn evict_but(&mut self, keep: Option<SeqId>) -> bool {
        let others = (0..self.snapshots.len()).filter(|&i| Some(self.snapshots[i].seq) != keep);
        let Some(i) = others.min_by_key(|&i| self.snapshots[i].used) else { return false };
        let s = self.snapshots.swap_remove(i);
        self.kv.free_seq(s.seq);
        self.free_slots.push(s.slot);
        true
    }

    /// Runs `f`, which takes KV pages, and copies the pages it lists. While the arena is full
    /// snapshots give way, the least recently used first (never the one of the sequence `keep`).
    fn with_room<B: QwenOps, T>(
        &mut self,
        b: &mut B,
        store: &mut B::Store,
        keep: Option<SeqId>,
        mut f: impl FnMut(&mut KvCache, &mut Vec<PageCopy>) -> Result<T>,
    ) -> Result<T> {
        let mut copies = Vec::new();
        let r = loop {
            match f(&mut self.kv, &mut copies) {
                Err(e) if e.is::<KvFull>() && self.evict_but(keep) => continue,
                r => break r,
            }
        };
        // (also what a failed try listed: the sequence has those pages in its table already)
        apply_copies(b, store, &copies);
        r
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
        let Ok(seq) = self.with_room(b, store, None, |kv, copies| kv.fork(st.seq, st.pos, copies)) else {
            self.free_slots.push(slot);
            return Ok(false);
        };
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
        let (src, src_slot) = (self.snapshots[i].seq, self.snapshots[i].slot);
        let len = self.kv.seq_len(src);
        if self.free_slots.is_empty() {
            self.evict_but(Some(src));
        }
        let Some(slot) = self.free_slots.pop() else { return Ok(self.take_snapshot(src)) };
        match self.with_room(b, store, Some(src), |kv, copies| kv.fork(src, len, copies)) {
            Ok(seq) => {
                b.copy_slot(store, src_slot, slot);
                Ok(State { seq, slot, pos: len })
            }
            Err(e) => {
                self.free_slots.push(slot);
                if e.is::<KvFull>() { Ok(self.take_snapshot(src)) } else { Err(e) }
            }
        }
    }

    /// The snapshot of the sequence `seq` becomes a live sequence itself (there is no room for both).
    fn take_snapshot(&mut self, seq: SeqId) -> State {
        let i = self.snapshots.iter().position(|s| s.seq == seq).expect("a snapshot");
        let s = self.snapshots.swap_remove(i);
        State { seq, slot: s.slot, pos: self.kv.seq_len(seq) }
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
        self.with_room(b, store, None, |kv, copies| kv.append(seqs, copies))
    }

    /// Makes the positions of `st` up to `end` writable without consuming them (a draft head writes
    /// ahead of the sequence), and returns the sequence's page table.
    pub(super) fn reserve_to<B: QwenOps>(
        &mut self,
        b: &mut B,
        store: &mut B::Store,
        st: &State,
        end: usize,
    ) -> Result<&[u32]> {
        let ahead = end.saturating_sub(self.kv.seq_len(st.seq));
        if ahead > 0 {
            self.with_room(b, store, None, |kv, copies| kv.reserve_ahead(st.seq, ahead, copies))?;
        }
        Ok(self.kv.seq_pages(st.seq))
    }

    /// Forgets the tokens of `st` from `st.pos` on.
    pub(super) fn truncate(&mut self, st: &State) {
        self.kv.truncate(st.seq, st.pos);
    }

    /// Pages in the KV arena.
    pub(super) fn pages(&self) -> usize {
        self.kv.total_pages()
    }

    /// Positions a sequence may reach.
    pub(super) fn max_pos(&self) -> usize {
        self.kv.max_pos()
    }
}
