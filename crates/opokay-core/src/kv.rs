//! Paged KV bookkeeping: which arena pages each sequence owns, prefixes shared between
//! sequences, and the finished sequences kept for reuse.
//!
//! Host-side only: the page contents live in the backend's `Kv`. An operation that needs
//! pages copied pushes them to its `copies` argument, and the caller makes the copies
//! (in order, before the next pass) whether or not the operation then succeeds: the page
//! tables already point at the copies.
//!
//! Layers that attend within a sliding window may have a smaller arena of their own
//! ([`KvCache::with_window`]): a sequence then holds, of those layers, only the pages its
//! next rows can read, and gives the earlier ones back as it grows.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};

use crate::page::{PAGE, slot};
use crate::pass::{PassMeta, PassRows};

/// Shortest common prefix worth reusing (shorter ones are recomputed).
pub const MIN_REUSE: usize = 16;
/// Finished sequences kept for reuse at most.
pub const MAX_CACHED: usize = 32;

/// Identifies a sequence in a model's KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SeqId(u64);

/// Page `src` is to be copied to page `dst`: in every layer of the arena, or with `window`
/// in every layer of the sliding-window layers' arena (the pages of the two are numbered
/// apart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageCopy {
    pub src: u32,
    pub dst: u32,
    pub window: bool,
}

#[derive(Debug, Clone, Default)]
struct Seq {
    pages: Vec<u32>,
    len: usize,
    /// The tokens consumed so far (`tokens.len() == len`), for prefix matching.
    tokens: Vec<u32>,
    /// With a window arena: its page of each page of positions, as `pages` (the two grow
    /// together); those before `wfirst` were given back and are not to be read.
    wpages: Vec<u32>,
    wfirst: usize,
}

/// Page allocation with reference counts (shared prefixes).
struct PagePool {
    refs: Vec<u32>,
    free: Vec<u32>,
}

impl PagePool {
    fn new(pages: usize) -> Self {
        PagePool { refs: vec![0; pages], free: (0..pages as u32).rev().collect() }
    }
    fn alloc(&mut self) -> Option<u32> {
        let p = self.free.pop()?;
        self.refs[p as usize] = 1;
        Some(p)
    }
    fn retain(&mut self, p: u32) {
        self.refs[p as usize] += 1;
    }
    fn release(&mut self, p: u32) {
        let r = &mut self.refs[p as usize];
        *r -= 1;
        if *r == 0 {
            self.free.push(p);
        }
    }
    fn is_shared(&self, p: u32) -> bool {
        self.refs[p as usize] > 1
    }
}

/// The arena of the layers that attend within a sliding window.
struct Window {
    pool: PagePool,
    /// Positions before a sequence's end that stay readable.
    reach: usize,
}

impl Window {
    /// The first page a sequence of `len` positions keeps.
    fn first_kept(&self, len: usize) -> usize {
        len.saturating_sub(self.reach) / PAGE
    }
}

/// Finished sequences kept for prefix reuse, by last use.
#[derive(Default)]
struct PrefixCache {
    entries: Vec<(SeqId, u64)>,
    clock: u64,
}

impl PrefixCache {
    /// Makes `id` the most recently used entry (adding it if needed).
    fn touch(&mut self, id: SeqId) {
        self.remove(id);
        self.clock += 1;
        self.entries.push((id, self.clock));
    }

    /// Whether `id` was an entry.
    fn remove(&mut self, id: SeqId) -> bool {
        let before = self.entries.len();
        self.entries.retain(|(c, _)| *c != id);
        self.entries.len() != before
    }

    fn least_recent(&self) -> Option<SeqId> {
        self.entries.iter().min_by_key(|(_, t)| *t).map(|(id, _)| *id)
    }

    fn ids(&self) -> impl Iterator<Item = SeqId> + '_ {
        self.entries.iter().map(|(id, _)| *id)
    }
}

/// The error of a [`KvCache::fork`] or [`KvCache::append`] that found no free page (other errors,
/// as a context past `max_pos`, are not this one): a caller may free pages and try again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvFull;

impl std::fmt::Display for KvFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("KV cache is full")
    }
}

impl std::error::Error for KvFull {}

/// The sequences of one model's KV arena.
pub struct KvCache {
    pool: PagePool,
    seqs: HashMap<SeqId, Seq>,
    next_id: u64,
    max_pos: usize,
    prefix: PrefixCache,
    /// Keep finished sequences and reuse their KV for prompts sharing a prefix.
    reuse: bool,
    window: Option<Window>,
}

impl KvCache {
    /// An arena of `pages` pages for positions `< max_pos`, with prefix reuse.
    pub fn new(pages: usize, max_pos: usize) -> Self {
        KvCache {
            pool: PagePool::new(pages),
            seqs: HashMap::new(),
            next_id: 0,
            max_pos,
            prefix: PrefixCache::default(),
            reuse: true,
            window: None,
        }
    }

    /// With an arena of `pages` pages for the layers that attend within a sliding window: of
    /// those layers a sequence keeps the pages of its last `reach` positions (the window, and
    /// what a kernel reads before it), and the earlier ones return to that arena as it grows.
    /// A pass's rows then carry their slots and page tables there too
    /// ([`PassMeta::wkv_slot`], [`PassMeta::wpages`]).
    pub fn with_window(mut self, pages: usize, reach: usize) -> Self {
        self.window = Some(Window { pool: PagePool::new(pages), reach });
        self
    }

    /// Turns prefix reuse on or off (off also drops the sequences kept for it).
    pub fn set_prefix_reuse(&mut self, on: bool) {
        self.reuse = on;
        if !on {
            self.clear_prefix_cache();
        }
    }

    fn insert(&mut self, seq: Seq) -> SeqId {
        let id = SeqId(self.next_id);
        self.next_id += 1;
        self.seqs.insert(id, seq);
        id
    }

    pub fn new_seq(&mut self) -> SeqId {
        self.insert(Seq::default())
    }

    pub fn free_seq(&mut self, id: SeqId) {
        self.prefix.remove(id);
        if let Some(s) = self.seqs.remove(&id) {
            for p in s.pages {
                self.pool.release(p);
            }
            if let Some(w) = &mut self.window {
                for &p in &s.wpages[s.wfirst.min(s.wpages.len())..] {
                    w.pool.release(p);
                }
            }
        }
    }

    /// Frees the least recently used kept sequence; `false` when none is kept.
    fn evict_one(&mut self) -> bool {
        let Some(id) = self.prefix.least_recent() else { return false };
        self.free_seq(id);
        true
    }

    /// Evicts kept sequences until `n` pages are free, and `wn` of the window arena (or none
    /// is kept). Pages shared with live sequences are freed only when their last owner goes.
    fn ensure_free(&mut self, n: usize, wn: usize) {
        while (self.pool.free.len() < n || self.window.as_ref().is_some_and(|w| w.pool.free.len() < wn))
            && self.evict_one()
        {}
    }

    /// Drops every kept sequence.
    pub fn clear_prefix_cache(&mut self) {
        while self.evict_one() {}
    }

    /// Creates a sequence for `prompt` without processing it: with prefix reuse, the
    /// sequence shares the KV of the longest common prefix with a kept sequence (always
    /// leaving at least the last prompt token to compute). Returns the sequence and the
    /// number of prompt tokens already in it.
    pub fn begin(&mut self, prompt: &[u32], copies: &mut Vec<PageCopy>) -> Result<(SeqId, usize)> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let Some((src, mut keep)) = self.best_prefix(prompt) else { return Ok((self.new_seq(), 0)) };
        // Whole pages are shared; only a partly used last page is copied, which needs a
        // free page. Make room without evicting `src` itself (with the arena full of live
        // sequences it would go last otherwise), and when no page can be had, reuse just
        // the whole pages.
        let kept = self.prefix.remove(src);
        if !keep.is_multiple_of(PAGE) {
            self.ensure_free(1, 1);
            if self.pool.free.is_empty() || self.window.as_ref().is_some_and(|w| w.pool.free.is_empty()) {
                keep = keep / PAGE * PAGE;
            }
        }
        if kept {
            self.prefix.touch(src);
        }
        if keep >= MIN_REUSE
            && let Ok(s) = self.fork(src, keep, copies)
        {
            return Ok((s, keep));
        }
        Ok((self.new_seq(), 0))
    }

    /// The kept sequence sharing the longest prefix with `prompt` (the first of equals),
    /// and how many tokens of it to reuse, when that is at least `MIN_REUSE`.
    fn best_prefix(&self, prompt: &[u32]) -> Option<(SeqId, usize)> {
        if !self.reuse {
            return None;
        }
        let mut best: Option<(SeqId, usize)> = None;
        for id in self.prefix.ids() {
            let seq = &self.seqs[&id];
            let lcp = seq.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len() - 1);
            // (a sequence that went on far past the common prefix no longer has the window's pages before it)
            let readable = self.window.as_ref().is_none_or(|w| seq.wfirst <= w.first_kept(lcp));
            if readable && best.is_none_or(|(_, b)| lcp > b) {
                best = Some((id, lcp));
            }
        }
        best.filter(|&(_, keep)| keep >= MIN_REUSE)
    }

    /// Ends a sequence: keeps it for prefix reuse (LRU, at most `MAX_CACHED`) or frees it.
    pub fn finish(&mut self, id: SeqId) {
        if !self.reuse || self.seq_len(id) < MIN_REUSE {
            self.free_seq(id);
            return;
        }
        self.trim_window(id);
        self.prefix.touch(id);
        while self.prefix.entries.len() > MAX_CACHED && self.evict_one() {}
    }

    pub fn seq_len(&self, id: SeqId) -> usize {
        self.seqs.get(&id).map_or(0, |s| s.len)
    }

    /// The pages of a sequence (its page table).
    pub fn seq_pages(&self, id: SeqId) -> &[u32] {
        self.seqs.get(&id).map_or(&[], |s| &s.pages)
    }

    /// Makes positions `[len, len + n)` of `id` writable without consuming them (for a pass
    /// that writes ahead of the sequence: a speculative draft head).
    pub fn reserve_ahead(&mut self, id: SeqId, n: usize, copies: &mut Vec<PageCopy>) -> Result<()> {
        self.reserve(id, n, copies)
    }

    /// The tokens a sequence has consumed.
    pub fn seq_tokens(&self, id: SeqId) -> &[u32] {
        self.seqs.get(&id).map_or(&[], |s| &s.tokens)
    }

    /// The pages of a sequence in the window arena, by page of positions (those before the
    /// second value were given back). Empty without that arena.
    pub fn seq_window_pages(&self, id: SeqId) -> (&[u32], usize) {
        self.seqs.get(&id).map_or((&[], 0), |s| (&s.wpages, s.wfirst))
    }

    /// Free pages left in the arena.
    pub fn free_pages(&self) -> usize {
        self.pool.free.len()
    }

    /// Free pages left in the window arena, and its pages (`None` without one).
    pub fn window_pages(&self) -> Option<(usize, usize)> {
        self.window.as_ref().map(|w| (w.pool.free.len(), w.pool.refs.len()))
    }

    /// Gives back the window arena's pages that `id`'s next rows cannot read.
    fn trim_window(&mut self, id: SeqId) {
        let (Some(w), Some(s)) = (&mut self.window, self.seqs.get_mut(&id)) else { return };
        let first = w.first_kept(s.len).min(s.wpages.len());
        for &page in s.wpages.iter().take(first).skip(s.wfirst) {
            w.pool.release(page);
        }
        s.wfirst = s.wfirst.max(first);
    }

    /// Pages in the arena.
    pub fn total_pages(&self) -> usize {
        self.pool.refs.len()
    }

    /// Positions a sequence may reach.
    pub fn max_pos(&self) -> usize {
        self.max_pos
    }

    /// Forgets the tokens at positions `>= len` (their pages beyond `len` are released).
    pub fn truncate(&mut self, id: SeqId, len: usize) {
        let Some(s) = self.seqs.get_mut(&id) else { return };
        assert!(len <= s.len, "truncate beyond the end");
        s.len = len;
        s.tokens.truncate(len);
        for p in s.pages.drain(len.div_ceil(PAGE)..) {
            self.pool.release(p);
        }
        if let Some(w) = &mut self.window {
            // (a sequence is only cut back within what it last appended: the rows of a
            // verification that did not hold)
            assert!(s.wfirst <= w.first_kept(len), "truncate to before the window's pages");
            let from = len.div_ceil(PAGE).max(s.wfirst).min(s.wpages.len());
            for p in s.wpages.drain(from..) {
                w.pool.release(p);
            }
        }
    }

    /// A new sequence sharing the first `len` tokens of `id` (whole pages are shared; a
    /// partially used last page is copied).
    pub fn fork(&mut self, id: SeqId, len: usize, copies: &mut Vec<PageCopy>) -> Result<SeqId> {
        let src = self.seqs.get(&id).context("unknown sequence")?;
        ensure!(len <= src.len, "fork beyond the end");
        let full = len / PAGE;
        let wfirst = match &self.window {
            Some(w) => w.first_kept(len),
            None => 0,
        };
        ensure!(src.wfirst <= wfirst, "the window's pages before position {len} are gone");
        let partial = match len.is_multiple_of(PAGE) {
            true => None,
            false => Some(self.pool.alloc().ok_or(KvFull)?),
        };
        let wpartial = match (&mut self.window, partial) {
            (Some(w), Some(p)) => match w.pool.alloc() {
                Some(wp) => Some(wp),
                None => {
                    self.pool.release(p);
                    return Err(KvFull.into());
                }
            },
            _ => None,
        };
        let mut pages = src.pages[..full].to_vec();
        for &p in &pages {
            self.pool.retain(p);
        }
        if let Some(dst) = partial {
            copies.push(PageCopy { src: src.pages[full], dst, window: false });
            pages.push(dst);
        }
        let mut wpages = Vec::new();
        if let Some(w) = &mut self.window {
            wpages = src.wpages[..full].to_vec();
            for &p in &wpages[wfirst..] {
                w.pool.retain(p);
            }
            if let Some(dst) = wpartial {
                copies.push(PageCopy { src: src.wpages[full], dst, window: true });
                wpages.push(dst);
            }
        }
        let tokens = src.tokens[..len].to_vec();
        Ok(self.insert(Seq { pages, len, tokens, wpages, wfirst }))
    }

    /// Makes positions `[len, len + n)` of `id` writable: allocates missing pages and
    /// copies shared ones (copy on write).
    fn reserve(&mut self, id: SeqId, n: usize, copies: &mut Vec<PageCopy>) -> Result<()> {
        // Pages that will be allocated: new ones plus shared ones to copy.
        let (need, wneed) = {
            let s = self.seqs.get(&id).context("unknown sequence")?;
            let end = s.len + n;
            // Before evicting anything: a pass that cannot run should not flush the cache.
            ensure!(end <= self.max_pos, "context length {end} exceeds the limit {}", self.max_pos);
            let range = s.len / PAGE..end.div_ceil(PAGE);
            let need = range.clone().filter(|&pi| pi >= s.pages.len() || self.pool.is_shared(s.pages[pi])).count();
            let wneed = match &self.window {
                Some(w) => range.filter(|&pi| pi >= s.wpages.len() || w.pool.is_shared(s.wpages[pi])).count(),
                None => 0,
            };
            (need, wneed)
        };
        // (what the rows from here on cannot read goes back first: the sequence's own room)
        self.trim_window(id);
        self.ensure_free(need, wneed);
        let s = self.seqs.get_mut(&id).context("unknown sequence")?;
        for pi in s.len / PAGE..(s.len + n).div_ceil(PAGE) {
            if pi < s.pages.len() {
                let p = s.pages[pi];
                if self.pool.is_shared(p) {
                    let q = self.pool.alloc().ok_or(KvFull)?;
                    copies.push(PageCopy { src: p, dst: q, window: false });
                    self.pool.release(p);
                    s.pages[pi] = q;
                }
            } else {
                s.pages.push(self.pool.alloc().ok_or(KvFull)?);
            }
        }
        let Some(w) = &mut self.window else { return Ok(()) };
        for pi in s.len / PAGE..(s.len + n).div_ceil(PAGE) {
            if pi < s.wpages.len() {
                let p = s.wpages[pi];
                if w.pool.is_shared(p) {
                    let q = w.pool.alloc().ok_or(KvFull)?;
                    copies.push(PageCopy { src: p, dst: q, window: true });
                    w.pool.release(p);
                    s.wpages[pi] = q;
                }
            } else {
                s.wpages.push(w.pool.alloc().ok_or(KvFull)?);
            }
        }
        Ok(())
    }

    /// Appends `items[i] = (seq, tokens)` to their sequences, making room for them, and
    /// returns the rows of the pass that computes them.
    pub fn append(&mut self, items: &[(SeqId, &[u32])], copies: &mut Vec<PageCopy>) -> Result<PassRows> {
        for (id, t) in items {
            self.reserve(*id, t.len(), copies)?;
        }
        let mut meta = PassMeta::default();
        let mut last = Vec::with_capacity(items.len());
        let windowed = self.window.is_some();
        for (id, toks) in items {
            let s = self.seqs.get_mut(id).unwrap();
            let off = meta.pages.len() as u32;
            meta.pages.extend_from_slice(&s.pages);
            if windowed {
                // (a table as long as the other one, so that the same offsets serve both; the
                // pages given back stand as the first one kept: no row reads through them)
                let kept = s.wpages.get(s.wfirst).copied().unwrap_or(0);
                meta.wpages.extend(s.wpages.iter().enumerate().map(|(pi, &p)| if pi < s.wfirst { kept } else { p }));
            }
            for (j, &t) in toks.iter().enumerate() {
                let pos = s.len + j;
                meta.ids.push(t);
                meta.pos.push(pos as u32);
                meta.kv_slot.push(slot(&s.pages, pos) as u32);
                if windowed {
                    meta.wkv_slot.push(slot(&s.wpages, pos) as u32);
                }
                meta.pt_off.push(off);
            }
            s.len += toks.len();
            s.tokens.extend_from_slice(toks);
            last.push(meta.ids.len() - 1);
        }
        Ok(PassRows { meta, last })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(kv: &mut KvCache, id: SeqId, toks: &[u32]) -> Vec<PageCopy> {
        let mut copies = Vec::new();
        kv.append(&[(id, toks)], &mut copies).unwrap();
        copies
    }

    #[test]
    fn a_shared_page_is_copied_before_it_is_written() {
        let mut kv = KvCache::new(4, 1024);
        let a = kv.new_seq();
        let toks: Vec<u32> = (0..150).collect();
        assert!(run(&mut kv, a, &toks).is_empty());
        let mut copies = Vec::new();
        // Sharing 140 tokens: page 0 shared, page 1 (partly used) copied.
        let b = kv.fork(a, 140, &mut copies).unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!((kv.seq_len(b), kv.free_pages()), (140, 1));
        // Writing into the shared first page of a third sequence copies it.
        let c = kv.fork(a, PAGE, &mut Vec::new()).unwrap();
        kv.truncate(c, 100);
        let copies = run(&mut kv, c, &[7]);
        assert_eq!(copies.len(), 1);
        assert_ne!(copies[0].src, copies[0].dst);
        assert_eq!(kv.seq_tokens(c).len(), 101);
    }

    #[test]
    fn a_full_arena_is_told_from_a_context_too_long() {
        let mut kv = KvCache::new(2, 3 * PAGE);
        let (a, b) = (kv.new_seq(), kv.new_seq());
        run(&mut kv, a, &vec![1; 2 * PAGE]);
        let full = kv.append(&[(b, &[2][..])], &mut Vec::new()).err().expect("no free page");
        assert!(full.is::<KvFull>());
        let long = kv.append(&[(a, &vec![1; PAGE + 1][..])], &mut Vec::new()).err().expect("past max_pos");
        assert!(!long.is::<KvFull>());
    }

    #[test]
    fn kept_sequences_are_evicted_least_recent_first() {
        let mut kv = KvCache::new(3, 1024);
        let (a, b) = (kv.new_seq(), kv.new_seq());
        run(&mut kv, a, &[1; 20]);
        run(&mut kv, b, &[2; 20]);
        kv.finish(a);
        kv.finish(b);
        assert_eq!(kv.free_pages(), 1);
        // A prompt sharing `a`'s prefix reuses it and makes it the most recent.
        let (c, reused) = kv.begin(&[1; 30], &mut Vec::new()).unwrap();
        assert_eq!(reused, 20);
        kv.free_seq(c);
        // Needing two pages evicts `b` first, then `a`.
        let d = kv.new_seq();
        run(&mut kv, d, &[3; 2 * PAGE]);
        assert_eq!(kv.seq_len(b), 0);
        assert_eq!(kv.seq_len(a), 20);
    }

    /// A cache of 64 pages with a window arena of `wpages` pages and a reach of two pages.
    fn windowed(wpages: usize) -> KvCache {
        KvCache::new(64, 64 * PAGE).with_window(wpages, 2 * PAGE)
    }

    #[test]
    fn a_growing_sequence_gives_back_the_window_pages_behind_it() {
        let mut kv = windowed(6);
        let a = kv.new_seq();
        let mut written = std::collections::HashMap::new();
        for step in 0..40 {
            // (passes of 100 rows: the sequence has 4,000 positions in the end, 32 pages)
            let rows = kv.append(&[(a, &[step; 100][..])], &mut Vec::new()).unwrap();
            let m = &rows.meta;
            assert_eq!((m.wkv_slot.len(), m.wpages.len()), (100, m.pages.len()));
            for (r, &pos) in m.pos.iter().enumerate() {
                assert_eq!(m.wkv_slot[r] as usize, slot(&m.wpages, pos as usize));
                written.insert(pos as usize, m.wkv_slot[r]);
            }
            // What the pass's first row may read (its reach) is still where it was written.
            let first = m.pos[0] as usize;
            for pos in first.saturating_sub(2 * PAGE)..first {
                assert_eq!(slot(&m.wpages, pos) as u32, written[&pos], "position {pos} at step {step}");
            }
            // The window arena never holds more than the reach and the pass: 4 pages here.
            let (free, total) = kv.window_pages().unwrap();
            assert!(total - free <= 4, "{} window pages at step {step}", total - free);
        }
        assert_eq!(kv.free_pages(), 64 - 32);
        kv.free_seq(a);
        assert_eq!((kv.free_pages(), kv.window_pages()), (64, Some((6, 6))));
    }

    #[test]
    fn a_fork_shares_the_window_pages_it_can_read() {
        let mut kv = windowed(12);
        let a = kv.new_seq();
        run(&mut kv, a, &vec![1; 5 * PAGE + 10]);
        let mut copies = Vec::new();
        let b = kv.fork(a, 5 * PAGE + 10, &mut copies).unwrap();
        // The partly used last page is copied in both arenas.
        assert_eq!(copies.iter().map(|c| c.window).collect::<Vec<_>>(), [false, true]);
        let ((wa, _), (wb, first)) = (kv.seq_window_pages(a), kv.seq_window_pages(b));
        assert_eq!((first, &wa[3..5], wa[5] != wb[5]), (3, &wb[3..5], true));
        // `a` goes on alone: the pages `b` reads stay, and `a` writes to its own.
        let wb = wb.to_vec();
        let copies = run(&mut kv, a, &vec![2; 3 * PAGE]);
        assert!(copies.is_empty());
        kv.free_seq(a);
        assert_eq!(kv.seq_window_pages(b).0, &wb[..]);
        // (`b` holds the two pages of its reach and its copy of the last one)
        assert_eq!(kv.window_pages().unwrap().0, 12 - 3);
        // Writing into the shared pages' successor copies nothing; a fork from before what
        // `b` still has is refused (and is not a full arena).
        let c = kv.fork(b, 5 * PAGE + 10, &mut Vec::new()).unwrap();
        run(&mut kv, c, &vec![3; 4 * PAGE]);
        let c2 = kv.fork(c, 9 * PAGE + 10, &mut Vec::new()).unwrap();
        kv.truncate(c2, 9 * PAGE + 5);
        let gone = kv.fork(c, 2 * PAGE, &mut Vec::new()).expect_err("the window's pages are gone");
        assert!(!gone.is::<KvFull>());
    }

    #[test]
    fn a_full_window_arena_is_a_full_cache() {
        let mut kv = windowed(3);
        let (a, b) = (kv.new_seq(), kv.new_seq());
        run(&mut kv, a, &vec![1; 2 * PAGE]);
        let full = kv.append(&[(b, &vec![2; 2 * PAGE][..])], &mut Vec::new()).err().expect("no window page");
        assert!(full.is::<KvFull>());
        // (what `b` got before the arena ran out is its own, and returns with it)
        kv.free_seq(b);
        assert_eq!((kv.free_pages(), kv.window_pages().unwrap().0), (62, 1));
        // A sequence cut back within its last pass keeps what it can read.
        run(&mut kv, a, &[1; 40]);
        kv.truncate(a, 2 * PAGE + 3);
        run(&mut kv, a, &[1; 100]);
        assert_eq!((kv.seq_len(a), kv.window_pages().unwrap().0), (2 * PAGE + 103, 0));
    }
}
