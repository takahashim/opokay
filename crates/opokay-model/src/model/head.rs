//! The output head: the logits of final-normed rows, with the output matrix, or in two
//! stages with a coarse copy of it (its top [`CANDIDATES`] per row, then their exact logits),
//! and Gemma 4's soft-capping.

use anyhow::{Result, ensure};
use opokay_core::TensorRef;
use rayon::prelude::*;

use crate::backend::QwenOps;

/// The output matrix and what goes with it.
pub(super) struct OutputHead<W> {
    pub(super) lm_head: W,
    /// The output matrix as in the file (its rows are read on the host for the two-stage head).
    head_t: TensorRef,
    /// A coarse (Q2_K) copy of the output matrix: the MTP head drafts with it, and with
    /// `two_stage` the logits' candidates are picked with it.
    coarse: Option<W>,
    /// Logits in two stages ([`super::Model::enable_two_stage_head`]).
    two_stage: bool,
    /// Gemma 4's final soft-capping `c` (0: none).
    softcap: f32,
}

impl<W> OutputHead<W> {
    pub(super) fn new(lm_head: W, head_t: TensorRef, softcap: f32) -> Self {
        OutputHead { lm_head, head_t, coarse: None, two_stage: false, softcap }
    }

    /// Whether the output matrix can have a coarse (Q2_K) copy: its rows must be whole blocks
    /// of 256.
    pub(super) fn two_stage_fits(&self) -> bool {
        self.head_t.shape[1].is_multiple_of(256)
    }

    /// Makes the coarse copy and computes the logits in two stages.
    pub(super) fn enable_two_stage<B: QwenOps<Weight = W>>(&mut self, b: &mut B) -> Result<()> {
        ensure!(self.two_stage_fits(), "the two-stage head needs a hidden size that is a multiple of 256");
        let t = self.head_t.requantize(opokay_core::ggml::GgmlType::Q2K)?;
        self.coarse = Some(b.load_matrix(&t)?);
        self.two_stage = true;
        Ok(())
    }

    /// Whether the logits are computed in two stages (the coarse copy stays for the drafts).
    pub(super) fn set_two_stage(&mut self, on: bool) {
        self.two_stage = on && self.coarse.is_some();
    }

    /// The matrix drafts take (they need only the most likely token): the coarse copy, if
    /// there is one.
    pub(super) fn for_drafts(&self) -> &W {
        self.coarse.as_ref().unwrap_or(&self.lm_head)
    }

    /// The logits of the rows `x` (final-normed), soft-capped.
    pub(super) fn logits<B: QwenOps<Weight = W>>(&self, b: &mut B, x: &B::Tensor) -> Vec<f32> {
        let coarse = self.coarse.as_ref().filter(|_| self.two_stage);
        let mut logits = head_logits(b, x, &self.lm_head, coarse, &self.head_t);
        softcap(self.softcap, &mut logits);
        logits
    }
}

/// Candidates per row of the two-stage head. With the Q2_K copy, 128 let one of the top 20 slip
/// in 2 of 40 rows of a prompt of random tokens on the 0.8B and the 4B, 256 in 0 and 1, 512 in
/// none (HISTORY 8.24).
pub const CANDIDATES: usize = 512;

/// The logits of the rows `x` (final-normed): all of them with `w`, or with a coarse copy the
/// exact logits of its top [`CANDIDATES`] per row, from the file's rows `t`, and `-inf` elsewhere.
fn head_logits<B: QwenOps>(
    b: &mut B,
    x: &B::Tensor,
    w: &B::Weight,
    coarse: Option<&B::Weight>,
    t: &TensorRef,
) -> Vec<f32> {
    let Some(c) = coarse else {
        let l = b.matmul(x, w);
        return b.to_host(&l);
    };
    let l = b.matmul(x, c);
    let (mut logits, xh) = b.to_host2(&l, x);
    let (vocab, k) = (t.shape[0], t.shape[1]);
    let cands: Vec<Vec<u32>> = logits.chunks(vocab).map(|row| top_ids_fast(row, CANDIDATES)).collect();
    // (the backend's, from the output matrix it holds, or the host's from the file's rows)
    let flat: Vec<u32> = cands.iter().flatten().copied().collect();
    let same = cands.iter().all(|c| c.len() == cands[0].len());
    let on_backend = if same { b.candidate_logits(x, w, &flat) } else { None };
    let mut at = 0;
    for ((row, h), cand) in logits.chunks_mut(vocab).zip(xh.chunks(k)).zip(&cands) {
        let exact: Vec<f32> = match &on_backend {
            Some(v) => v[at..at + cand.len()].to_vec(),
            None => cand.par_iter().map(|&i| crate::ops::dot(&t.row_f32(i as usize), h)).collect(),
        };
        at += cand.len();
        row.fill(f32::NEG_INFINITY);
        for (&i, v) in cand.iter().zip(exact) {
            row[i as usize] = v;
        }
    }
    logits
}

/// [`top_ids`] for long `v`: a threshold from every 32nd value (the `c / 16`-th largest of
/// them: about `2 c` values above it), then the heap over the values above it only; with fewer
/// than `c` above, over all of them (the same ids either way).
fn top_ids_fast(v: &[f32], c: usize) -> Vec<u32> {
    const STRIDE: usize = 32;
    let r = c / 16;
    if r == 0 || v.len() < STRIDE * 4 * c {
        return top_ids(v, c);
    }
    let mut sample: Vec<f32> = v.iter().step_by(STRIDE).copied().collect();
    let (_, &mut t, _) = sample.select_nth_unstable_by(r, |a, b| b.total_cmp(a));
    let ids: Vec<u32> = (0..v.len() as u32).filter(|&i| v[i as usize] >= t).collect();
    if ids.len() < c {
        return top_ids(v, c);
    }
    let vals: Vec<f32> = ids.iter().map(|&i| v[i as usize]).collect();
    top_ids(&vals, c).into_iter().map(|j| ids[j as usize]).collect()
}

/// The ids of the `c` largest values of `v` (in no order).
fn top_ids(v: &[f32], c: usize) -> Vec<u32> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    struct F(f32);
    impl PartialEq for F {
        fn eq(&self, o: &Self) -> bool {
            self.0.total_cmp(&o.0).is_eq()
        }
    }
    impl Eq for F {}
    impl PartialOrd for F {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for F {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            self.0.total_cmp(&o.0)
        }
    }
    let mut heap: BinaryHeap<Reverse<(F, u32)>> = BinaryHeap::with_capacity(c + 1);
    for (i, &x) in v.iter().enumerate() {
        if heap.len() < c {
            heap.push(Reverse((F(x), i as u32)));
        } else if x > heap.peek().unwrap().0.0.0 {
            heap.pop();
            heap.push(Reverse((F(x), i as u32)));
        }
    }
    heap.into_iter().map(|Reverse((_, i))| i).collect()
}

/// Gemma 4's final logit soft-capping, `c * tanh(logits / c)` (none when `c` is 0).
fn softcap(c: f32, logits: &mut [f32]) {
    if c > 0.0 {
        logits.iter_mut().filter(|v| v.is_finite()).for_each(|v| *v = c * (*v / c).tanh());
    }
}

#[cfg(test)]
mod tests {
    use super::{top_ids, top_ids_fast};

    #[test]
    fn top_ids_are_the_largest() {
        let v: Vec<f32> = (0..1000).map(|i| ((i * 7919) % 1000) as f32).collect();
        let mut got = top_ids(&v, 10);
        got.sort_by_key(|&i| std::cmp::Reverse(v[i as usize] as i32));
        let vals: Vec<f32> = got.iter().map(|&i| v[i as usize]).collect();
        assert_eq!(vals, (990..1000).rev().map(|x| x as f32).collect::<Vec<_>>());
        assert_eq!(top_ids(&v[..5], 10).len(), 5);
    }

    #[test]
    fn top_ids_fast_picks_the_same() {
        let v: Vec<f32> = (0..300_000u64).map(|i| ((i * 2654435761) % 1_000_003) as f32).collect();
        let (mut a, mut b) = (top_ids(&v, 512), top_ids_fast(&v, 512));
        a.sort();
        b.sort();
        assert_eq!(a, b);
    }
}
