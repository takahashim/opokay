//! [`QwenStore`]: what the sequences carry between passes on the GPU, and the RoPE tables of their
//! positions.

use opokay_model::{Config, LayerKind, MAX_CHECKPOINTS, StoreSpec};

use super::qwen4::Q4Store;
use crate::dev::Dev;
use crate::{Buf, Kv};

/// A model's sequence state on the GPU.
pub struct QwenStore {
    pub(super) cfg: Config,
    pub(super) kv: Kv,
    /// Per DeltaNet layer: `[slot][conv_dim][kernel - 1]` and `[slot][v_heads][k_dim][v_dim]`.
    pub(super) conv: Vec<Buf>,
    pub(super) rec: Vec<Buf>,
    /// The layers' RoPE table, and those of the layers with their own: Gemma 4's global ones, and
    /// an EAGLE-3 draft head's ([`QwenStore::rope_for`]).
    rope: RopeTable,
    rope_global: Option<RopeTable>,
    /// A draft head's, and its KV layer.
    rope_draft: Option<(usize, RopeTable)>,
    pub(super) scratch: SlotScratch,
    /// Per DeltaNet layer: the states after the first `MAX_CHECKPOINTS` rows of the last
    /// pass with `Pass::ckpt`, `[row][conv_dim][kernel - 1]` and `[row][v_heads][k][v]`.
    pub(super) ck_conv: Vec<Buf>,
    pub(super) ck_rec: Vec<Buf>,
    /// The runs a pass with checkpoints may have (`MAX_CHECKPOINTS` rows each).
    pub(super) ck_runs: usize,
    pub(super) max_pos: usize,
    /// Qwen4's state beyond the DeltaNet's and the KV's.
    pub(super) q4: Option<Q4Store>,
}

/// The buffer the store's slots and pages are copied through (wgpu rejects a copy within one
/// buffer), as large as the largest of them.
pub(super) struct SlotScratch {
    buf: Buf,
    bytes: u64,
}

impl SlotScratch {
    fn new(dev: &mut Dev, bytes: u64) -> Self {
        // (a buffer of a few bytes where nothing is copied)
        let bytes = bytes.max(16);
        SlotScratch { buf: dev.storage("slot-scratch", bytes), bytes }
    }

    /// Copies slot `src` of `b`, whose slots are `n` bytes each, to slot `dst`.
    pub(super) fn copy_within(&self, dev: &mut Dev, b: &Buf, src: u32, dst: u32, n: u64) {
        assert!(n <= self.bytes, "a slot of {n} bytes through a scratch of {}", self.bytes);
        dev.copy(b, src as u64 * n, &self.buf, 0, n);
        dev.copy(&self.buf, 0, b, dst as u64 * n, n);
    }
}

/// Cosines and sines by position, `[cos | sin][max_pos][half]`.
pub(super) struct RopeTable {
    pub buf: Buf,
    /// The rotated dimension pairs.
    pub half: usize,
}

impl RopeTable {
    /// For positions `< max_pos`, computed as the CPU reference does.
    fn new(dev: &mut Dev, label: &str, inv_freq: &[f32], max_pos: usize) -> Self {
        let half = inv_freq.len();
        let mut tab = vec![0f32; 2 * max_pos * half];
        let (cos, sin) = tab.split_at_mut(max_pos * half);
        for pos in 0..max_pos {
            for (i, &f) in inv_freq.iter().enumerate() {
                let ang = pos as f32 * f;
                cos[pos * half + i] = (ang as f64).cos() as f32;
                sin[pos * half + i] = (ang as f64).sin() as f32;
            }
        }
        RopeTable { buf: dev.upload(label, bytemuck::cast_slice(&tab)), half }
    }
}

impl QwenStore {
    /// For the arenas `kv` of `max_pos` positions.
    pub(super) fn new(dev: &mut Dev, spec: &StoreSpec, kv: Kv, max_pos: usize) -> Self {
        let &StoreSpec { ref cfg, slots, ck_runs, .. } = spec;
        let full = cfg.layers.iter().filter(|k| **k == LayerKind::Full).count();
        let lin = cfg.num_layers() - full;
        let (conv, rec) = cfg.state_sizes();
        let (conv_bytes, rec_bytes) = ((slots * conv * 4) as u64, (slots * rec * 4) as u64);
        let global_inv_freq = cfg.gemma().map(|gm| {
            let d = gm.global_head_dim as f32;
            (0..gm.global_head_dim / 2)
                .map(|i| 1.0 / ((gm.global_rope_theta as f32).powf(2.0 * i as f32 / d) * gm.rope_factors[i]))
                .collect::<Vec<f32>>()
        });
        let conv_st = (0..lin).map(|_| dev.storage("conv-state", conv_bytes)).collect();
        let rec_st = (0..lin).map(|_| dev.storage("deltanet-state", rec_bytes)).collect();
        let mut table = |label: &str, inv_freq: &[f32]| RopeTable::new(dev, label, inv_freq, max_pos);
        let rope = table("rope", &cfg.inv_freq());
        let rope_global = global_inv_freq.map(|f| table("rope-global", &f));
        let rope_draft = spec.draft_rope.as_ref().map(|r| (r.layer, table("rope-draft", &r.inv_freq)));
        let n = (MAX_CHECKPOINTS * ck_runs.max(1)) as u64;
        let ck_conv = (0..lin).map(|_| dev.storage("conv-checkpoints", conv_bytes / slots as u64 * n)).collect();
        let ck_rec = (0..lin).map(|_| dev.storage("deltanet-checkpoints", rec_bytes / slots as u64 * n)).collect();
        let ck_runs = ck_runs.max(1);
        let q4 = cfg.qwen4().map(|q| Q4Store::new(dev, cfg, q, max_pos, slots, n as usize));
        let q4_bytes = q4.as_ref().map_or(0, Q4Store::copied_bytes);
        let scratch = SlotScratch::new(dev, q4_bytes.max((conv.max(rec) * 4) as u64));
        QwenStore {
            cfg: cfg.clone(),
            kv,
            conv: conv_st,
            rec: rec_st,
            rope,
            rope_global,
            rope_draft,
            scratch,
            ck_conv,
            ck_rec,
            ck_runs,
            max_pos,
            q4,
        }
    }

    pub(super) fn clear_slot(&mut self, dev: &mut Dev, slot: u32) {
        let (conv, rec) = self.cfg.state_sizes();
        let (conv, rec) = (conv * 4, rec * 4);
        for (bufs, n) in [(&self.conv, conv), (&self.rec, rec)] {
            let zeros = vec![0u8; n];
            for b in bufs {
                dev.write(b, slot as u64 * n as u64, &zeros);
            }
        }
        if let Some(q4) = &mut self.q4 {
            q4.clear_slot(dev, slot);
        }
    }

    pub(super) fn copy_slot(&mut self, dev: &mut Dev, src: u32, dst: u32) {
        let (conv, rec) = self.cfg.state_sizes();
        let (conv, rec) = ((conv * 4) as u64, (rec * 4) as u64);
        for (bufs, n) in [(&self.conv, conv), (&self.rec, rec)] {
            for b in bufs {
                self.scratch.copy_within(dev, b, src, dst, n);
            }
        }
        if let Some(q4) = &mut self.q4 {
            q4.copy_slot(dev, &self.scratch, src, dst);
        }
    }

    /// Slot `slot` as it was after row `row` of run `run` of the last pass with checkpoints.
    pub(super) fn restore_checkpoint(&mut self, dev: &mut Dev, slot: u32, run: usize, row: usize) {
        assert!(run < self.ck_runs && row < MAX_CHECKPOINTS, "a checkpoint the store keeps");
        let row = run * MAX_CHECKPOINTS + row;
        let (conv, rec) = self.cfg.state_sizes();
        let (conv, rec) = ((conv * 4) as u64, (rec * 4) as u64);
        for (cks, bufs, n) in [(&self.ck_conv, &self.conv, conv), (&self.ck_rec, &self.rec, rec)] {
            for (ck, b) in cks.iter().zip(bufs) {
                dev.copy(ck, row as u64 * n, b, slot as u64 * n, n);
            }
        }
        if let Some(q4) = &mut self.q4 {
            q4.restore_checkpoint(dev, slot, row);
        }
    }

    /// The RoPE table of KV layer `layer` (`global`: its `AttnSpec::global_rope`).
    pub(super) fn rope_for(&self, layer: usize, global: bool) -> &RopeTable {
        let own = match global {
            true => self.rope_global.as_ref(),
            false => self.rope_draft.as_ref().filter(|(l, _)| *l == layer).map(|(_, t)| t),
        };
        own.unwrap_or(&self.rope)
    }
}
