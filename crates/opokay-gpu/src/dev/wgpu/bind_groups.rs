//! The bind groups of the dispatches, kept: pooled buffers recur every token, so most dispatches
//! reuse one instead of creating it.

use std::collections::HashMap;

use super::{WgpuKernel, wb};
use crate::Buf;

/// Entries before the cache starts over.
const MAX_GROUPS: usize = 4096;

/// Bind groups by (kernel, buffers).
#[derive(Default)]
pub(super) struct BindGroups(HashMap<(usize, Vec<wgpu::Buffer>), wgpu::BindGroup>);

impl BindGroups {
    /// The group of kernel `k` (number `id`) with `bufs` at its bindings, and `scalars` after them
    /// where it takes some.
    pub(super) fn get(
        &mut self,
        device: &wgpu::Device,
        id: usize,
        k: &WgpuKernel,
        bufs: &[&Buf],
        scalars: Option<wgpu::BindGroupEntry>,
    ) -> wgpu::BindGroup {
        let key = (id, bufs.iter().map(|b| wb(b).clone()).collect::<Vec<_>>());
        if let Some(bg) = self.0.get(&key) {
            return bg.clone();
        }
        let storage = key.1.iter().enumerate();
        let entries: Vec<_> = storage
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .chain(scalars)
            .collect();
        let bg =
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &k.layout, entries: &entries });
        // Per-request buffers (KV cache, rope tables) make old entries stale, and
        // the keys keep their buffers alive: a dropped buffer's memory is released
        // only here. Clearing everything is simpler than tracking use, and the
        // groups a token needs are recreated in its first pass.
        if self.0.len() >= MAX_GROUPS {
            self.0.clear();
        }
        self.0.insert(key, bg.clone());
        bg
    }
}
