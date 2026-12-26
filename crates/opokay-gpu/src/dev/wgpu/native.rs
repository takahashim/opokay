//! What wgpu on native does its own way (`web` has the browser's of the same names).

use super::{WgpuDev, WgpuKernel};

/// The per-dispatch scalars: push constants, set in the pass.
pub(super) struct Scalars;

/// A dispatch's scalars, to be set with its bind group.
pub(super) struct Pushed<'a>(&'a [u32; 8]);

impl Scalars {
    /// The bytes of push constants in a pipeline's layout.
    pub(super) const IMMEDIATE_BYTES: u32 = 32;

    pub(super) fn new(_device: &wgpu::Device) -> Self {
        Scalars
    }

    /// (never: they take no room)
    pub(super) fn is_full(&self) -> bool {
        false
    }

    pub(super) fn push<'a>(&mut self, _queue: &wgpu::Queue, _k: &WgpuKernel, imm: &'a [u32; 8]) -> Pushed<'a> {
        Pushed(imm)
    }

    pub(super) fn reset(&mut self) {}

    /// (no binding of theirs, in the layout or in the groups)
    pub(super) fn layout_entry() -> Option<wgpu::BindGroupLayoutEntry> {
        None
    }

    pub(super) fn bind_entry(&self, _k: &WgpuKernel) -> Option<wgpu::BindGroupEntry<'_>> {
        None
    }
}

impl Pushed<'_> {
    pub(super) fn bind(&self, pass: &mut wgpu::ComputePass, group: &wgpu::BindGroup) {
        pass.set_bind_group(0, group, &[]);
        pass.set_immediates(0, bytemuck::cast_slice(self.0));
    }
}

/// Allocation and validation errors captured around a closure (see `Gpu::checked`).
pub(crate) struct ErrorScope {
    oom: wgpu::ErrorScopeGuard,
    invalid: wgpu::ErrorScopeGuard,
}

impl ErrorScope {
    pub(super) fn begin(device: &wgpu::Device) -> Self {
        let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let invalid = device.push_error_scope(wgpu::ErrorFilter::Validation);
        ErrorScope { oom, invalid }
    }

    /// Ends the scope: its first error.
    pub(super) fn finish(self, _dev: &WgpuDev) -> Option<String> {
        let invalid = pollster::block_on(self.invalid.pop());
        let oom = pollster::block_on(self.oom.pop());
        oom.or(invalid).map(|e| e.to_string())
    }
}
