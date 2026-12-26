//! The device through wgpu: Vulkan, Metal on macOS, or WebGPU in the browser. What the last does
//! differently from the others is in `web`, and theirs in `native`, under the same names.

use wgpu::util::DeviceExt;

use super::{Buf, BufImpl};
use crate::device::CompileSettings;

mod adapter;
mod bind_groups;
#[cfg(not(target_arch = "wasm32"))]
mod native;
mod timestamps;
#[cfg(target_arch = "wasm32")]
mod web;

use bind_groups::BindGroups;
#[cfg(not(target_arch = "wasm32"))]
use native as platform;
pub(crate) use platform::ErrorScope;
use platform::{Scalars, UPLOAD_FLUSH_BYTES, compile_module};
use timestamps::Timestamps;
#[cfg(target_arch = "wasm32")]
use web as platform;
#[cfg(target_arch = "wasm32")]
pub(crate) use web::AsyncErrorScope;

/// On wasm, per-dispatch scalars go through a uniform buffer at this binding (WebGPU has
/// no push constants). It is above every storage binding the kernels use.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) const PARAM_BINDING: u32 = 15;

/// How a kernel's WGSL declares the per-dispatch scalars.
const SCALARS_DECL: &str = "var<immediate> p: P;";

/// Whether the kernel `src` takes the per-dispatch scalars.
fn takes_scalars(src: &str) -> bool {
    let takes = src.contains(SCALARS_DECL);
    // (in other words it would work on native and not in the browser, where they are replaced)
    assert!(takes || !src.contains("var<immediate>"), "a kernel's scalars are declared `{SCALARS_DECL}`");
    takes
}

pub(crate) struct WgpuKernel {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) layout: wgpu::BindGroupLayout,
    /// Whether the source takes the per-dispatch struct.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))] // (push constants are set for all)
    pub(crate) has_params: bool,
}

pub(crate) struct WgpuDev {
    pub(crate) device: wgpu::Device,
    queue: wgpu::Queue,
    encoder: Option<wgpu::CommandEncoder>,
    /// The compute pass being recorded into `encoder`, if any.
    pass: Option<wgpu::ComputePass<'static>>,
    bind_groups: BindGroups,
    /// The per-dispatch scalars.
    scalars: Scalars,
    readback: wgpu::Buffer,
    /// Bytes uploaded since the staging memory was last released.
    unflushed_upload: usize,
    /// The first error WebGPU reported, or the device's loss.
    #[cfg(target_arch = "wasm32")]
    fault: web::Fault,
    /// `OPOKAY_PROFILE=2`.
    timestamps: Option<Timestamps>,
}

impl Drop for WgpuDev {
    fn drop(&mut self) {
        // End the open pass before the encoder it was recorded into goes away.
        self.pass = None;
        if let Some(t) = &self.timestamps {
            t.report();
        }
    }
}

fn wb(b: &Buf) -> &wgpu::Buffer {
    match &b.0 {
        BufImpl::Wgpu(b) => b,
        #[allow(unreachable_patterns)]
        _ => panic!("a buffer of another device"),
    }
}

/// The encoder in `slot`, begun if there is none.
fn open_encoder<'a>(slot: &'a mut Option<wgpu::CommandEncoder>, device: &wgpu::Device) -> &'a mut wgpu::CommandEncoder {
    slot.get_or_insert_with(|| device.create_command_encoder(&Default::default()))
}

impl WgpuDev {
    fn from_device(device: wgpu::Device, queue: wgpu::Queue, timed: bool) -> WgpuDev {
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let timestamps = timed.then(|| Timestamps::new(&device, &queue));
        WgpuDev {
            bind_groups: BindGroups::default(),
            scalars: Scalars::new(&device),
            #[cfg(target_arch = "wasm32")]
            fault: web::Fault::of(&device),
            device,
            queue,
            encoder: None,
            pass: None,
            readback,
            unflushed_upload: 0,
            timestamps,
        }
    }

    /// Whether dispatches are timed.
    pub(crate) fn timing(&self) -> bool {
        self.timestamps.is_some()
    }

    /// The encoder for non-dispatch commands; ends the open compute pass first.
    fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        self.pass = None;
        open_encoder(&mut self.encoder, &self.device)
    }

    pub(crate) fn storage(&self, label: &str, size: u64) -> Buf {
        Buf(
            BufImpl::Wgpu(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })),
            None,
        )
    }

    pub(crate) fn upload(&mut self, label: &str, bytes: &[u8]) -> Buf {
        // Not create_buffer_init: when the allocation fails (out of memory, above
        // max_buffer_size) it panics mapping the invalid buffer, before an error scope
        // can report it. A plain buffer and a queued write report the error instead.
        let size = (bytes.len().max(4) as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        let buf = self.storage(label, size);
        if bytes.len() as u64 == size {
            self.queue.write_buffer(wb(&buf), 0, bytes);
        } else {
            let mut padded = bytes.to_vec();
            padded.resize(size as usize, 0);
            self.queue.write_buffer(wb(&buf), 0, &padded);
        }
        // Initial contents go through staging memory that is only released after the
        // next submission; flush regularly so loading does not hold a second copy of
        // the weights (an 8B model in bf16 would exceed the GTT limit).
        self.unflushed_upload += bytes.len();
        if self.unflushed_upload >= UPLOAD_FLUSH_BYTES {
            self.unflushed_upload = 0;
            self.queue.submit([]);
            self.device.poll(wgpu::PollType::wait_indefinitely()).expect("device lost");
        }
        buf
    }

    pub(crate) fn write(&mut self, dst: &Buf, offset: u64, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let staging = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("write-staging"),
            contents: bytes,
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let dst = wb(dst).clone();
        self.encoder().copy_buffer_to_buffer(&staging, 0, &dst, offset, bytes.len() as u64);
    }

    /// The pass metadata: one buffer per slot, grown when too small, written through the
    /// command stream (so after the previous pass's commands that read it).
    pub(crate) fn upload_meta(&mut self, slot: &mut Option<Buf>, data: &[u8]) {
        let len = (data.len() as u64).max(4).next_multiple_of(4);
        if slot.as_ref().is_none_or(|b| b.size() < len) {
            let size = len.next_power_of_two().max(4096);
            *slot = Some(self.storage("pass-meta", size));
        }
        let dst = slot.clone().unwrap();
        self.write(&dst, 0, data);
    }

    pub(crate) fn copy(&mut self, src: &Buf, src_off: u64, dst: &Buf, dst_off: u64, size: u64) {
        let (src, dst) = (wb(src).clone(), wb(dst).clone());
        self.encoder().copy_buffer_to_buffer(&src, src_off, &dst, dst_off, size);
    }

    pub(crate) fn dispatch(
        &mut self,
        id: usize,
        k: &WgpuKernel,
        bufs: &[&Buf],
        imm: &[u32; 8],
        groups: (u32, u32),
        label: Option<String>,
    ) {
        // (before the pass is opened: a submission ends it)
        if self.scalars.is_full() {
            self.submit();
        }
        let pushed = self.scalars.push(&self.queue, k, imm);
        let group = self.bind_groups.get(&self.device, id, k, bufs, self.scalars.bind_entry(k));
        let pass = self.compute_pass(label);
        pass.set_pipeline(&k.pipeline);
        pushed.bind(pass, &group);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
    }

    /// The compute pass of the next dispatch, `label`: consecutive dispatches share one (wgpu
    /// still inserts the barriers between dependent dispatches), but timed ones have one each.
    fn compute_pass(&mut self, label: Option<String>) -> &mut wgpu::ComputePass<'static> {
        let times = self.timestamps.as_mut().and_then(|t| t.next_pass(label.unwrap_or_default()));
        if self.timestamps.is_some() {
            self.pass = None;
        }
        self.pass.get_or_insert_with(|| {
            let desc =
                wgpu::ComputePassDescriptor { label: None, timestamp_writes: times.as_ref().map(|t| t.writes()) };
            open_encoder(&mut self.encoder, &self.device).begin_compute_pass(&desc).forget_lifetime()
        })
    }

    pub(crate) fn submit(&mut self) {
        self.pass = None;
        if let Some(enc) = self.encoder.take() {
            self.queue.submit([enc.finish()]);
        }
        self.scalars.reset();
    }

    /// Records the copy of `size` bytes of `src` at `offset` to a buffer to map once it is submitted.
    fn stage_read(&mut self, src: &Buf, offset: u64, size: u64) -> wgpu::Buffer {
        let staging = if size <= self.readback.size() {
            self.readback.clone()
        } else {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback-large"),
                size: size.next_multiple_of(4),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        self.encoder().copy_buffer_to_buffer(wb(src), offset, &staging, 0, size);
        staging
    }

    pub(crate) fn error_scope(&self) -> ErrorScope {
        ErrorScope::begin(&self.device)
    }

    pub(crate) fn finish_errors(&self, scope: ErrorScope) -> Option<String> {
        scope.finish(self)
    }
}

pub(crate) fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn compile(
    device: &wgpu::Device,
    settings: CompileSettings,
    name: &str,
    src: &str,
    read_only: &[bool],
) -> WgpuKernel {
    let has_params = takes_scalars(src);
    let (module, entry) = compile_module(device, settings, name, src);
    let storage = read_only.iter().enumerate().map(|(i, &r)| storage_entry(i as u32, r));
    let entries: Vec<_> = storage.chain(has_params.then(Scalars::layout_entry).flatten()).collect();
    let layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(name), entries: &entries });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(name),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: Scalars::IMMEDIATE_BYTES,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: Some(&pl),
        module: &module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: settings.zero_workgroup_memory,
            ..Default::default()
        },
        cache: None,
    });
    WgpuKernel { pipeline, layout, has_params }
}

/// The WGSL a WebGPU kernel gets: push constants become a uniform binding. Shared with
/// the test that parses every kernel with naga.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn webgpu_source(src: &str) -> String {
    src.replace(SCALARS_DECL, &format!("@group(0) @binding({PARAM_BINDING}) var<uniform> p: P;"))
}
