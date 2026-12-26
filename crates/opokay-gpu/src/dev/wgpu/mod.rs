//! The device through wgpu: Vulkan, or Metal on macOS.

#[cfg(not(target_arch = "wasm32"))]
use anyhow::{Context, Result, bail};
use wgpu::util::DeviceExt;

use super::{Buf, BufImpl};
#[cfg(not(target_arch = "wasm32"))]
use crate::device::Environment;
use crate::device::{Api, CompileSettings, DeviceCaps, DeviceKind, Vendor};

mod bind_groups;
#[cfg(not(target_arch = "wasm32"))]
mod native;
mod timestamps;
#[cfg(target_arch = "wasm32")]
mod web;

use bind_groups::BindGroups;
#[cfg(not(target_arch = "wasm32"))]
use native::Scalars;
use timestamps::Timestamps;
#[cfg(target_arch = "wasm32")]
pub(crate) use web::AsyncErrorScope;
#[cfg(target_arch = "wasm32")]
use web::Scalars;

/// Weight bytes uploaded between flushes of the staging memory. Smaller in the browser,
/// where a flush does not wait for the queue and the GPU process holds the copies.
#[cfg(not(target_arch = "wasm32"))]
const UPLOAD_FLUSH_BYTES: usize = 512 << 20;
#[cfg(target_arch = "wasm32")]
const UPLOAD_FLUSH_BYTES: usize = 64 << 20;

/// On wasm, per-dispatch scalars go through a uniform buffer at this binding (WebGPU has
/// no push constants). It is above every storage binding the kernels use.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) const PARAM_BINDING: u32 = 15;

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

/// Allocation and validation errors captured around a closure (see `Gpu::checked`).
pub(crate) struct ErrorScope {
    #[cfg(not(target_arch = "wasm32"))]
    oom: wgpu::ErrorScopeGuard,
    #[cfg(not(target_arch = "wasm32"))]
    invalid: wgpu::ErrorScopeGuard,
}

impl ErrorScope {
    fn finish(self) -> Option<String> {
        // Popping an error scope is async in WebGPU, and `Gpu::checked` runs while the
        // model loads, synchronously. The errors go to `Fault` instead, which
        // `WgpuDev::finish_errors` and every read-back report.
        #[cfg(not(target_arch = "wasm32"))]
        {
            let invalid = pollster::block_on(self.invalid.pop());
            let oom = pollster::block_on(self.oom.pop());
            oom.or(invalid).map(|e| e.to_string())
        }
        #[cfg(target_arch = "wasm32")]
        {
            None
        }
    }
}

/// The encoder in `slot`, begun if there is none.
fn open_encoder<'a>(slot: &'a mut Option<wgpu::CommandEncoder>, device: &wgpu::Device) -> &'a mut wgpu::CommandEncoder {
    slot.get_or_insert_with(|| device.create_command_encoder(&Default::default()))
}

impl WgpuDev {
    /// Opens the first GPU of the platform's API (Vulkan; Metal on macOS).
    /// `OPOKAY_SOFTWARE_GPU=1` accepts a software adapter too (lavapipe), so the kernel tests
    /// can run on machines without a GPU (CI).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn open(env: &Environment) -> Result<(WgpuDev, DeviceCaps)> {
        let backends = platform_backends();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters = pollster::block_on(instance.enumerate_adapters(backends));
        let adapter = adapters
            .into_iter()
            .find(|a| env.software || a.get_info().device_type != wgpu::DeviceType::Cpu)
            .with_context(|| {
                let hint = if cfg!(target_os = "linux") {
                    ". Check that the user is in the `render` group and that the session has it \
                     (re-login, or run under `sg render`)"
                } else {
                    ""
                };
                format!("no {backends:?} GPU found (only a software renderer, if any){hint}")
            })?;
        let alimits = adapter.limits();
        let caps = detect(&adapter);
        if !adapter.features().contains(wgpu::Features::IMMEDIATES) {
            bail!("{} does not support push constants (wgpu IMMEDIATES)", caps.name);
        }
        let timed = env.profile == Some(2) && caps.timestamps;
        let (f16, coop, subgroups) = (caps.f16, caps.coop, caps.subgroups);
        let limits = wgpu::Limits {
            max_buffer_size: alimits.max_buffer_size,
            max_storage_buffer_binding_size: alimits.max_storage_buffer_binding_size,
            max_storage_buffers_per_shader_stage: 10,
            max_compute_workgroup_storage_size: caps.max_workgroup_storage,
            max_immediate_size: Scalars::IMMEDIATE_BYTES,
            ..wgpu::Limits::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("opokay"),
            required_features: {
                let mut f = wgpu::Features::IMMEDIATES;
                if caps.msl {
                    f |= wgpu::Features::PASSTHROUGH_SHADERS;
                }
                if f16 {
                    f |= wgpu::Features::SHADER_F16;
                }
                if coop {
                    f |= wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
                }
                if subgroups {
                    f |= wgpu::Features::SUBGROUP;
                }
                if timed {
                    f |= wgpu::Features::TIMESTAMP_QUERY;
                }
                f
            },
            required_limits: limits,
            // SAFETY: only the cooperative-matrix feature is experimental here; its kernel is
            // checked against the f32 GEMM and the CPU reference by the test suite.
            experimental_features: if coop {
                unsafe { wgpu::ExperimentalFeatures::enabled() }
            } else {
                wgpu::ExperimentalFeatures::disabled()
            },
            ..Default::default()
        }))
        .context("creating the wgpu device")?;
        Ok((Self::from_device(device, queue, timed), caps))
    }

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
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if bytes.len() as u64 == size {
            self.queue.write_buffer(&buf, 0, bytes);
        } else {
            let mut padded = bytes.to_vec();
            padded.resize(size as usize, 0);
            self.queue.write_buffer(&buf, 0, &padded);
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
        Buf(BufImpl::Wgpu(buf), None)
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

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn read(&mut self, src: &Buf, offset: u64, size: u64) -> Vec<u8> {
        let src = wb(src).clone();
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
        self.encoder().copy_buffer_to_buffer(&src, offset, &staging, 0, size);
        if let Some(t) = self.timestamps.take() {
            t.resolve(self.encoder());
            self.timestamps = Some(t);
        }
        self.submit();
        staging.map_async(wgpu::MapMode::Read, ..size, |r| r.expect("map failed"));
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("device lost");
        let out = staging.get_mapped_range(..size).expect("mapped").to_vec();
        staging.unmap();
        if let Some(t) = &mut self.timestamps {
            t.collect(&self.device);
        }
        out
    }

    pub(crate) fn error_scope(&self) -> ErrorScope {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let invalid = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            ErrorScope { oom, invalid }
        }
        #[cfg(target_arch = "wasm32")]
        {
            ErrorScope {}
        }
    }

    /// The first error of `scope`, or on wasm the browser's fault recorded meanwhile.
    pub(crate) fn finish_errors(&self, scope: ErrorScope) -> Option<String> {
        let e = scope.finish();
        #[cfg(target_arch = "wasm32")]
        let e = e.or_else(|| self.fault.get());
        e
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
    let has_params = src.contains("var<immediate> p: P;");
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

#[cfg(target_arch = "wasm32")]
use web::compile_module;

#[cfg(not(target_arch = "wasm32"))]
fn compile_module(
    device: &wgpu::Device,
    settings: CompileSettings,
    name: &str,
    src: &str,
) -> (wgpu::ShaderModule, &'static str) {
    if let Some(size) = crate::msl::workgroup_size(src) {
        // SAFETY: the source is ours (`msl`), its loops end (`every_kernel_loop_ends`) and
        // its bindings are those of `read_only` at the buffer indices wgpu gives them.
        let module = unsafe {
            device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: Some(name),
                entry_points: std::borrow::Cow::Owned(vec![wgpu::PassthroughShaderEntryPoint {
                    name: "k0".into(),
                    workgroup_size: (size, 1, 1),
                }]),
                msl: Some(src.into()),
                ..Default::default()
            })
        };
        (module, "k0")
    } else {
        let desc = wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Wgsl(src.into()) };
        let checks = wgpu::ShaderRuntimeChecks {
            force_loop_bounding: settings.loop_bounding,
            ..wgpu::ShaderRuntimeChecks::checked()
        };
        // SAFETY: without loop counters wgpu requires that no loop runs forever. The
        // kernels' loops count to shapes or halve to zero, which `every_kernel_loop_ends`
        // checks for every source; bounds checks stay on.
        (unsafe { device.create_shader_module_trusted(desc, checks) }, "main")
    }
}

/// The WGSL a WebGPU kernel gets: push constants become a uniform binding. Shared with
/// the test that parses every kernel with naga.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn webgpu_source(src: &str) -> String {
    src.replace("var<immediate> p: P;", &format!("@group(0) @binding({PARAM_BINDING}) var<uniform> p: P;"))
}

/// The wgpu backends of the platform: Metal on macOS, Vulkan elsewhere.
#[cfg(not(target_arch = "wasm32"))]
fn platform_backends() -> wgpu::Backends {
    if cfg!(target_os = "macos") { wgpu::Backends::METAL } else { wgpu::Backends::VULKAN }
}

/// The vendor of `info`'s adapter (PCI vendor ids; Apple's on Metal).
fn vendor_of(info: &wgpu::AdapterInfo) -> Vendor {
    match info.vendor {
        0x1002 => Vendor::Amd,
        0x106b => Vendor::Apple,
        0x8086 => Vendor::Intel,
        0x10de => Vendor::Nvidia,
        _ if info.backend == wgpu::Backend::Metal => Vendor::Apple,
        _ => Vendor::Other,
    }
}

/// What the adapter can do.
pub(crate) fn detect(adapter: &wgpu::Adapter) -> DeviceCaps {
    let info = adapter.get_info();
    let features = adapter.features();
    let vendor = vendor_of(&info);
    let f16 = features.contains(wgpu::Features::SHADER_F16);
    // Metal reports subgroup sizes of 4..=64 whatever the GPU, but Apple GPUs run
    // SIMD-groups of 32 threads, as the kernels need.
    let lanes32 = info.subgroup_min_size >= 32 || (info.backend == wgpu::Backend::Metal && vendor == Vendor::Apple);
    let subgroups = features.contains(wgpu::Features::SUBGROUP) && lanes32;
    let props = adapter.cooperative_matrix_properties();
    let has = |size: u32, ab: wgpu::CooperativeScalarType| {
        props.iter().any(|c| {
            (c.m_size, c.n_size, c.k_size) == (size, size, size)
                && c.ab_type == ab
                && c.cr_type == wgpu::CooperativeScalarType::F32
        })
    };
    let matrices = subgroups && features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);
    let coop_size = if matrices && f16 && has(16, wgpu::CooperativeScalarType::F16) {
        16
    } else if matrices && info.backend == wgpu::Backend::Metal && has(8, wgpu::CooperativeScalarType::F32) {
        8
    } else {
        0
    };
    let coop = coop_size != 0;
    DeviceCaps {
        name: info.name.clone(),
        api: match info.backend {
            wgpu::Backend::Vulkan => Api::Vulkan,
            wgpu::Backend::Metal => Api::Metal,
            wgpu::Backend::BrowserWebGpu => Api::WebGpu,
            _ => Api::Other,
        },
        vendor,
        kind: match info.device_type {
            wgpu::DeviceType::IntegratedGpu => DeviceKind::Integrated,
            wgpu::DeviceType::DiscreteGpu => DeviceKind::Discrete,
            wgpu::DeviceType::Cpu => DeviceKind::Software,
            _ => DeviceKind::Other,
        },
        f16,
        subgroups,
        coop,
        fast_math: info.backend == wgpu::Backend::Metal,
        msl: info.backend == wgpu::Backend::Metal && features.contains(wgpu::Features::PASSTHROUGH_SHADERS),
        coop_size,
        timestamps: features.contains(wgpu::Features::TIMESTAMP_QUERY),
        max_workgroup_storage: adapter.limits().max_compute_workgroup_storage_size.min(65536),
    }
}
