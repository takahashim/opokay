//! What wgpu on native does its own way (`web` has the browser's of the same names).

use anyhow::{Context, Result, bail};

use super::{Buf, WgpuDev, WgpuKernel, adapter::detect};
use crate::device::{CompileSettings, DeviceCaps, Environment};

/// Weight bytes uploaded between flushes of the staging memory.
pub(super) const UPLOAD_FLUSH_BYTES: usize = 512 << 20;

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

pub(super) fn compile_module(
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

/// The wgpu backends of the platform: Metal on macOS, Vulkan elsewhere.
fn platform_backends() -> wgpu::Backends {
    if cfg!(target_os = "macos") { wgpu::Backends::METAL } else { wgpu::Backends::VULKAN }
}

impl WgpuDev {
    /// Opens the first GPU of the platform's API (Vulkan; Metal on macOS).
    /// `OPOKAY_SOFTWARE_GPU=1` accepts a software adapter too (lavapipe), so the kernel tests
    /// can run on machines without a GPU (CI).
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

    /// Submits, waits, and returns `size` bytes of `src` from `offset`.
    pub(crate) fn read(&mut self, src: &Buf, offset: u64, size: u64) -> Vec<u8> {
        let staging = self.stage_read(src, offset, size);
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
}
