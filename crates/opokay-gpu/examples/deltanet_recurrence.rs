//! Measures the sequential Gated DeltaNet recurrence on the GPU (HISTORY 8.1 item 2): one
//! workgroup per value head walks the tokens of a pass in order, holding the 128x128 state
//! in registers. The inputs are what the kernels before it produce (q and k L2-normalised,
//! q scaled, `exp(g)` and `beta`); the result is checked against the CPU formula of
//! `opokay-model` and then timed for a range of pass lengths.
//!
//! `cargo run --release -p opokay-gpu --example deltanet_recurrence [V_HEADS K_HEADS]`
//! (default 48 16, the 27B's linear-attention layers).

use std::time::Instant;

use wgpu::util::DeviceExt;

const D: usize = 128;

const TEMPLATE: &str = r#"
struct P { t: u32, nv: u32, nk: u32, tiled: u32 }
@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> gb: array<f32>;
@group(0) @binding(4) var<storage, read_write> s: array<f32>;
@group(0) @binding(5) var<storage, read_write> o: array<f32>;
@group(0) @binding(6) var<uniform> p: P;

var<workgroup> sk: array<vec4<f32>, 32>;
var<workgroup> sq: array<vec4<f32>, 32>;
var<workgroup> part: array<f32, 256>;

// One workgroup per value head. Lane `li` holds column j = li % 128 of the state for the
// key rows [half * 64, half * 64 + 64).
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let kh = select(h / (p.nv / p.nk), h % p.nk, p.tiled != 0u);
    let j = li % 128u;
    let r0 = (li / 128u) * 64u;
    let c0 = r0 / 4u;
    let base = h * 16384u;
    var st: array<f32, 64>;
    LOAD
    for (var t = 0u; t < p.t; t++) {
        let kq = (t * p.nk + kh) * 32u;
        if (li < 32u) { sk[li] = k[kq + li]; } else if (li < 64u) { sq[li - 32u] = q[kq + li - 32u]; }
        let hv = t * p.nv + h;
        let decay = gb[hv * 2u];
        let beta = gb[hv * 2u + 1u];
        let vj = v[hv * 128u + j];
        workgroupBarrier();
        var acc = 0.0;
        var kc: vec4<f32>;
        var qc: vec4<f32>;
        DECAY_DOT
        part[li] = acc;
        workgroupBarrier();
        let delta = (vj - (part[j] + part[j + 128u])) * beta;
        var oa = 0.0;
        UPDATE_OUT
        workgroupBarrier();
        part[li] = oa;
        workgroupBarrier();
        if (li < 128u) {
            o[hv * 128u + j] = part[j] + part[j + 128u];
        }
    }
    STORE
}
"#;

/// The kernel with the loops over the 64 state entries of a lane written out: with a
/// loop index, Mesa turns each access to the register array into a chain of 64 selects.
fn source() -> String {
    let lines = |f: &dyn Fn(usize) -> String| (0..64).map(f).collect::<Vec<_>>().join("\n        ");
    TEMPLATE
        .replace("LOAD", &lines(&|i| format!("st[{i}] = s[base + (r0 + {i}u) * 128u + j];")))
        .replace(
            "DECAY_DOT",
            &lines(&|i| {
                let load = if i % 4 == 0 { format!("kc = sk[c0 + {}u]; ", i / 4) } else { String::new() };
                format!("{load}st[{i}] *= decay; acc += st[{i}] * kc[{}];", i % 4)
            }),
        )
        .replace(
            "UPDATE_OUT",
            &lines(&|i| {
                let load =
                    if i % 4 == 0 { format!("kc = sk[c0 + {0}u]; qc = sq[c0 + {0}u]; ", i / 4) } else { String::new() };
                format!("{load}st[{i}] += kc[{0}] * delta; oa += st[{i}] * qc[{0}];", i % 4)
            }),
        )
        .replace("STORE", &lines(&|i| format!("s[base + (r0 + {i}u) * 128u + j] = st[{i}];")))
}

/// A small deterministic generator (the inputs only need to look like the real ones).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

fn normalised(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    let mut x: Vec<f32> = (0..n * D).map(|_| rng.next()).collect();
    for row in x.chunks_mut(D) {
        let r = scale / row.iter().map(|v| v * v).sum::<f32>().sqrt();
        row.iter_mut().for_each(|v| *v *= r);
    }
    x
}

struct Inputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gb: Vec<f32>,
}

fn inputs(t: usize, nv: usize, nk: usize) -> Inputs {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let q = normalised(&mut rng, t * nk, 1.0 / (D as f32).sqrt());
    let k = normalised(&mut rng, t * nk, 1.0);
    let v = (0..t * nv * D).map(|_| rng.next()).collect();
    let gb = (0..t * nv).flat_map(|_| [(-0.1 * (rng.next() + 1.0)).exp(), 0.5 + 0.5 * rng.next()]).collect();
    Inputs { q, k, v, gb }
}

/// The CPU formula of `opokay-model` (`model.rs`, `linear`), with tiled key heads.
fn cpu(x: &Inputs, t: usize, nv: usize, nk: usize, s: &mut [f32]) -> Vec<f32> {
    let mut out = vec![0f32; t * nv * D];
    for h in 0..nv {
        let kh = h % nk;
        let s = &mut s[h * D * D..(h + 1) * D * D];
        for ti in 0..t {
            let (q, k) = (&x.q[(ti * nk + kh) * D..][..D], &x.k[(ti * nk + kh) * D..][..D]);
            let hv = ti * nv + h;
            let v = &x.v[hv * D..][..D];
            let (decay, beta) = (x.gb[hv * 2], x.gb[hv * 2 + 1]);
            s.iter_mut().for_each(|e| *e *= decay);
            let mut kv = [0f32; D];
            for i in 0..D {
                for j in 0..D {
                    kv[j] += s[i * D + j] * k[i];
                }
            }
            let o = &mut out[hv * D..][..D];
            for i in 0..D {
                for j in 0..D {
                    s[i * D + j] += k[i] * (v[j] - kv[j]) * beta;
                    o[j] += s[i * D + j] * q[i];
                }
            }
        }
    }
    out
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
}

impl Gpu {
    fn open() -> Gpu {
        // (Metal on macOS, Vulkan elsewhere, as the backend opens them)
        let backends = if cfg!(target_os = "macos") { wgpu::Backends::METAL } else { wgpu::Backends::VULKAN };
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.enumerate_adapters(backends))
            .into_iter()
            .find(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)
            .expect("no GPU");
        eprintln!("{}", adapter.get_info().name);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits {
                max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
                max_buffer_size: adapter.limits().max_buffer_size,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        }))
        .expect("device");
        let desc = wgpu::ShaderModuleDescriptor {
            label: Some("recurrence"),
            source: wgpu::ShaderSource::Wgsl(source().into()),
        };
        // As `dev::wgpu::compile_module`: no loop counters (they keep the compiler from
        // unrolling the loops over the state, which then leaves registers). `OPOKAY_CHECKED=1`
        // compiles with wgpu's default checks instead, for comparison.
        let module = if std::env::var("OPOKAY_CHECKED").is_ok_and(|v| v == "1") {
            device.create_shader_module(desc)
        } else {
            let checks =
                wgpu::ShaderRuntimeChecks { force_loop_bounding: false, ..wgpu::ShaderRuntimeChecks::checked() };
            // SAFETY: every loop counts to a bound given by the shape.
            unsafe { device.create_shader_module_trusted(desc, checks) }
        };
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("recurrence"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Gpu { device, queue, pipeline }
    }

    fn storage(&self, data: &[f32]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        })
    }

    fn read(&self, b: &wgpu::Buffer) -> Vec<f32> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: b.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(b, 0, &staging, 0, b.size());
        self.queue.submit([enc.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let out = bytemuck::cast_slice(&staging.get_mapped_range(..).expect("mapped")).to_vec();
        staging.unmap();
        out
    }

    /// Runs `reps` passes of `t` tokens back to back (each continues the state of the one
    /// before) in one submission, and returns the seconds per pass.
    fn run(
        &self,
        x: &Inputs,
        (t, nv, nk): (usize, usize, usize),
        s: &wgpu::Buffer,
        o: &wgpu::Buffer,
        reps: usize,
    ) -> f64 {
        let bufs = [self.storage(&x.q), self.storage(&x.k), self.storage(&x.v), self.storage(&x.gb)];
        let params = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[t as u32, nv as u32, nk as u32, 1u32]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let layout = self.pipeline.get_bind_group_layout(0);
        let all = [&bufs[0], &bufs[1], &bufs[2], &bufs[3], s, o, &params];
        let entries: Vec<_> = all
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &entries,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            for _ in 0..reps {
                pass.dispatch_workgroups(nv as u32, 1, 1);
            }
        }
        let start = Instant::now();
        self.queue.submit([enc.finish()]);
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        start.elapsed().as_secs_f64() / reps as f64
    }
}

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().expect("a number")).collect();
    let (nv, nk) = match args[..] {
        [nv, nk] => (nv, nk),
        _ => (48, 16),
    };
    let gpu = Gpu::open();

    // Correctness: two passes (37 tokens, then 5) against the CPU formula.
    let mut s_cpu: Vec<f32> = {
        let mut rng = Rng(7);
        (0..nv * D * D).map(|_| 0.05 * rng.next()).collect()
    };
    let s = gpu.storage(&s_cpu);
    let mut worst = 0f32;
    for (seed, t) in [(1u64, 37usize), (2, 5)] {
        let mut x = inputs(t, nv, nk);
        // Different inputs for each pass.
        let mut rng = Rng(seed);
        x.v.iter_mut().for_each(|e| *e += 0.1 * rng.next());
        let o = gpu.storage(&vec![0f32; t * nv * D]);
        gpu.run(&x, (t, nv, nk), &s, &o, 1);
        let want = cpu(&x, t, nv, nk, &mut s_cpu);
        let got = gpu.read(&o);
        let scale = want.iter().fold(0f32, |m, e| m.max(e.abs()));
        // (`f32::max` below drops a NaN)
        assert!(got.iter().all(|v| v.is_finite()), "values not finite");
        let err = want.iter().zip(&got).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
        worst = worst.max(err);
    }
    let s_got = gpu.read(&s);
    let s_scale = s_cpu.iter().fold(0f32, |m, e| m.max(e.abs()));
    let s_err = s_cpu.iter().zip(&s_got).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / s_scale;
    println!("check (V {nv} / K {nk}): output max rel err {worst:.2e}, state {s_err:.2e}");
    assert!(worst < 1e-4 && s_err < 1e-4, "the GPU recurrence does not match the CPU formula");

    // Timing: per pass, and per token of the pass.
    println!("{:>6} {:>12} {:>12}", "tokens", "ms/pass", "µs/token");
    for t in [1usize, 4, 16, 64, 128, 256, 512, 1024] {
        let x = inputs(t, nv, nk);
        let o = gpu.storage(&vec![0f32; t * nv * D]);
        let reps = (4096 / t).clamp(8, 512);
        gpu.run(&x, (t, nv, nk), &s, &o, 2); // warm-up
        let best = (0..3).map(|_| gpu.run(&x, (t, nv, nk), &s, &o, reps)).fold(f64::MAX, f64::min);
        println!("{t:>6} {:>12.3} {:>12.2}", best * 1e3, best * 1e6 / t as f64);
    }
}
