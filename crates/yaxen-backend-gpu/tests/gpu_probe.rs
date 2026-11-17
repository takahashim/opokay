//! The device's characteristics, as a reference for the kernels' design: memory and
//! workgroup-memory bandwidth, the rates of f32, f16, int8 dot and cooperative matrix
//! arithmetic, and a dispatch's cost. On a 780M (HISTORY 8.36): about 80 GB/s, 5.7 TFLOPS in
//! f32, 12 TFLOPS on the matrix cores.
//! `cargo test --release -p yaxen-backend-gpu --test gpu_probe -- --ignored --nocapture --test-threads 1`

use yaxen_backend_gpu::GpuBackend;

/// The GPU time per dispatch of `src` (best of 3 runs of `reps`).
fn time(gpu: &mut GpuBackend, src: &str, ro: &[bool], sizes: &[u64], groups: (u32, u32), reps: usize) -> f64 {
    (0..3).map(|_| gpu.debug_time_wgsl(src, ro, sizes, &[], groups, reps)).fold(f64::INFINITY, f64::min)
}

/// A table row: what, how fast, the time per dispatch.
fn row(what: &str, rate: f64, unit: &str, secs: f64) {
    eprintln!("  {what:<44} {rate:>9.2} {unit:<8} ({:.3} ms a dispatch)", secs * 1e3);
}

#[test]
#[ignore]
fn device_characteristics() {
    let mut gpu = GpuBackend::new().unwrap();
    let caps = gpu.caps();
    eprintln!(
        "{} ({:?}): subgroups {}, f16 {}, matrices {}x{}, workgroup memory {} KiB",
        caps.name,
        caps.api,
        caps.subgroups,
        caps.f16,
        caps.coop_size,
        caps.coop_size,
        caps.max_workgroup_storage / 1024
    );
    let groups = 1024u32;

    // Memory: a 512 MiB buffer read (and written) once, vec4 by vec4, by 256 Ki lanes.
    let big = 512u64 << 20;
    let read = "@group(0) @binding(0) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let stride = nw.x * 256u;
    var acc = vec4<f32>(0.0);
    for (var i = g.x; i < arrayLength(&x); i += stride) { acc += x[i]; }
    y[g.x] = acc;
}";
    let t = time(&mut gpu, read, &[false, true], &[groups as u64 * 256 * 16, big], (groups, 1), 5);
    row("memory read (512 MiB)", big as f64 / t / 1e9, "GB/s", t);
    let write = "@group(0) @binding(0) var<storage, read_write> y: array<vec4<f32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let stride = nw.x * 256u;
    for (var i = g.x; i < arrayLength(&y); i += stride) { y[i] = vec4<f32>(f32(i)); }
}";
    let t = time(&mut gpu, write, &[false], &[big], (groups, 1), 5);
    row("memory write (512 MiB)", big as f64 / t / 1e9, "GB/s", t);

    // Arithmetic: 4 independent chains of 4096 steps a lane.
    let fma = "@group(0) @binding(0) var<storage, read_write> y: array<vec4<f32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    var a = vec4<f32>(f32(g.x) * 1e-9);
    var b = a + 1.0; var c = a + 2.0; var d = a + 3.0;
    let m = vec4<f32>(0.999);
    for (var it = 0u; it < 4096u; it++) {
        a = fma(a, m, b); b = fma(b, m, c); c = fma(c, m, d); d = fma(d, m, a);
    }
    y[g.x] = a + b + c + d;
}";
    let ops = groups as f64 * 256.0 * 4096.0 * 4.0 * 4.0;
    let t = time(&mut gpu, fma, &[false], &[groups as u64 * 256 * 16], (groups, 1), 5);
    row("f32 fma (vec4)", 2.0 * ops / t / 1e12, "TFLOPS", t);
    if caps.f16 {
        let t = time(
            &mut gpu,
            &format!(
                "enable f16;\n{}",
                fma.replace("vec4<f32>(f32(g.x) * 1e-9)", "vec4<f16>(f16(g.x % 7u) * 0.001h)")
                    .replace("vec4<f32>(0.999)", "vec4<f16>(0.999h)")
                    .replace("y[g.x] = a + b + c + d;", "y[g.x] = vec4<f32>(a + b + c + d);")
                    .replace("+ 1.0", "+ 1.0h")
                    .replace("+ 2.0", "+ 2.0h")
                    .replace("+ 3.0", "+ 3.0h")
            ),
            &[false],
            &[groups as u64 * 256 * 16],
            (groups, 1),
            5,
        );
        row("f16 fma (vec4)", 2.0 * ops / t / 1e12, "TFLOPS", t);
    }
    let dot = "@group(0) @binding(0) var<storage, read_write> y: array<i32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    var a = i32(g.x); var b = a + 1; var c = a + 2; var d = a + 3;
    let w = 0x01020304u;
    for (var it = 0u; it < 4096u; it++) {
        a = a + dot4I8Packed(u32(a), w); b = b + dot4I8Packed(u32(b), w);
        c = c + dot4I8Packed(u32(c), w); d = d + dot4I8Packed(u32(d), w);
    }
    y[g.x] = a + b + c + d;
}";
    let t = time(&mut gpu, dot, &[false], &[groups as u64 * 256 * 4], (groups, 1), 5);
    // (each dot4I8Packed: 4 multiplies and adds)
    row(
        "int8 dot (dot4I8Packed, 4 multiply-adds)",
        2.0 * 4.0 * groups as f64 * 256.0 * 4096.0 * 4.0 / t / 1e12,
        "TOPS",
        t,
    );
    if caps.coop_size == 16 {
        let wgs = 256u32;
        let src = format!(
            "enable f16;
enable wgpu_cooperative_matrix;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
var<workgroup> a_s: array<f16, 256>;
var<workgroup> b_s: array<f16, 256>;
@compute @workgroup_size({wgs})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(subgroup_id) sg: u32, @builtin(num_subgroups) ns: u32) {{
    for (var i = li; i < 256u; i += {wgs}u) {{ a_s[i] = f16(f32(i % 7u) * 0.01); b_s[i] = f16(f32(i % 5u) * 0.01); }}
    workgroupBarrier();
    let z = 0u;
    let a = coopLoadT<coop_mat16x16<f16, A>>(&a_s[z], 16u);
    let b = coopLoad<coop_mat16x16<f16, B>>(&b_s[z], 16u);
    var c0 = coop_mat16x16<f32, C>();
    var c1 = coop_mat16x16<f32, C>();
    var c2 = coop_mat16x16<f32, C>();
    var c3 = coop_mat16x16<f32, C>();
    for (var it = 0u; it < 1024u; it++) {{
        c0 = coopMultiplyAdd(a, b, c0);
        c1 = coopMultiplyAdd(a, b, c1);
        c2 = coopMultiplyAdd(a, b, c2);
        c3 = coopMultiplyAdd(a, b, c3);
    }}
    let o = (wg.x * 16u + sg) * 1024u;
    let o1 = o + 256u;
    let o2 = o + 512u;
    let o3 = o + 768u;
    coopStoreT(c0, &y[o], 16u);
    coopStoreT(c1, &y[o1], 16u);
    coopStoreT(c2, &y[o2], 16u);
    coopStoreT(c3, &y[o3], 16u);
}}"
        );
        let t = time(&mut gpu, &src, &[false], &[groups as u64 * 16 * 1024 * 4], (groups, 1), 5);
        // (a 16x16x16 product: 8192 flops; subgroups of 64 lanes)
        let flops = groups as f64 * (wgs / 64) as f64 * 1024.0 * 4.0 * 8192.0;
        row("matrices 16x16x16 f16 -> f32 (64-lane subgroups)", flops / t / 1e12, "TFLOPS", t);
    }

    // Workgroup memory: vec4 loads, consecutive lanes 16 bytes apart, then 128 bytes apart.
    for (what, index) in [
        ("workgroup memory, lanes 16 B apart", "(it * 256u + li) % 2048u"),
        ("workgroup memory, lanes 128 B apart", "(li * 8u + it) % 2048u"),
    ] {
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> y: array<vec4<f32>>;
var<workgroup> s: array<vec4<f32>, 2048>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    for (var i = li; i < 2048u; i += 256u) {{ s[i] = vec4<f32>(f32(i)); }}
    workgroupBarrier();
    var acc = vec4<f32>(0.0);
    for (var it = 0u; it < 2048u; it++) {{ acc += s[{index}]; }}
    y[g.x] = acc;
}}"
        );
        let t = time(&mut gpu, &src, &[false], &[groups as u64 * 256 * 16], (groups, 1), 5);
        row(what, groups as f64 * 256.0 * 2048.0 * 16.0 / t / 1e12, "TB/s", t);
    }

    // A dispatch's cost: an empty kernel, one workgroup, many times.
    let empty = "@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) { if (li == 0u) { y[0] = 1.0; } }";
    let t = time(&mut gpu, empty, &[false], &[256], (1, 1), 2000);
    row("an empty dispatch", t * 1e6, "us", t);
}

/// Whether a product with zeros in A ignores what B holds at their rows (as the masked keys
/// of the attention rely on).
#[test]
#[ignore]
fn coop_zero_rows_are_ignored() {
    let mut gpu = GpuBackend::new().unwrap();
    if gpu.caps().coop_size != 16 {
        return;
    }
    let src = "enable f16;
enable wgpu_cooperative_matrix;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> a: array<f16>;
@group(0) @binding(2) var<storage, read> b: array<f16>;
@compute @workgroup_size(64)
fn main() {
    let z = 0u;
    let am = coopLoadT<coop_mat16x16<f16, A>>(&a[z], 16u);
    let bm = coopLoadT<coop_mat16x16<f16, B>>(&b[z], 16u);
    var c = coop_mat16x16<f32, C>();
    c = coopMultiplyAdd(am, bm, c);
    coopStoreT(c, &y[z], 16u);
}";
    let h = |v: f32| half::f16::from_f32(v).to_le_bytes();
    // A: rows of 0.3.., with columns 5.. zero; B: rows 0..5 as given, rows 5.. `fill`.
    let run = |gpu: &mut GpuBackend, fill: f32| {
        let mut a = Vec::new();
        let mut b = Vec::new();
        for r in 0..16 {
            for c in 0..16 {
                // (probabilities: some below f16's smallest normal, 6.1e-5)
                let pv = [1.0, 0.3, 2.0e-5, 3.0e-7, 0.05][c % 5] * (1.0 + 0.01 * r as f32);
                a.extend(h(if c < 5 { pv } else { 0.0 }));
                b.extend(h(if r < 5 { 0.5 - 0.02 * (r * 16 + c) as f32 } else { fill }));
            }
        }
        let out = gpu.debug_run_wgsl(src, &[false, true, true], &[vec![0u8; 1024], a, b], (1, 1));
        bytemuck::cast_slice::<u8, f32>(&out).to_vec()
    };
    let base = run(&mut gpu, 0.0);
    for fill in [1.0, -3.0, 1234.5, 6.0e4, 1.0e-6] {
        let got = run(&mut gpu, fill);
        let diff = got.iter().zip(&base).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("B rows past A's columns = {fill}: max difference {diff:e}");
    }
}
