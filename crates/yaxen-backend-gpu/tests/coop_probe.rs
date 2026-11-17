//! The device's throughput of cooperative matrix products (16x16x16, f16 operands, f32
//! accumulators) and of f32 FMAs, as a reference for the kernels that use them (on a 780M:
//! about 12 and 5.7 TFLOPS, HISTORY 8.33):
//! `cargo test --release -p yaxen-backend-gpu --test coop_probe -- --ignored --nocapture`
use yaxen_backend_gpu::GpuBackend;

#[test]
#[ignore]
fn coop_throughput() {
    let mut gpu = GpuBackend::new().unwrap();
    eprintln!("caps: coop {} size {}", gpu.caps().coop, gpu.caps().coop_size);
    if gpu.caps().coop_size != 16 {
        eprintln!("no 16x16 cooperative matrices: skipped");
        return;
    }
    for wgs in [64u32, 128, 256] {
        let src = format!(
            "enable f16;
enable wgpu_cooperative_matrix;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
var<workgroup> a_s: array<f16, 256>;
var<workgroup> b_s: array<f16, 256>;
@compute @workgroup_size({wgs})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(subgroup_id) sg: u32) {{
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
        let groups = 1024u32;
        let t = gpu.debug_time_wgsl(&src, &[false], &[groups as u64 * 16 * 1024 * 4], &[], (groups, 1), 5);
        // (subgroups of 64 lanes)
        let sub = (wgs / 64).max(1) as f64;
        let flops = groups as f64 * sub * 1024.0 * 4.0 * 8192.0;
        eprintln!("coop wg {wgs}: {:.2} ms, {:.2} TFLOPS (if 64-lane subgroups)", t * 1e3, flops / t / 1e12);
    }
    let src = "@group(0) @binding(0) var<storage, read_write> y: array<vec4<f32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var a = vec4<f32>(f32(gid.x) * 1e-9);
    var b = a + 1.0; var c = a + 2.0; var d = a + 3.0;
    let m = vec4<f32>(0.999);
    for (var it = 0u; it < 4096u; it++) {
        a = fma(a, m, b); b = fma(b, m, c); c = fma(c, m, d); d = fma(d, m, a);
    }
    y[gid.x] = a + b + c + d;
}";
    let groups = 1024u32;
    let t = gpu.debug_time_wgsl(src, &[false], &[groups as u64 * 256 * 16], &[], (groups, 1), 5);
    let flops = groups as f64 * 256.0 * 4096.0 * 4.0 * 4.0 * 2.0;
    eprintln!("f32 fma: {:.2} ms, {:.2} TFLOPS", t * 1e3, flops / t / 1e12);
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
