//! The device's characteristics, as a reference for the kernels' design: memory and
//! workgroup-memory bandwidth, the rates of f32, f16, int8 dot and cooperative matrix
//! arithmetic, and a dispatch's cost. On a 780M (HISTORY 8.36): about 80 GB/s, 5.7 TFLOPS in
//! f32, 12 TFLOPS on the matrix cores. Also what the integer GEMM's parts cost
//! (`gemm_shape_costs`) and what the int8 dot product's rate depends on (`dot_rate_shapes`).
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

/// What a part of the integer GEMM's inner loop costs (HISTORY 8.59): a kernel of its shape
/// (256 lanes: 64 outputs x 128 tokens, a lane 4 outputs x 8 tokens, 8 u32 of K a block, 160
/// blocks: 34816 x 5120 at 512 rows) built up from the dot products alone.
///
/// The buffers are not filled: the first variants read zeros, later ones what earlier ones left
/// in the memory they get. The variants that stage weights from the buffer ran 8% faster on
/// zeros (run alone) than after the others (HISTORY 8.60): compare within one run.
struct Shape {
    /// The weights: registers (`r`), workgroup memory filled once (`l`), or staged every 4
    /// blocks from Q4_K-like rows by every lane, between two barriers (`s`; `c`: from values
    /// computed, not read; `S`: with the lane's places computed once before the loop), or
    /// filled once with the two barriers of a step kept (`B`).
    w: char,
    /// The activations: registers (`r`), 16 KB every workgroup reads (`s`), or the kernel's
    /// planes (`b`: a tile of 128 tokens x 5120, read once by each workgroup).
    x: char,
    /// The scales: none (`-`), registers (`r`), or loaded as the kernel does (`l`).
    scale: char,
    /// The activations' buffers as arrays of blocks (one bounds check a block, not a load).
    typed: bool,
    /// The 32 results of a lane written as the kernel writes them (`y [512][34816]`, 71 MB),
    /// not their sum.
    out: bool,
}

fn gemm_shape(sh: &Shape) -> String {
    use std::fmt::Write;
    let Shape { w, x, scale, typed, out } = *sh;
    let lanes = 256;
    let (xqt, xst) = if typed {
        ("array<array<vec4<u32>, 8>>", "array<array<vec4<f32>, 4>>")
    } else {
        ("array<vec4<u32>>", "array<vec4<f32>>")
    };
    // (what one lane stages of the step at `kf` into buffer `b`: block `q / 64`'s u32 pair `q % 4` of 4 rows)
    let stage_q = "let u = q / 64u;
            let sc = q % 4u;
            let sg = (q / 4u) % 16u;
            let row = wg.x * 64u + sg * 4u;
            let s0 = stage(row, sc, kf + u);
            let s1 = stage(row + 1u, sc, kf + u);
            let s2 = stage(row + 2u, sc, kf + u);
            let s3 = stage(row + 3u, sc, kf + u);
            wl[b * 512u + u * 128u + (2u * sc) * 16u + sg] = vec4<u32>(s0.x, s1.x, s2.x, s3.x);
            wl[b * 512u + u * 128u + (2u * sc + 1u) * 16u + sg] = vec4<u32>(s0.y, s1.y, s2.y, s3.y);
            let h = wq[(wg.x * 64u + q % 64u) * 720u + ((kf + u) / 8u) * 36u + 1u + ((kf + u) % 8u) / 4u];
            wsl[b * 256u + q] = vec2<f32>(f32(h & 63u), f32((h >> 6u) & 63u));";
    let (outs, toks) = (4, 8);
    let mut s = String::new();
    let o = &mut s;
    let gv = toks / 4;
    write!(
        o,
        "@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> xq: {xqt};
@group(0) @binding(2) var<storage, read> xs: {xst};
@group(0) @binding(3) var<storage, read> wq: array<u32>;
var<workgroup> wl: array<vec4<u32>, 1024>;
var<workgroup> wsl: array<vec2<f32>, 512>;
fn stage(row: u32, c: u32, kb: u32) -> vec2<u32> {{
    let v = {rawv};
    let e0 = (((v & 0x0f0f0f0fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
    let e1 = ((((v >> 4u) & 0x0f0f0f0fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
    return vec2<u32>(e0, e1);
}}
@compute @workgroup_size({lanes})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let sn = li % 16u;
    let st = li / 16u;
    for (var i = li; i < 512u; i += {lanes}u) {{ wl[i] = vec4<u32>(i, i + 1u, i + 2u, i + 3u); }}
    for (var i = li; i < 256u; i += {lanes}u) {{ wsl[i] = vec2<f32>(f32(i), 1.0); }}
    workgroupBarrier();
    var wr = vec4<u32>(li + 7u, li + 9u, li + 11u, li + 13u);
",
        rawv = if w == 'c' {
            "(row * 720u + (kb / 8u) * 36u + 4u + (kb % 8u) * 4u + c) * 2654435761u"
        } else {
            "wq[row * 720u + (kb / 8u) * 36u + 4u + (kb % 8u) * 4u + c]"
        },
    )
    .unwrap();
    for i in 0..outs {
        for j in 0..toks {
            writeln!(o, "    var r{i}_{j} = 0.0;\n    var a{i}_{j} = 0;").unwrap();
        }
    }
    for v in 0..gv {
        writeln!(o, "    let xc{v} = vec4<u32>(li * 3u + {v}u, li * 5u + {v}u, li * 7u + {v}u, li * 11u + {v}u);")
            .unwrap();
        writeln!(o, "    let xuc{v} = vec4<f32>(f32(li) + {v}.0, 2.0, 3.0, 4.0);").unwrap();
    }
    for i in 0..outs {
        writeln!(o, "    let wsc{i} = vec2<f32>(f32(li) + {i}.5, 0.25);").unwrap();
    }
    if w == 'S' {
        // (the lane's rows' first u32 of the step, its two places in `wl`, its scale's row)
        writeln!(
            o,
            "    let wb = (wg.x * 64u + ((li / 4u) % 16u) * 4u) * 720u + 4u + (li / 64u) * 4u + li % 4u;
    let lw = (li / 64u) * 128u + (li % 4u) * 32u + (li / 4u) % 16u;
    let hb = (wg.x * 64u + li % 64u) * 720u + 1u;"
        )
        .unwrap();
    }
    writeln!(o, "    for (var kq = 0u; kq < 160u; kq += 4u) {{\n        let cur = (kq / 4u) % 2u;").unwrap();
    if w == 'B' {
        writeln!(o, "        workgroupBarrier();").unwrap();
    }
    if w == 'S' {
        writeln!(
            o,
            "        {{
            let so = (kq / 8u) * 36u + (kq % 8u) * 4u;
            let v = vec4<u32>(wq[wb + so], wq[wb + 720u + so], wq[wb + 1440u + so], wq[wb + 2160u + so]);
            let m = vec4<u32>(0x0f0f0f0fu);
            let hi = vec4<u32>(0x80808080u);
            let c8 = vec4<u32>(0x08080808u);
            wl[cur * 512u + lw] = (((v & m) | hi) - c8) ^ hi;
            wl[cur * 512u + lw + 16u] = ((((v >> vec4<u32>(4u)) & m) | hi) - c8) ^ hi;
            let h = wq[hb + (kq / 8u) * 36u + (kq % 8u) / 4u];
            wsl[cur * 256u + li] = vec2<f32>(f32(h & 63u), f32((h >> 6u) & 63u));
        }}
        workgroupBarrier();"
        )
        .unwrap();
    }
    if w == 's' || w == 'c' {
        writeln!(
            o,
            "        if (li < 256u) {{\n            let q = li;\n            let kf = kq;\n            let b = cur;\n            {stage_q}\n        }}\n        workgroupBarrier();"
        )
        .unwrap();
    }
    writeln!(o, "        for (var u = 0u; u < 4u; u++) {{\n        let kb = kq + u;").unwrap();
    // (the activations' place: as the kernel's, [block][group of 4 tokens][8 u32])
    let xbase = match x {
        's' => "(kb % 4u) * 32u + (st % 16u) * 2u".to_string(),
        _ => "kb * 128u + wg.y * 32u + st * 2u".to_string(),
    };
    for v in 0..gv {
        writeln!(o, "        let xb{v} = {xbase} + {v}u;").unwrap();
        if typed {
            writeln!(o, "        let pq{v} = &xq[xb{v}];\n        let ps{v} = &xs[xb{v}];").unwrap();
        }
    }
    if scale != '-' {
        for i in 0..outs {
            for j in 0..toks {
                writeln!(o, "        a{i}_{j} = 0;").unwrap();
            }
        }
    }
    for k in 0..8 {
        match w {
            'r' => writeln!(o, "        wr += vec4<u32>(0x01010101u);\n        let w{k} = wr;").unwrap(),
            _ => writeln!(o, "        let w{k} = wl[cur * 512u + u * 128u + {}u + sn];", k * 16).unwrap(),
        }
        for v in 0..gv {
            match x {
                'r' => writeln!(o, "        let x{k}_{v} = xc{v};").unwrap(),
                _ if typed => writeln!(o, "        let x{k}_{v} = (*pq{v})[{k}];").unwrap(),
                _ => writeln!(o, "        let x{k}_{v} = xq[xb{v} * 8u + {k}u];").unwrap(),
            }
        }
        for i in 0..outs {
            for j in 0..toks {
                writeln!(o, "        a{i}_{j} += dot4I8Packed(w{k}[{i}], x{k}_{}[{}]);", j / 4, j % 4).unwrap();
            }
        }
    }
    if scale != '-' {
        for v in 0..gv {
            match (scale, x) {
                ('l', 's' | 'b') if typed => {
                    writeln!(o, "        let xu{v} = (*ps{v})[0];\n        let xm{v} = (*ps{v})[3];").unwrap()
                }
                ('l', 's' | 'b') => {
                    writeln!(o, "        let xu{v} = xs[xb{v} * 4u];\n        let xm{v} = xs[xb{v} * 4u + 3u];")
                        .unwrap()
                }
                _ => writeln!(o, "        let xu{v} = xuc{v};\n        let xm{v} = xuc{v}.wzyx;").unwrap(),
            }
        }
        for i in 0..outs {
            match (scale, w) {
                ('l', 'l' | 's' | 'B' | 'c' | 'S') => {
                    writeln!(o, "        let ws{i} = wsl[cur * 256u + u * 64u + sn * 4u + {i}u];").unwrap()
                }
                _ => writeln!(o, "        let ws{i} = wsc{i};").unwrap(),
            }
            for j in 0..toks {
                let (v, c) = (j / 4, j % 4);
                writeln!(o, "        r{i}_{j} += f32(a{i}_{j}) * (ws{i}.x * xu{v}[{c}]) - ws{i}.y * xm{v}[{c}];")
                    .unwrap();
            }
        }
    }
    writeln!(o, "        }}").unwrap();
    if w == 's' || w == 'B' || w == 'c' || w == 'S' {
        writeln!(o, "        workgroupBarrier();").unwrap();
    }
    if out {
        writeln!(o, "    }}").unwrap();
        for j in 0..toks {
            writeln!(o, "    {{ let ob = (wg.y * 128u + st * 8u + {j}u) * 34816u + wg.x * 64u + sn * 4u;").unwrap();
            for i in 0..outs {
                writeln!(o, "    y[ob + {i}u] = r{i}_{j} + f32(a{i}_{j});").unwrap();
            }
            writeln!(o, "    }}").unwrap();
        }
        writeln!(o, "}}").unwrap();
        return s;
    }
    writeln!(o, "    }}\n    var sum = 0.0;").unwrap();
    for i in 0..outs {
        for j in 0..toks {
            writeln!(o, "    sum += r{i}_{j} + f32(a{i}_{j});").unwrap();
        }
    }
    writeln!(o, "    y[(wg.y * 544u + wg.x) * {lanes}u + li] = sum;\n}}").unwrap();
    s
}

#[test]
#[ignore]
fn gemm_shape_costs() {
    let mut gpu = GpuBackend::new().unwrap();
    // (34816 x 5120 at 512 rows; the weights' rows of 20 Q4_K super-blocks: 100 MB)
    let sizes = [512 * 34816 * 4u64, 160 * 128 * 8 * 16, 160 * 128 * 4 * 16, 34816 * 720 * 4];
    let ro = [false, true, true, true];
    let ops = 2.0 * 34816.0 * 5120.0 * 512.0;
    let only = std::env::var("PROBE_ONLY").ok();
    let mut run = |what: &str, sh: Shape| {
        if only.as_ref().is_some_and(|o| !what.contains(o.as_str())) {
            return;
        }
        let src = gemm_shape(&sh);
        let t = time(&mut gpu, &src, &ro, &sizes, (544, 4), 10);
        row(what, ops / t / 1e12, "TOPS", t);
    };
    run("dots (operands in registers)", Shape { w: 'r', x: 'r', scale: '-', typed: false, out: false });
    run("dots, scales in registers", Shape { w: 'r', x: 'r', scale: 'r', typed: false, out: false });
    run("dots, weights from workgroup memory", Shape { w: 'l', x: 'r', scale: '-', typed: false, out: false });
    run("dots, activations from 16 KB", Shape { w: 'r', x: 's', scale: '-', typed: false, out: false });
    run("dots, activations from the tile", Shape { w: 'r', x: 'b', scale: '-', typed: false, out: false });
    run("dots, both loads", Shape { w: 'l', x: 'b', scale: '-', typed: false, out: false });
    run("dots, both loads, scales in registers", Shape { w: 'l', x: 'b', scale: 'r', typed: false, out: false });
    run("dots, both loads, scales loaded", Shape { w: 'l', x: 'b', scale: 'l', typed: false, out: false });
    run("all, weights staged", Shape { w: 's', x: 'b', scale: 'l', typed: false, out: false });
    run("all, weights staged, outputs written", Shape { w: 's', x: 'b', scale: 'l', typed: false, out: true });
    run("all, weights staged, blocks typed", Shape { w: 's', x: 'b', scale: 'l', typed: true, out: false });
    run("no staging, blocks typed", Shape { w: 'l', x: 'b', scale: 'l', typed: true, out: false });
    run("no staging, the step's two barriers", Shape { w: 'B', x: 'b', scale: 'l', typed: false, out: false });
    run("staged from computed values (no reads)", Shape { w: 'c', x: 'b', scale: 'l', typed: false, out: false });
    run("staged, the lane's places computed once", Shape { w: 'S', x: 'b', scale: 'l', typed: false, out: false });
}

/// A lane's int8 dot products alone, 40960 of them: `nacc` running sums, `body` products a turn
/// of the loop, each `a += dot4I8Packed(S0, S1)` (one `v_dot4_i32_iu8 a, S0, S1, a`). An
/// operand (`ops`: S0's and S1's kind), chosen so that no two products are the same and none
/// leaves the loop:
/// - `A` the sum's own value, `B` another sum's (the one `far` further; the sums get registers
///   in a row, so `far` is the distance between the registers), `C` a constant;
/// - S0: `q` one register, `R` one of 32 the loop does not change (another every 8 products),
///   `1` `2` `4` `8` one of 4 (another every 1, 2, 4, 8 products), `S` one of 4 stepped every 32
///   products (as `gemm_shape`'s weights);
/// - S1: `q` one register, `R` one of 8 the loop does not change (another every product), `T`
///   the same 8 stepped every 256 products.
///
/// `order` 1 takes the even sums and then the odd ones. The values are scaled by the
/// dispatch's `p.w` (S0's registers and the constant), `p.x` (S1's registers) and `p.a` (the
/// sums' first values): 0 makes them zeros, with the same code.
fn dot_shape(nacc: usize, body: usize, ops: &str, far: usize, order: usize) -> String {
    use std::fmt::Write;
    let ops = ops.as_bytes();
    let mut s = String::new();
    let o = &mut s;
    write!(
        o,
        "@group(0) @binding(0) var<storage, read_write> y: array<i32>;
struct P {{ w: u32, x: u32, a: u32, r0: u32 }}
var<immediate> p: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let id = wg.x * 256u + li;
"
    )
    .unwrap();
    for i in 0..nacc {
        writeln!(o, "    var a{i} = i32((id + {i}u) * p.a);").unwrap();
    }
    writeln!(o, "    var wr = vec4<u32>(li + 7u, li + 9u, li + 11u, li + 13u) * p.w;").unwrap();
    for k in 0..8 {
        let m = 8 * k;
        writeln!(
            o,
            "    let wc{k} = vec4<u32>(li * {}u + 1u, li * {}u + 2u, li * {}u + 3u, li * {}u + 4u) * p.w;",
            3 + m,
            5 + m,
            7 + m,
            9 + m
        )
        .unwrap();
    }
    writeln!(o, "    var x0 = vec4<u32>(li * 3u, li * 5u, li * 7u, li * 11u) * p.x;").unwrap();
    writeln!(o, "    var x1 = vec4<u32>(li * 3u + 1u, li * 5u + 1u, li * 7u + 1u, li * 11u + 1u) * p.x;").unwrap();
    writeln!(o, "    for (var it = 0u; it < {}u; it++) {{", 40960 / body).unwrap();
    for d in 0..body {
        let i = match order {
            0 => d % nacc,
            _ => (2 * (d % nacc)) % nacc + (d % nacc) / (nacc / 2),
        };
        if ops.contains(&b'S') && d % 32 == 0 {
            writeln!(o, "        wr += vec4<u32>(0x01010101u * p.w);").unwrap();
        }
        if ops.contains(&b'T') && d % 256 == 0 {
            writeln!(o, "        x0 += vec4<u32>(0x01010101u * p.x);\n        x1 += vec4<u32>(0x01010101u * p.x);")
                .unwrap();
        }
        let operand = |n: usize| match ops[n] {
            b'A' => format!("u32(a{i})"),
            b'B' => format!("u32(a{})", (i + far) % nacc),
            b'C' => "(0x01020304u * p.w)".to_string(),
            b'S' => format!("wr[{}]", (d % 32) / 8),
            c @ (b'1' | b'2' | b'4' | b'8') => format!("wc0[{}]", (d / (c - b'0') as usize) % 4),
            b'R' if n == 0 => format!("wc{}[{}]", (d / 32) % 8, (d % 32) / 8),
            b'q' if n == 0 => "wc0[0]".to_string(),
            b'q' => "x0[0]".to_string(),
            _ => format!("x{}[{}]", (d % 8) / 4, d % 4),
        };
        writeln!(o, "        a{i} += dot4I8Packed({}, {});", operand(0), operand(1)).unwrap();
    }
    writeln!(o, "    }}\n    var sum = 0;").unwrap();
    for i in 0..nacc {
        writeln!(o, "    sum += a{i};").unwrap();
    }
    writeln!(o, "    y[id] = sum;\n}}").unwrap();
    s
}

/// What the int8 dot product's rate depends on (HISTORY 8.61): which registers hold its three
/// operands. With two of them in one register it runs at the device's rate whatever the loop;
/// with three registers, the distance between S1's and the sum's decides (a multiple of 4: the
/// slowest; 2 more than one: as fast as with two), and every change of S0 costs. The values
/// do not matter. The compiler places the registers: `RADV_DEBUG=shaders` shows where.
///
/// `PROBE_LIST="ops:sums:body[:far[:order]] ..."` runs other shapes, `PROBE_ROUNDS=n` repeats
/// the measurement (to watch the sensors meanwhile).
#[test]
#[ignore]
fn dot_rate_shapes() {
    let mut gpu = GpuBackend::new().unwrap();
    let rounds = std::env::var("PROBE_ROUNDS").ok().map_or(1, |r| r.parse().unwrap());
    let groups = 2176u32;
    let mut run = |ops: &str, nacc: usize, body: usize, far: usize, order: usize, imm: [u32; 3]| {
        let src = dot_shape(nacc, body, ops, far, order);
        let n = groups as u64 * 256;
        let t = (0..3 * rounds)
            .map(|_| gpu.debug_time_wgsl(&src, &[false], &[n * 4], &imm, (groups, 1), 10))
            .fold(f64::INFINITY, f64::min);
        let what = format!("{ops}, {nacc} sums, {body} a turn, other +{far}, order {order}, values x {imm:?}");
        row(&what, 8.0 * n as f64 * 40960.0 / t / 1e12, "TOPS", t);
    };
    let one = [1, 1, 1];
    if let Ok(list) = std::env::var("PROBE_LIST") {
        for v in list.split_whitespace() {
            let f: Vec<&str> = v.split(':').collect();
            let nacc: usize = f[1].parse().unwrap();
            let far = f.get(3).map_or(nacc / 2, |k| k.parse().unwrap());
            run(f[0], nacc, f[2].parse().unwrap(), far, f.get(4).map_or(0, |k| k.parse().unwrap()), one);
        }
        return;
    }
    // (two of the operands in one register: the loop's length and the sums' number do not matter)
    run("AC", 4, 4, 2, 0, one);
    run("AC", 32, 256, 16, 0, one);
    run("RA", 32, 256, 16, 0, one);
    run("AB", 32, 256, 8, 0, one);
    // (three registers: the distance between S1's and the sum's)
    for far in [1, 2, 3, 4, 5, 6, 8, 16] {
        run("qB", 32, 256, far, 0, one);
    }
    // (the same with S0 another register every 8, 4, 2, 1 products)
    for ops in ["RB", "4B", "2B", "1B"] {
        for far in [2, 3, 4] {
            run(ops, 32, 256, far, 0, one);
        }
    }
    // (the sums in another order: the registers' distance is not all)
    for far in [2, 4, 8] {
        run("qB", 32, 256, far, 1, one);
    }
    // (as the GEMM's: 4 weights x 8 activations)
    run("SR", 32, 256, 16, 0, one);
    run("RT", 32, 256, 16, 0, one);
    // (the same code on zeros)
    run("AC", 32, 256, 16, 0, [0, 0, 0]);
    run("qB", 32, 256, 4, 0, [0, 0, 0]);
    run("SR", 32, 256, 16, 0, [0, 0, 0]);
}
