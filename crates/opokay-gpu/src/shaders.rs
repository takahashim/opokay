//! WGSL kernels. Per-dispatch scalars come through `var<immediate>` (Vulkan push constants).
//! Binding 0 is always the output buffer.

/// Weight access for `[N, K]` Q8 matrices: `load4(row, i)` returns weights `4i..4i+4`.
pub const W_Q8: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Scales of a row: `blocks` f16 values, padded when `blocks` is a multiple of 256 (see
// `pad_scales` on the host).
fn sstride(blocks: u32) -> u32 { return blocks + select(0u, {SPAD}u, blocks % 256u == 0u); }
// u32 of a row of values: `w`, padded when a multiple of {QMOD} (see `pad_rows` on the host).
fn qstride(w: u32) -> u32 { return w + select(0u, {QPAD}u, w % {QMOD}u == 0u); }
fn load4(row: u32, i: u32) -> vec4<f32> {
    let q = bitcast<i32>(wq[row * qstride(p.k / 4u) + i]);
    let b = row * sstride(p.k / 32u) + i / 8u;
    let s2 = unpack2x16float(wsc[b / 2u]);
    let s = select(s2.x, s2.y, (b & 1u) == 1u);
    return vec4<f32>(
        f32(extractBits(q, 0u, 8u)), f32(extractBits(q, 8u, 8u)),
        f32(extractBits(q, 16u, 8u)), f32(extractBits(q, 24u, 8u))) * s;
}
"#;

/// Weight access for `[N, K]` Q4 matrices (8 nibbles per u32, `q + 8`).
pub const W_Q4: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Scales of a row: `blocks` f16 values, padded when `blocks` is a multiple of 256 (see
// `pad_scales` on the host).
fn sstride(blocks: u32) -> u32 { return blocks + select(0u, {SPAD}u, blocks % 256u == 0u); }
// u32 of a row of values: `w`, padded when a multiple of {QMOD} (see `pad_rows` on the host).
fn qstride(w: u32) -> u32 { return w + select(0u, {QPAD}u, w % {QMOD}u == 0u); }
fn load4(row: u32, i: u32) -> vec4<f32> {
    let u = wq[row * qstride(p.k / 8u) + i / 2u] >> (16u * (i & 1u));
    let b = row * sstride(p.k / 32u) + i / 8u;
    let s2 = unpack2x16float(wsc[b / 2u]);
    let s = select(s2.x, s2.y, (b & 1u) == 1u);
    return (vec4<f32>(f32(u & 15u), f32((u >> 4u) & 15u), f32((u >> 8u) & 15u), f32((u >> 12u) & 15u)) - 8.0) * s;
}
"#;

/// Weight access for `[N, K]` bf16 matrices (two bf16 per u32, little endian).
pub const W_BF16: &str = r#"
@group(0) @binding(2) var<storage, read> wb: array<vec2<u32>>;
fn load4(row: u32, i: u32) -> vec4<f32> {
    let u = wb[row * (p.k / 4u) + i];
    return vec4<f32>(
        bitcast<f32>(u.x << 16u), bitcast<f32>(u.x & 0xffff0000u),
        bitcast<f32>(u.y << 16u), bitcast<f32>(u.y & 0xffff0000u));
}
"#;

pub const MM_PARAMS: &str = r#"
struct P { n: u32, k: u32, t: u32, r0: u32 } // r0: first row (multi-row GEMV only)
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
"#;

/// GEMV weight access, 16 weights per call (one 16-byte load for Q8, two for bf16).
pub const W_Q8_16: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Scales of a row: `blocks` f16 values, padded when `blocks` is a multiple of 256 (see
// `pad_scales` on the host).
fn sstride(blocks: u32) -> u32 { return blocks + select(0u, {SPAD}u, blocks % 256u == 0u); }
// u32 of a row of values: `w`, padded when a multiple of {QMOD} (see `pad_rows` on the host).
fn qstride(w: u32) -> u32 { return w + select(0u, {QPAD}u, w % {QMOD}u == 0u); }
fn unpack_q8(u: u32) -> vec4<f32> {
    let q = bitcast<i32>(u);
    return vec4<f32>(f32(extractBits(q, 0u, 8u)), f32(extractBits(q, 8u, 8u)),
                     f32(extractBits(q, 16u, 8u)), f32(extractBits(q, 24u, 8u)));
}
fn load16(row: u32, j: u32) -> array<vec4<f32>, 4> {
    let u = wq[row * (qstride(p.k / 4u) / 4u) + j];
    let b = row * sstride(p.k / 32u) + j / 2u;
    let s2 = unpack2x16float(wsc[b / 2u]);
    let s = select(s2.x, s2.y, (b & 1u) == 1u);
    return array<vec4<f32>, 4>(unpack_q8(u.x) * s, unpack_q8(u.y) * s, unpack_q8(u.z) * s, unpack_q8(u.w) * s);
}
fn wdot16(row: u32, j: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    let w = load16(row, j);
    return dot(w[0], x0) + dot(w[1], x1) + dot(w[2], x2) + dot(w[3], x3);
}
"#;

pub const W_Q4_16: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Scales of a row: `blocks` f16 values, padded when `blocks` is a multiple of 256 (see
// `pad_scales` on the host).
fn sstride(blocks: u32) -> u32 { return blocks + select(0u, {SPAD}u, blocks % 256u == 0u); }
// u32 of a row of values: `w`, padded when a multiple of {QMOD} (see `pad_rows` on the host).
fn qstride(w: u32) -> u32 { return w + select(0u, {QPAD}u, w % {QMOD}u == 0u); }
fn unpack_q4(u: u32, s: f32) -> array<vec4<f32>, 2> {
    let lo = vec4<f32>(f32(u & 15u), f32((u >> 4u) & 15u), f32((u >> 8u) & 15u), f32((u >> 12u) & 15u));
    let hi = vec4<f32>(f32((u >> 16u) & 15u), f32((u >> 20u) & 15u), f32((u >> 24u) & 15u), f32(u >> 28u));
    return array<vec4<f32>, 2>((lo - 8.0) * s, (hi - 8.0) * s);
}
fn load16(row: u32, j: u32) -> array<vec4<f32>, 4> {
    let u = wq[row * (qstride(p.k / 8u) / 2u) + j];
    let b = row * sstride(p.k / 32u) + j / 2u;
    let s2 = unpack2x16float(wsc[b / 2u]);
    let s = select(s2.x, s2.y, (b & 1u) == 1u);
    let a = unpack_q4(u.x, s);
    let c = unpack_q4(u.y, s);
    return array<vec4<f32>, 4>(a[0], a[1], c[0], c[1]);
}
fn wdot16(row: u32, j: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    let w = load16(row, j);
    return dot(w[0], x0) + dot(w[1], x1) + dot(w[2], x2) + dot(w[3], x3);
}
"#;

pub const W_BF16_16: &str = r#"
@group(0) @binding(2) var<storage, read> wb: array<vec4<u32>>;
fn bf2(u: u32) -> vec2<f32> { return vec2<f32>(bitcast<f32>(u << 16u), bitcast<f32>(u & 0xffff0000u)); }
fn load16(row: u32, j: u32) -> array<vec4<f32>, 4> {
    let i = row * (p.k / 8u) + 2u * j;
    let a = wb[i];
    let b = wb[i + 1u];
    return array<vec4<f32>, 4>(vec4<f32>(bf2(a.x), bf2(a.y)), vec4<f32>(bf2(a.z), bf2(a.w)),
                               vec4<f32>(bf2(b.x), bf2(b.y)), vec4<f32>(bf2(b.z), bf2(b.w)));
}
fn wdot16(row: u32, j: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    let w = load16(row, j);
    return dot(w[0], x0) + dot(w[1], x1) + dot(w[2], x2) + dot(w[3], x3);
}
"#;

/// Decode GEMV (one activation row) with subgroups: 8 output rows per workgroup, 32
/// lanes per row reduced with shuffles (no workgroup memory or barriers), the
/// activation loads issued before the weight loads. Faster than `GEMV` for every
/// weight type (2B GGUF o_proj 76 -> 60 us; 0.8B Q4 draft 142 -> 148 tok/s).
pub const GEMV_T1: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let group = wg.y * nw.x + wg.x;
    let row = group * 8u + li / 32u;
    let lane = li % 32u;
    let k16 = p.k / 16u;
    // Rows past the end compute a copy of the last row (uniform control flow for the
    // shuffles) and do not store it.
    let r = min(row, p.n - 1u);
    var acc = 0.0;
    for (var j = lane; j < k16; j += 32u) {
        let xb = 4u * j;
        let x0 = x[xb];
        let x1 = x[xb + 1u];
        let x2 = x[xb + 2u];
        let x3 = x[xb + 3u];
        acc += wdot16(r, j, x0, x1, x2, x3);
    }
    for (var s = 16u; s > 0u; s >>= 1u) { acc += subgroupShuffleXor(acc, s); }
    if (lane == 0u && row < p.n) { y[row] = acc; }
}
"#;

/// Matrix-vector product for up to MAXT activation rows (substituted: 1 for decode,
/// 8 otherwise). 8 output rows per workgroup, 32 lanes per row, each lane loading 16
/// weights at a time, so every weight is read exactly once with wide loads.
pub const GEMV: &str = r#"
const MAXT: u32 = {MAXT}u;
var<workgroup> red: array<f32, {RED}>; // [MAXT][256]

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let group = wg.y * nw.x + wg.x;
    let row = group * 8u + li / 32u;
    let lane = li % 32u;
    let k4 = p.k / 4u;
    let k16 = p.k / 16u;
    var acc: array<f32, MAXT>;
    for (var t = 0u; t < MAXT; t++) { acc[t] = 0.0; }
    if (row < p.n) {
        for (var j = lane; j < k16; j += 32u) {
            let w = load16(row, j);
            for (var t = 0u; t < MAXT; t++) {
                if (t < p.t) {
                    let xb = t * k4 + 4u * j;
                    acc[t] += dot(w[0], x[xb]) + dot(w[1], x[xb + 1u]) + dot(w[2], x[xb + 2u]) + dot(w[3], x[xb + 3u]);
                }
            }
        }
    }
    for (var t = 0u; t < MAXT; t++) { red[t * 256u + li] = acc[t]; }
    workgroupBarrier();
    for (var s = 16u; s > 0u; s >>= 1u) {
        if (lane < s) {
            for (var t = 0u; t < MAXT; t++) {
                red[t * 256u + li] += red[t * 256u + li + s];
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u && row < p.n) {
        for (var t = 0u; t < MAXT; t++) {
            if (t < p.t) { y[t * p.n + row] = red[t * 256u + li]; }
        }
    }
}
"#;

/// Matrix product for a few activation rows (speculative verification, tiny prompts).
/// Exactly `{T}` rows. K is walked in chunks of 512: the workgroup stages that slice of all
/// T activation rows in workgroup memory once, and its 8 lane groups x `{R}` weight rows
/// all read it from there, so activations cost neither L2 traffic nor registers. Lanes of
/// a 32-wide group are summed with subgroup shuffles. Needs K % 512 == 0 and SUBGROUP.
pub const GEMV_MULTI: &str = r#"
const T: u32 = {T}u;
const R: u32 = {R}u;
var<workgroup> xs: array<vec4<f32>, {T128}>; // [T][4 m][32 lanes]

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let group = wg.y * nw.x + wg.x;
    let grp = li / 32u;
    let lane = li % 32u;
    let row0 = (group * 8u + grp) * R;
    let k4 = p.k / 4u;
    let k16 = p.k / 16u;
    var acc: array<f32, {RT}>;
    for (var i = 0u; i < R * T; i++) { acc[i] = 0.0; }
    for (var c = 0u; c < k16; c += 32u) {
        for (var i = li; i < T * 128u; i += 256u) {
            let t = i / 128u;
            let o = i % 128u; // vec4 index within the chunk: unit o/4, part o%4
            xs[t * 128u + (o % 4u) * 32u + o / 4u] = x[(p.r0 + t) * k4 + c * 4u + o];
        }
        workgroupBarrier();
        var w: array<array<vec4<f32>, 4>, R>;
        for (var r = 0u; r < R; r++) {
            if (row0 + r < p.n) { w[r] = load16(row0 + r, c + lane); }
        }
        for (var t = 0u; t < T; t++) {
            let x0 = xs[t * 128u + lane];
            let x1 = xs[t * 128u + 32u + lane];
            let x2 = xs[t * 128u + 64u + lane];
            let x3 = xs[t * 128u + 96u + lane];
            for (var r = 0u; r < R; r++) {
                acc[r * T + t] += dot(w[r][0], x0) + dot(w[r][1], x1) + dot(w[r][2], x2) + dot(w[r][3], x3);
            }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < R * T; i++) {
        var v = acc[i];
        v += subgroupShuffleXor(v, 16u);
        v += subgroupShuffleXor(v, 8u);
        v += subgroupShuffleXor(v, 4u);
        v += subgroupShuffleXor(v, 2u);
        v += subgroupShuffleXor(v, 1u);
        acc[i] = v;
    }
    if (lane == 0u) {
        for (var r = 0u; r < R; r++) {
            if (row0 + r < p.n) {
                for (var t = 0u; t < T; t++) { y[(p.r0 + t) * p.n + row0 + r] = acc[r * T + t]; }
            }
        }
    }
}
"#;

/// `(offset + w) * x / rms(x)`, one row per workgroup.
pub const RMSNORM: &str = r#"
struct P { cols: u32, offset: f32, eps: f32, _pad: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wg.x * p.cols;
    var s = 0.0;
    for (var i = li; i < p.cols; i += 256u) { let v = x[base + i]; s += v * v; }
    red[li] = s;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let r = 1.0 / sqrt(red[0] / f32(p.cols) + p.eps);
    for (var i = li; i < p.cols; i += 256u) { y[base + i] = (p.offset + w[i]) * (x[base + i] * r); }
}
"#;

/// Causal (optionally sliding-window) attention with online softmax over each row's own
/// sequence: key `j` of a row lives in slot `pages[pt + j / 128] * 128 + j % 128`.
/// One workgroup per (query head, row); 128 lanes = head_dim, 128 keys per step.
pub const ATTENTION: &str = r#"
struct P { hq: u32, hkv: u32, window: u32, scale: f32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read> rmeta: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> pages: array<u32>;
var<workgroup> qs: array<vec4<f32>, 32>;
var<workgroup> sc: array<f32, 128>;
var<workgroup> red: array<f32, 128>;
var<workgroup> kslot: array<u32, 128>; // KV slot of each key in the current step

fn slot(pt: u32, key: u32) -> u32 {
    return pages[pt + key / 128u] * 128u + key % 128u;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let t = wg.y;
    let qd = p.hq * 128u;
    let kvd = p.hkv * 128u;
    let kh = h / (p.hq / p.hkv);
    let m4 = rmeta[t];
    let pos = m4.x;
    let pt = m4.z;
    var lo = 0u;
    if (p.window > 0u && pos + 1u > p.window) { lo = pos + 1u - p.window; }
    if (li < 32u) {
        let qb = t * qd + h * 128u + li * 4u;
        qs[li] = vec4<f32>(q[qb], q[qb + 1u], q[qb + 2u], q[qb + 3u]);
    }
    workgroupBarrier();
    var m = -1e30;
    var l = 0.0;
    var acc = 0.0;
    for (var base = lo; base <= pos; base += 128u) {
        let key = base + li;
        var s = -1e30;
        if (key <= pos) {
            let ks = slot(pt, key);
            kslot[li] = ks;
            let off = (ks * kvd + kh * 128u) / 4u;
            var d = 0.0;
            for (var i = 0u; i < 32u; i++) { d += dot(qs[i], kc[off + i]); }
            s = d * p.scale;
        }
        red[li] = s;
        workgroupBarrier();
        for (var st = 64u; st > 0u; st >>= 1u) {
            if (li < st) { red[li] = max(red[li], red[li + st]); }
            workgroupBarrier();
        }
        let nm = max(m, red[0]);
        var e = 0.0;
        if (key <= pos) { e = exp(s - nm); }
        sc[li] = e;
        workgroupBarrier();
        let corr = exp(m - nm);
        l *= corr;
        acc *= corr;
        let cnt = min(128u, pos + 1u - base);
        for (var j = 0u; j < cnt; j++) {
            let w = sc[j];
            l += w;
            acc += w * vc[kslot[j] * kvd + kh * 128u + li];
        }
        m = nm;
        workgroupBarrier();
    }
    o[t * qd + h * 128u + li] = acc / l;
}
"#;

/// Tiled attention for passes with many rows (prefill): one workgroup of 128 per (tile,
/// key chunk, query head), where a tile is up to 32 consecutive rows of one sequence
/// (built by `begin_pass`). Keys go through workgroup memory in blocks of 32 and serve
/// all rows of the tile, so each key/value is read once per tile instead of once per
/// row. Online softmax per row (4 lanes per row, joined with subgroup shuffles); f32
/// throughout. With one chunk the output is written directly; with `nch > 1` each chunk
/// of `ch` keys writes `ATTN_COMBINE`'s partial results. LDS rows are padded to 33 vec4.
pub const ATTN_TILE: &str = r#"
struct P { hq: u32, hkv: u32, window: u32, scale: f32, nch: u32, ch: u32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> part: array<vec4<f32>>; // [row][hkv][nch][G][32]
@group(0) @binding(2) var<storage, read_write> ml: array<vec2<f32>>;   // [row][hkv][nch][G]
@group(0) @binding(3) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> kc: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> vc: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> rmeta: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read> pages: array<u32>;
@group(0) @binding(8) var<storage, read> tiles: array<vec4<u32>>;

const BM: u32 = 32u;
const BN: u32 = 32u;
const LD: u32 = 33u;
var<workgroup> qs: array<vec4<f32>, 1056>;  // [BM][LD] queries, pre-scaled
var<workgroup> kv: array<vec4<f32>, 1056>;  // [BN][LD] keys, then values
var<workgroup> ss: array<f32, 1056>;        // [BM][33] scores, then probabilities
var<workgroup> rm: array<f32, 32>;          // running max per row
var<workgroup> rl: array<f32, 32>;          // running sum per row
var<workgroup> rc: array<f32, 32>;          // rescale of the accumulator for this block
var<workgroup> kslot: array<u32, 32>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let tile = tiles[wg.x / p.nch];
    let c = wg.x % p.nch;
    let r0 = tile.x;
    let nr = tile.y;
    let h = wg.y;
    let g = p.hq / p.hkv;
    let kh = h / g;
    let qd4 = p.hq * 32u;
    let kvd = p.hkv * 128u;
    let first = rmeta[r0];
    let pt = first.z;
    let pos0 = first.x;
    let last = pos0 + nr - 1u;
    var lo = 0u;
    if (p.window > 0u && pos0 + 1u > p.window) { lo = pos0 + 1u - p.window; }
    let kbeg = lo + c * p.ch;
    let kend = min(last, kbeg + p.ch - 1u);
    // Partial results of row r of the tile (nch > 1).
    let pbase = ((r0 * p.hkv + kh) * p.nch + c) * g + h % g;
    let pstride = p.hkv * p.nch * g;
    if (kbeg > last) {
        // A chunk past the tile's keys (uniform per workgroup).
        if (li < nr) { ml[pbase + li * pstride] = vec2<f32>(-1e30, 0.0); }
        return;
    }
    for (var i = li; i < BM * 32u; i += 128u) {
        let r = i / 32u;
        let cc = i % 32u;
        var v = vec4<f32>(0.0);
        if (r < nr) { v = q[(r0 + r) * qd4 + h * 32u + cc] * p.scale; }
        qs[r * LD + cc] = v;
    }
    if (li < BM) {
        rm[li] = -1e30;
        rl[li] = 0.0;
    }
    // Scores: rows 2*tr, 2*tr+1 and keys tc + 8*j. Softmax: row li/4, keys 8*(li%4)...
    // Output: rows 8*tp .. 8*tp+7, dims 4*td.
    let tc = li % 8u;
    let tr = li / 8u;
    let td = li % 32u;
    let tp = li / 32u;
    let sr = li / 4u;
    let sq = li % 4u;
    var acc: array<vec4<f32>, 8>;
    for (var k = 0u; k < 8u; k++) { acc[k] = vec4<f32>(0.0); }
    for (var base = kbeg; base <= kend; base += BN) {
        workgroupBarrier();
        if (li < BN) {
            let key = base + li;
            var sl = 0u;
            if (key <= kend) { sl = pages[pt + key / 128u] * 128u + key % 128u; }
            kslot[li] = sl;
        }
        workgroupBarrier();
        for (var i = li; i < BN * 32u; i += 128u) {
            let j = i / 32u;
            let cc = i % 32u;
            var v = vec4<f32>(0.0);
            if (base + j <= kend) { v = kc[(kslot[j] * kvd + kh * 128u) / 4u + cc]; }
            kv[j * LD + cc] = v;
        }
        workgroupBarrier();
        var sc: array<f32, 8>;
        for (var k = 0u; k < 8u; k++) { sc[k] = 0.0; }
        for (var cc = 0u; cc < 32u; cc++) {
            let q0 = qs[(2u * tr) * LD + cc];
            let q1 = qs[(2u * tr + 1u) * LD + cc];
            for (var j = 0u; j < 4u; j++) {
                let kk = kv[(tc + 8u * j) * LD + cc];
                sc[j] += dot(q0, kk);
                sc[4u + j] += dot(q1, kk);
            }
        }
        for (var a = 0u; a < 2u; a++) {
            let r = 2u * tr + a;
            let pr = pos0 + r;
            var lr = 0u;
            if (p.window > 0u && pr + 1u > p.window) { lr = pr + 1u - p.window; }
            for (var j = 0u; j < 4u; j++) {
                let key = base + tc + 8u * j;
                let ok = r < nr && key <= pr && key >= lr && key <= kend;
                ss[r * 33u + tc + 8u * j] = select(-1e30, sc[4u * a + j], ok);
            }
        }
        workgroupBarrier();
        var mx = -1e30;
        for (var j = 0u; j < 8u; j++) { mx = max(mx, ss[sr * 33u + 8u * sq + j]); }
        mx = max(mx, subgroupShuffleXor(mx, 1u));
        mx = max(mx, subgroupShuffleXor(mx, 2u));
        let mo = rm[sr];
        let mn = max(mo, mx);
        var l = 0.0;
        for (var j = 0u; j < 8u; j++) {
            let at = sr * 33u + 8u * sq + j;
            let sv = ss[at];
            let e = select(0.0, exp(sv - mn), sv > -1e29);
            ss[at] = e;
            l += e;
        }
        l += subgroupShuffleXor(l, 1u);
        l += subgroupShuffleXor(l, 2u);
        // All lanes of the row have read rm[sr] before it changes.
        workgroupBarrier();
        if (sq == 0u) {
            let corr = exp(mo - mn);
            rm[sr] = mn;
            rl[sr] = rl[sr] * corr + l;
            rc[sr] = corr;
        }
        for (var i = li; i < BN * 32u; i += 128u) {
            let j = i / 32u;
            let cc = i % 32u;
            var v = vec4<f32>(0.0);
            if (base + j <= kend) { v = vc[(kslot[j] * kvd + kh * 128u) / 4u + cc]; }
            kv[j * LD + cc] = v;
        }
        workgroupBarrier();
        for (var k = 0u; k < 8u; k++) { acc[k] *= rc[8u * tp + k]; }
        for (var j = 0u; j < BN; j++) {
            let v = kv[j * LD + td];
            for (var k = 0u; k < 8u; k++) { acc[k] += ss[(8u * tp + k) * 33u + j] * v; }
        }
    }
    for (var k = 0u; k < 8u; k++) {
        let r = 8u * tp + k;
        if (r < nr) {
            if (p.nch == 1u) {
                o[(r0 + r) * qd4 + h * 32u + td] = acc[k] / rl[r];
            } else {
                let pi = pbase + r * pstride;
                part[pi * 32u + td] = acc[k];
                if (td == 0u) { ml[pi] = vec2<f32>(rm[r], rl[r]); }
            }
        }
    }
}
"#;

/// `ATTN_TILE`, with `stage_queries` as written; without, the tile's queries are read
/// from the buffer at each block of keys instead of from `qs` (16.5 KiB of workgroup
/// memory less: 21.1 KiB, for devices with 32 KiB). The arithmetic is the same.
pub fn attn_tile(stage_queries: bool) -> String {
    if stage_queries {
        return ATTN_TILE.to_string();
    }
    let mut s = ATTN_TILE.to_string();
    let mut sub = |a: &str, b: &str| {
        assert_eq!(s.matches(a).count(), 1, "{a}");
        s = s.replace(a, b);
    };
    sub("var<workgroup> qs: array<vec4<f32>, 1056>;  // [BM][LD] queries, pre-scaled\n", "");
    sub(
        "    for (var i = li; i < BM * 32u; i += 128u) {
        let r = i / 32u;
        let cc = i % 32u;
        var v = vec4<f32>(0.0);
        if (r < nr) { v = q[(r0 + r) * qd4 + h * 32u + cc] * p.scale; }
        qs[r * LD + cc] = v;
    }
",
        "",
    );
    sub(
        "    var acc: array<vec4<f32>, 8>;",
        "    // The queries of this lane's two score rows (zero past the tile's rows).
    let qb0 = (r0 + min(2u * tr, nr - 1u)) * qd4 + h * 32u;
    let qb1 = (r0 + min(2u * tr + 1u, nr - 1u)) * qd4 + h * 32u;
    let qk0 = select(0.0, p.scale, 2u * tr < nr);
    let qk1 = select(0.0, p.scale, 2u * tr + 1u < nr);
    var acc: array<vec4<f32>, 8>;",
    );
    sub("            let q0 = qs[(2u * tr) * LD + cc];", "            let q0 = q[qb0 + cc] * qk0;");
    sub("            let q1 = qs[(2u * tr + 1u) * LD + cc];", "            let q1 = q[qb1 + cc] * qk1;");
    s
}

pub const SWIGLU: &str = r#"
struct P { inter: u32, total: u32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = gid.y * nw.x * 256u + gid.x;
    if (idx >= p.total) { return; }
    let t = idx / p.inter;
    let j = idx % p.inter;
    let g = x[t * 2u * p.inter + j];
    y[idx] = g / (1.0 + exp(-g)) * x[t * 2u * p.inter + p.inter + j];
}
"#;

/// `gelu(gate) * up` of rows `[gate | up]` (GELU with tanh's approximation).
pub const GELU_GLU: &str = r#"
struct P { inter: u32, total: u32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = gid.y * nw.x * 256u + gid.x;
    if (idx >= p.total) { return; }
    let t = idx / p.inter;
    let j = idx % p.inter;
    let g = x[t * 2u * p.inter + j];
    // (the argument within ±10, where tanh is ±1 in f32: Metal's fast math gives NaN for a
    // large one, HISTORY 8.94)
    let z = clamp(0.7978845608 * (g + 0.044715 * g * g * g), -10.0, 10.0);
    y[idx] = 0.5 * g * (1.0 + tanh(z)) * x[t * 2u * p.inter + p.inter + j];
}
"#;

/// `a = gelu(a) * pin[.., off..off + cols]` row by row (`pin`: rows of `pcols` values).
pub const GELU_MUL_COLS: &str = r#"
struct P { cols: u32, total: u32, pcols: u32, off: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<storage, read> pin: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = gid.y * nw.x * 256u + gid.x;
    if (idx >= p.total) { return; }
    let g = a[idx];
    let w = pin[(idx / p.cols) * p.pcols + p.off + idx % p.cols];
    // (the argument within ±10: see `GELU_GLU`)
    let z = clamp(0.7978845608 * (g + 0.044715 * g * g * g), -10.0, 10.0);
    a[idx] = 0.5 * g * (1.0 + tanh(z)) * w;
}
"#;

/// `x *= s`.
pub const SCALE: &str = r#"
struct P { total: u32, s: f32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = gid.y * nw.x * 256u + gid.x;
    if (idx >= p.total) { return; }
    x[idx] = x[idx] * p.s;
}
"#;

/// `a += b`, or with `period` > 0 (a bias) `a[i] += b[i % period]`.
pub const ADD: &str = r#"
struct P { total: u32, period: u32, _b: u32, _c: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = gid.y * nw.x * 256u + gid.x;
    if (idx < p.total) {
        var j = idx;
        if (p.period > 0u) { j = idx % p.period; }
        a[idx] += b[j];
    }
}
"#;

/// Fused residual step: `x += (o1 + w1) * norm(d)`, then `h = (o2 + w2) * norm(x)`.
/// One row per workgroup; each thread only re-reads the elements it wrote itself.
pub const ADD_NORM: &str = r#"
struct P { cols: u32, o1: f32, o2: f32, eps: f32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> h: array<f32>;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> d: array<f32>;
@group(0) @binding(3) var<storage, read> w1: array<f32>;
@group(0) @binding(4) var<storage, read> w2: array<f32>;
var<workgroup> red: array<f32, 256>;

fn sum256(li: u32, v: f32) -> f32 {
    red[li] = v;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wg.x * p.cols;
    var s = 0.0;
    for (var i = li; i < p.cols; i += 256u) { let v = d[base + i]; s += v * v; }
    let r1 = 1.0 / sqrt(sum256(li, s) / f32(p.cols) + p.eps);
    var s2 = 0.0;
    for (var i = li; i < p.cols; i += 256u) {
        let v = x[base + i] + (p.o1 + w1[i]) * (d[base + i] * r1);
        x[base + i] = v;
        s2 += v * v;
    }
    let r2 = 1.0 / sqrt(sum256(li, s2) / f32(p.cols) + p.eps);
    for (var i = li; i < p.cols; i += 256u) { h[base + i] = (p.o2 + w2[i]) * (x[base + i] * r2); }
}
"#;

/// `ADD_NORM` with subgroup sums (two barriers per sum instead of nine), all loads issued
/// first and the row kept in registers. A single row is pure latency (memory round trips
/// in a chain), so that is what this shortens. Needs subgroups and at most 4096 columns
/// (`ADD_NORM_SG_MAX_COLS`; wider rows are dispatched to `ADD_NORM`).
pub const ADD_NORM_SG: &str = r#"
struct P { cols: u32, o1: f32, o2: f32, eps: f32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> h: array<f32>;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> d: array<f32>;
@group(0) @binding(3) var<storage, read> w1: array<f32>;
@group(0) @binding(4) var<storage, read> w2: array<f32>;
var<workgroup> red: array<f32, 16>;

// Shuffles within 32 lanes, as the GEMVs: correct for 32- and 64-lane subgroups alike
// (`subgroupAdd` would sum 64 lanes on a wave64 dispatch).
fn sum256(li: u32, v: f32, slot: u32) -> f32 {
    var s = v;
    for (var o = 16u; o > 0u; o >>= 1u) { s += subgroupShuffleXor(s, o); }
    if (li % 32u == 0u) { red[slot * 8u + li / 32u] = s; }
    workgroupBarrier();
    return ((red[slot * 8u] + red[slot * 8u + 1u]) + (red[slot * 8u + 2u] + red[slot * 8u + 3u]))
         + ((red[slot * 8u + 4u] + red[slot * 8u + 5u]) + (red[slot * 8u + 6u] + red[slot * 8u + 7u]));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wg.x * p.cols;
    var dv: array<f32, 16>;
    var xv: array<f32, 16>;
    var a1: array<f32, 16>;
    var a2: array<f32, 16>;
    var s = 0.0;
    // All loads first: one memory round trip instead of three.
    for (var e = 0u; e < 16u; e++) {
        let i = li + 256u * e;
        if (i < p.cols) {
            dv[e] = d[base + i];
            xv[e] = x[base + i];
            a1[e] = p.o1 + w1[i];
            a2[e] = p.o2 + w2[i];
        }
    }
    for (var e = 0u; e < 16u; e++) { s += dv[e] * dv[e]; }
    let r1 = 1.0 / sqrt(sum256(li, s, 0u) / f32(p.cols) + p.eps);
    var s2 = 0.0;
    for (var e = 0u; e < 16u; e++) {
        let i = li + 256u * e;
        if (i < p.cols) {
            let v = xv[e] + a1[e] * (dv[e] * r1);
            xv[e] = v;
            x[base + i] = v;
            s2 += v * v;
        }
    }
    let r2 = 1.0 / sqrt(sum256(li, s2, 1u) / f32(p.cols) + p.eps);
    for (var e = 0u; e < 16u; e++) {
        let i = li + 256u * e;
        if (i < p.cols) { h[base + i] = a2[e] * (xv[e] * r2); }
    }
}
"#;

/// The sums of the row-in-registers norms below ([`ADD_NORM_SG`]'s): shuffles within 32
/// lanes, then the 8 groups' partial sums through `red` (slot `slot` of 8 floats).
const NORM_SUM: &str = r#"
fn sum256(li: u32, v: f32, slot: u32) -> f32 {
    var s = v;
    for (var o = 16u; o > 0u; o >>= 1u) { s += subgroupShuffleXor(s, o); }
    if (li % 32u == 0u) { red[slot * 8u + li / 32u] = s; }
    workgroupBarrier();
    return ((red[slot * 8u] + red[slot * 8u + 1u]) + (red[slot * 8u + 2u] + red[slot * 8u + 3u]))
         + ((red[slot * 8u + 4u] + red[slot * 8u + 5u]) + (red[slot * 8u + 6u] + red[slot * 8u + 7u]));
}
"#;

/// `y1 = rmsnorm(x, w1)`, `y2 = rmsnorm(x, w2)` (weights `1 + w`) with one sum, a row per
/// workgroup held in registers as [`ADD_NORM_SG`] (at most 4096 columns).
pub fn norm2() -> String {
    format!(
        "{}{NORM_SUM}{}",
        r#"
struct P { cols: u32, eps: f32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y1: array<f32>;
@group(0) @binding(1) var<storage, read_write> y2: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> w1: array<f32>;
@group(0) @binding(4) var<storage, read> w2: array<f32>;
var<workgroup> red: array<f32, 8>;
"#,
        r#"
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wg.x * p.cols;
    var xv: array<f32, 16>;
    var s = 0.0;
    for (var e = 0u; e < 16u; e++) {
        let i = li + 256u * e;
        if (i < p.cols) { xv[e] = x[base + i]; }
    }
    for (var e = 0u; e < 16u; e++) { s += xv[e] * xv[e]; }
    let r = 1.0 / sqrt(sum256(li, s, 0u) / f32(p.cols) + p.eps);
    for (var e = 0u; e < 16u; e++) {
        let i = li + 256u * e;
        if (i < p.cols) {
            y1[base + i] = (1.0 + w1[i]) * (xv[e] * r);
            y2[base + i] = (1.0 + w2[i]) * (xv[e] * r);
        }
    }
}
"#
    )
}

/// `x += d`, then `h = rmsnorm(x, w)` (weight `1 + w`), a row per workgroup held in registers
/// as [`ADD_NORM_SG`] (at most 4096 columns).
pub fn add_then_norm() -> String {
    format!(
        "{}{NORM_SUM}{}",
        r#"
struct P { cols: u32, eps: f32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> h: array<f32>;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> d: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
var<workgroup> red: array<f32, 8>;
"#,
        r#"
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wg.x * p.cols;
    var xv: array<f32, 16>;
    var s = 0.0;
    for (var e = 0u; e < 16u; e++) {
        let i = li + 256u * e;
        if (i < p.cols) {
            let v = x[base + i] + d[base + i];
            xv[e] = v;
            x[base + i] = v;
        }
    }
    for (var e = 0u; e < 16u; e++) { s += xv[e] * xv[e]; }
    let r = 1.0 / sqrt(sum256(li, s, 0u) / f32(p.cols) + p.eps);
    for (var e = 0u; e < 16u; e++) {
        let i = li + 256u * e;
        if (i < p.cols) { h[base + i] = (1.0 + w[i]) * (xv[e] * r); }
    }
}
"#
    )
}

/// The end of a Gemma 4 layer: `x = (x + rmsnorm(rmsnorm(m, wm) + rmsnorm(e, we), wp)) * scale`
/// and, with `next`, `n = rmsnorm(x, wn)` (the next layer's input; weights `1 + w`). A row per
/// workgroup held in registers as [`ADD_NORM_SG`] (at most 4096 columns).
pub fn gemma_tail() -> String {
    format!(
        "{}{NORM_SUM}{}",
        r#"
struct P { cols: u32, eps: f32, scale: f32, next: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> n: array<f32>;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> m: array<f32>;
@group(0) @binding(3) var<storage, read> ev: array<f32>;
@group(0) @binding(4) var<storage, read> wm: array<f32>;
@group(0) @binding(5) var<storage, read> we: array<f32>;
@group(0) @binding(6) var<storage, read> wp: array<f32>;
@group(0) @binding(7) var<storage, read> wn: array<f32>;
var<workgroup> red: array<f32, 32>;
"#,
        r#"
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wg.x * p.cols;
    var mv: array<f32, 16>;
    var e2: array<f32, 16>;
    var xv: array<f32, 16>;
    for (var e = 0u; e < 16u; e++) {
        let i = li + 256u * e;
        if (i < p.cols) {
            mv[e] = m[base + i];
            e2[e] = ev[base + i];
            xv[e] = x[base + i];
        }
    }
    var sm = 0.0;
    var se = 0.0;
    for (var e = 0u; e < 16u; e++) { sm += mv[e] * mv[e]; se += e2[e] * e2[e]; }
    let rm = 1.0 / sqrt(sum256(li, sm, 0u) / f32(p.cols) + p.eps);
    let re = 1.0 / sqrt(sum256(li, se, 1u) / f32(p.cols) + p.eps);
    var st = 0.0;
    for (var e = 0u; e < 16u; e++) {
        let i = li + 256u * e;
        if (i < p.cols) {
            let t = (1.0 + wm[i]) * (mv[e] * rm) + (1.0 + we[i]) * (e2[e] * re);
            mv[e] = t;
            st += t * t;
        }
    }
    let rt = 1.0 / sqrt(sum256(li, st, 2u) / f32(p.cols) + p.eps);
    var sx = 0.0;
    for (var e = 0u; e < 16u; e++) {
        let i = li + 256u * e;
        if (i < p.cols) {
            let v = (xv[e] + (1.0 + wp[i]) * (mv[e] * rt)) * p.scale;
            xv[e] = v;
            x[base + i] = v;
            sx += v * v;
        }
    }
    if (p.next == 1u) {
        let rn = 1.0 / sqrt(sum256(li, sx, 3u) / f32(p.cols) + p.eps);
        for (var e = 0u; e < 16u; e++) {
            let i = li + 256u * e;
            if (i < p.cols) { n[base + i] = (1.0 + wn[i]) * (xv[e] * rn); }
        }
    }
}
"#
    )
}

/// Decode-time (T=1) gate/up projection fused with SwiGLU. A workgroup computes 4 outputs:
/// lane groups 0-3 the gate rows `u`, groups 4-7 the matching up rows `n + u`
/// (`p.n` is the intermediate size), then `y[u] = silu(gate) * up`.
pub const GEMV_GLU: &str = r#"
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let group = wg.y * nw.x + wg.x;
    let g = li / 32u;
    let lane = li % 32u;
    let u = group * 4u + (g % 4u);
    let row = select(u, p.n + u, g >= 4u);
    let k4 = p.k / 4u;
    let k16 = p.k / 16u;
    var acc = 0.0;
    if (u < p.n) {
        for (var j = lane; j < k16; j += 32u) {
            let xb = 4u * j;
            acc += wdot16(row, j, x[xb], x[xb + 1u], x[xb + 2u], x[xb + 3u]);
        }
    }
    red[li] = acc;
    workgroupBarrier();
    for (var s = 16u; s > 0u; s >>= 1u) {
        if (lane < s) { red[li] += red[li + s]; }
        workgroupBarrier();
    }
    if (li < 4u && group * 4u + li < p.n) {
        let gt = red[li * 32u];
        let up = red[(li + 4u) * 32u];
        y[group * 4u + li] = gt / (1.0 + exp(-gt)) * up;
    }
}
"#;

/// Argmax, stage 1: each workgroup scans one slice of one row and writes
/// (max bits, index of the max, sum of exp(v - max) bits, 0).
pub const ARGMAX1: &str = r#"
struct P { n: u32, slice: u32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> part: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
var<workgroup> bs: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let row = wg.y;
    let lo = wg.x * p.slice;
    let hi = min(lo + p.slice, p.n);
    var best = -3.0e38;
    var idx = 0xffffffffu;
    var sum = 0.0;
    for (var i = lo + li; i < hi; i += 256u) {
        let v = x[row * p.n + i];
        if (v > best) { sum = sum * exp(best - v) + 1.0; best = v; idx = i; } else { sum += exp(v - best); }
    }
    bv[li] = best;
    bi[li] = idx;
    bs[li] = sum;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
        if (li < st) {
            let ov = bv[li + st];
            let oi = bi[li + st];
            let os = bs[li + st];
            let mv = max(bv[li], ov);
            bs[li] = bs[li] * exp(bv[li] - mv) + os * exp(ov - mv);
            if (ov > bv[li] || (ov == bv[li] && oi < bi[li])) { bv[li] = ov; bi[li] = oi; }
        }
        workgroupBarrier();
    }
    if (li == 0u) { part[row * nw.x + wg.x] = vec4<u32>(bitcast<u32>(bv[0]), bi[0], bitcast<u32>(bs[0]), 0u); }
}
"#;

/// Argmax, stage 2: one workgroup per row reduces the per-slice results and writes
/// (index, bits of the softmax probability of that index).
pub const ARGMAX2: &str = r#"
struct P { slices: u32, _a: u32, _b: u32, _c: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@group(0) @binding(1) var<storage, read> part: array<vec4<u32>>;
var<workgroup> bv: array<f32, 64>;
var<workgroup> bi: array<u32, 64>;
var<workgroup> bs: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    var best = -3.0e38;
    var idx = 0xffffffffu;
    var sum = 0.0;
    if (li < p.slices) {
        let e = part[wg.x * p.slices + li];
        best = bitcast<f32>(e.x);
        idx = e.y;
        sum = bitcast<f32>(e.z);
    }
    bv[li] = best;
    bi[li] = idx;
    bs[li] = sum;
    workgroupBarrier();
    for (var st = 32u; st > 0u; st >>= 1u) {
        if (li < st) {
            let ov = bv[li + st];
            let oi = bi[li + st];
            let os = bs[li + st];
            let mv = max(bv[li], ov);
            bs[li] = bs[li] * exp(bv[li] - mv) + os * exp(ov - mv);
            if (ov > bv[li] || (ov == bv[li] && oi < bi[li])) { bv[li] = ov; bi[li] = oi; }
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        out[2u * wg.x] = bi[0];
        out[2u * wg.x + 1u] = bitcast<u32>(1.0 / bs[0]);
    }
}
"#;

/// Prefill GEMM with a 64 (tokens) x 128 (outputs) tile and 4 x 8 outputs per thread,
/// K in steps of 16. Per k a thread reads 3 vec4 from workgroup memory for 32 FMAs
/// (the 64x64 kernel read 2 for 16, and was bound by workgroup-memory bandwidth).
/// f32 throughout; the fallback when cooperative matrices are unavailable (an f16 variant
/// of this kernel, and a dot-product layout, were slower on RADV and are gone).
pub const GEMM2: &str = r#"
var<workgroup> xs: array<vec4<f32>, 256>; // [16 k][16 groups of 4 tokens]
var<workgroup> ws: array<vec4<f32>, 512>; // [16 k][32 groups of 4 outputs]

// Values `4i..4i+4` of token row `t` and weight row `n` (zero past the end).
fn xrow(t: u32, i: u32) -> vec4<f32> {
    return select(vec4<f32>(0.0), x[min(t, p.t - 1u) * (p.k / 4u) + i], t < p.t);
}
fn wrow(n: u32, i: u32) -> vec4<f32> {
    return select(vec4<f32>(0.0), load4(min(n, p.n - 1u), i), n < p.n);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n0 = wg.x * 128u;
    let t0 = wg.y * 64u;
    let tx = li % 16u;
    let ty = li / 16u;
    let k4 = p.k / 4u;
    var acc: array<vec4<f32>, 8>; // [4 tokens][2 halves]
    for (var i = 0u; i < 8u; i++) { acc[i] = vec4<f32>(0.0); }
    for (var kb = 0u; kb < p.k; kb += 16u) {
        // Staging: a lane takes 4 k of 4 tokens (lanes 0-63) or of 4 outputs (64-191)
        // and stores them transposed, a whole vector per k. (Metal loses concurrent
        // stores to different components of one workgroup vector.)
        if (li < 64u) {
            let c = li % 4u;
            let g = li / 4u;
            let i = kb / 4u + c;
            let v0 = xrow(t0 + g * 4u, i);
            let v1 = xrow(t0 + g * 4u + 1u, i);
            let v2 = xrow(t0 + g * 4u + 2u, i);
            let v3 = xrow(t0 + g * 4u + 3u, i);
            xs[(c * 4u) * 16u + g] = vec4<f32>(v0.x, v1.x, v2.x, v3.x);
            xs[(c * 4u + 1u) * 16u + g] = vec4<f32>(v0.y, v1.y, v2.y, v3.y);
            xs[(c * 4u + 2u) * 16u + g] = vec4<f32>(v0.z, v1.z, v2.z, v3.z);
            xs[(c * 4u + 3u) * 16u + g] = vec4<f32>(v0.w, v1.w, v2.w, v3.w);
        } else if (li < 192u) {
            let c = (li - 64u) % 4u;
            let g = (li - 64u) / 4u;
            let i = kb / 4u + c;
            let w0 = wrow(n0 + g * 4u, i);
            let w1 = wrow(n0 + g * 4u + 1u, i);
            let w2 = wrow(n0 + g * 4u + 2u, i);
            let w3 = wrow(n0 + g * 4u + 3u, i);
            ws[(c * 4u) * 32u + g] = vec4<f32>(w0.x, w1.x, w2.x, w3.x);
            ws[(c * 4u + 1u) * 32u + g] = vec4<f32>(w0.y, w1.y, w2.y, w3.y);
            ws[(c * 4u + 2u) * 32u + g] = vec4<f32>(w0.z, w1.z, w2.z, w3.z);
            ws[(c * 4u + 3u) * 32u + g] = vec4<f32>(w0.w, w1.w, w2.w, w3.w);
        }
        workgroupBarrier();
        // Accumulating each 16-step slice separately and then adding it is measurably
        // faster on RADV than updating `acc` in place (285 vs 188 tok/s at 512 tokens).
        var part: array<vec4<f32>, 8>;
        for (var i = 0u; i < 8u; i++) { part[i] = vec4<f32>(0.0); }
        for (var kk = 0u; kk < 16u; kk++) {
            let a = xs[kk * 16u + ty];
            let b0 = ws[kk * 32u + tx];
            let b1 = ws[kk * 32u + 16u + tx];
            for (var i = 0u; i < 4u; i++) {
                part[i * 2u] = fma(vec4<f32>(a[i]), b0, part[i * 2u]);
                part[i * 2u + 1u] = fma(vec4<f32>(a[i]), b1, part[i * 2u + 1u]);
            }
        }
        for (var i = 0u; i < 8u; i++) { acc[i] += part[i]; }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i++) {
        let t = t0 + ty * 4u + i;
        if (t < p.t) {
            for (var h = 0u; h < 2u; h++) {
                for (var j = 0u; j < 4u; j++) {
                    let n = n0 + h * 64u + tx * 4u + j;
                    if (n < p.n) { y[t * p.n + n] = acc[i * 2u + h][j]; }
                }
            }
        }
    }
}
"#;

/// Prefill GEMM on the matrix cores (`VK_KHR_cooperative_matrix`, WMMA on RDNA3):
/// f16 operands, f32 accumulation. A workgroup of 128 invocations computes 64 tokens x 64
/// outputs: it stages the 64x32 activation slice and the 64x32 weight slice (dequantized)
/// as f16, and each subgroup multiplies 16-wide output stripes with four 16x16
/// accumulators (64 tokens). With 4 subgroups (wave32) each takes one stripe, with 2
/// (wave64) two. Cooperative ops need uniform control flow, so the subgroup count is
/// broadcast through workgroup memory. Needs N % 64 == 0; `y` needs room for the token
/// count rounded up to 64 rows.
pub const GEMM_COOP: &str = r#"
var<workgroup> xs: array<f16, 2048>;  // [64 tokens][32 k], row-major
var<workgroup> wsm: array<f16, 2048>; // [64 outputs][32 k]
var<workgroup> nsub: u32;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(subgroup_id) sg: u32, @builtin(num_subgroups) ns: u32) {
    if (li == 0u) { nsub = ns; }
    let two = workgroupUniformLoad(&nsub) == 2u;
    let n0 = wg.x * 64u;
    let t0 = wg.y * 64u;
    let k4 = p.k / 4u;
    let s0 = sg;       // first stripe of this subgroup within the tile
    let s1 = sg + 2u;  // second stripe (only with two subgroups)
    var c0 = coop_mat16x16<f32, C>();
    var c1 = coop_mat16x16<f32, C>();
    var c2 = coop_mat16x16<f32, C>();
    var c3 = coop_mat16x16<f32, C>();
    var d0 = coop_mat16x16<f32, C>();
    var d1 = coop_mat16x16<f32, C>();
    var d2 = coop_mat16x16<f32, C>();
    var d3 = coop_mat16x16<f32, C>();
    for (var kb = 0u; kb < p.k; kb += 32u) {
        for (var r = 0u; r < 4u; r++) {
            let idx = li + 128u * r; // vec4 index in a 64 x 8 slice
            let row = idx / 8u;
            let c = idx % 8u;
            var v = vec4<f32>(0.0);
            if (t0 + row < p.t) { v = x[(t0 + row) * k4 + kb / 4u + c]; }
            let w = load4(n0 + row, kb / 4u + c);
            let o = row * 32u + c * 4u;
            xs[o] = f16(v.x);
            xs[o + 1u] = f16(v.y);
            xs[o + 2u] = f16(v.z);
            xs[o + 3u] = f16(v.w);
            wsm[o] = f16(w.x);
            wsm[o + 1u] = f16(w.y);
            wsm[o + 2u] = f16(w.z);
            wsm[o + 3u] = f16(w.w);
        }
        workgroupBarrier();
        for (var kk = 0u; kk < 32u; kk += 16u) {
            // Indices are bound to `let`s: naga 30 does not emit index expressions written
            // inline in cooperative load/store pointers.
            let i0 = kk;
            let i1 = 512u + kk;
            let i2 = 1024u + kk;
            let i3 = 1536u + kk;
            let ib = s0 * 512u + kk;
            let ib2 = s1 * 512u + kk;
            let a0 = coopLoadT<coop_mat16x16<f16, A>>(&xs[i0], 32u);
            let a1 = coopLoadT<coop_mat16x16<f16, A>>(&xs[i1], 32u);
            let a2 = coopLoadT<coop_mat16x16<f16, A>>(&xs[i2], 32u);
            let a3 = coopLoadT<coop_mat16x16<f16, A>>(&xs[i3], 32u);
            // B[k][n] = W[n][k]: column-major with stride 32.
            let b = coopLoad<coop_mat16x16<f16, B>>(&wsm[ib], 32u);
            c0 = coopMultiplyAdd(a0, b, c0);
            c1 = coopMultiplyAdd(a1, b, c1);
            c2 = coopMultiplyAdd(a2, b, c2);
            c3 = coopMultiplyAdd(a3, b, c3);
            if (two) {
                let b2 = coopLoad<coop_mat16x16<f16, B>>(&wsm[ib2], 32u);
                d0 = coopMultiplyAdd(a0, b2, d0);
                d1 = coopMultiplyAdd(a1, b2, d1);
                d2 = coopMultiplyAdd(a2, b2, d2);
                d3 = coopMultiplyAdd(a3, b2, d3);
            }
        }
        workgroupBarrier();
    }
    // naga 30 does not emit the loads of a `var` or of `p.n` used directly as
    // coopStore arguments ("Expression is not cached"), so bind them to `let`s first.
    let ldy = p.n;
    let col0 = n0 + s0 * 16u;
    let col1 = n0 + s1 * 16u;
    let o0 = t0 * ldy + col0;
    let o1 = (t0 + 16u) * ldy + col0;
    let o2 = (t0 + 32u) * ldy + col0;
    let o3 = (t0 + 48u) * ldy + col0;
    let q0 = t0 * ldy + col1;
    let q1 = (t0 + 16u) * ldy + col1;
    let q2 = (t0 + 32u) * ldy + col1;
    let q3 = (t0 + 48u) * ldy + col1;
    let r0 = c0;
    let r1 = c1;
    let r2 = c2;
    let r3 = c3;
    let e0 = d0;
    let e1 = d1;
    let e2 = d2;
    let e3 = d3;
    coopStoreT(r0, &y[o0], ldy);
    coopStoreT(r1, &y[o1], ldy);
    coopStoreT(r2, &y[o2], ldy);
    coopStoreT(r3, &y[o3], ldy);
    if (two) {
        coopStoreT(e0, &y[q0], ldy);
        coopStoreT(e1, &y[q1], ldy);
        coopStoreT(e2, &y[q2], ldy);
        coopStoreT(e3, &y[q3], ldy);
    }
}
"#;

/// The `Coop` GEMM on 8x8x8 cooperative matrices in f32 (Metal's simdgroup matrices): a
/// workgroup of 4 subgroups computes 64 tokens x 64 outputs, each subgroup a 32 x 32
/// quarter in 4 x 4 accumulators. K goes through workgroup memory 32 at a time, in f32:
/// Apple GPUs multiply f32 matrices at the rate of f16 ones, so nothing is rounded.
/// Stores whole 64-token tiles (the output is padded) and needs N % 64 == 0.
///
/// The weights come through a format's decode loader (`W_*_16`, the decode layout of
/// the weights): a lane decodes 16 of them at once, as llama.cpp's `kernel_mul_mm` does,
/// rather than 4 at a time with a scale lookup each. They are stored k-major, so the
/// matrix B loads without a transpose (naga's column-major `coopLoad` is a transposed
/// `simdgroup_load`). M2, 2B Q4_K_M, 256-row pass: 809 -> 770 ms (16 at a time) -> 757
/// ms (no transpose). Padding the rows to 36 or 40 f32 was 12% slower; 8x8-blocked tiles,
/// 128-output tiles and reading the next step into registers early were no faster. (f16
/// tiles would take 757 -> 698 ms, rounding the activations to 11 bits.)
pub fn gemm_coop8() -> String {
    use std::fmt::Write;
    // Row stride of the staged activations, in f32.
    const LD: usize = 32;
    let mut s = format!(
        "var<workgroup> xs: array<f32, {sz}>;  // [64 tokens][32 k]
var<workgroup> wsm: array<f32, {sz}>; // [32 k][64 outputs]

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(subgroup_id) sg: u32) {{
    let n0 = wg.x * 64u;
    let t0 = wg.y * 64u;
    let k4 = p.k / 4u;
    let tm = (sg / 2u) * 32u;  // the subgroup's quarter: first token and output
    let tn = (sg % 2u) * 32u;
",
        sz = 64 * LD
    );
    let w = &mut s;
    for i in 0..4 {
        for j in 0..4 {
            writeln!(w, "    var c{i}{j} = coop_mat8x8<f32, C>();").unwrap();
        }
    }
    write!(
        w,
        "    for (var kb = 0u; kb < p.k; kb += 32u) {{
        for (var r = 0u; r < 4u; r++) {{
            let idx = li + 128u * r;  // vec4 of a 64 x 8 slice
            let row = idx / 8u;
            let c = idx % 8u;
            var v = vec4<f32>(0.0);
            if (t0 + row < p.t) {{ v = x[(t0 + row) * k4 + kb / 4u + c]; }}
            let o = row * {LD}u + c * 4u;
            xs[o] = v.x;
            xs[o + 1u] = v.y;
            xs[o + 2u] = v.z;
            xs[o + 3u] = v.w;
        }}
        {{
            // 16 weights of a row a lane
            let row = li / 2u;
            let h = li % 2u;
            let w = load16(n0 + row, kb / 16u + h);
            let o = (h * 16u) * 64u + row;
            for (var q = 0u; q < 4u; q++) {{
                wsm[o + (4u * q) * 64u] = w[q].x;
                wsm[o + (4u * q + 1u) * 64u] = w[q].y;
                wsm[o + (4u * q + 2u) * 64u] = w[q].z;
                wsm[o + (4u * q + 3u) * 64u] = w[q].w;
            }}
        }}
        workgroupBarrier();
        for (var kk = 0u; kk < 32u; kk += 8u) {{
"
    )
    .unwrap();
    // (indices bound to `let`s: naga does not emit them inline in cooperative pointers)
    for i in 0..4 {
        writeln!(w, "            let ia{i} = (tm + {}u) * {LD}u + kk;", 8 * i).unwrap();
        writeln!(w, "            let a{i} = coopLoadT<coop_mat8x8<f32, A>>(&xs[ia{i}], {LD}u);").unwrap();
    }
    for j in 0..4 {
        // B[k][n] = W[n][k]: row-major as staged.
        writeln!(w, "            let ib{j} = kk * 64u + tn + {}u;", 8 * j).unwrap();
        writeln!(w, "            let b{j} = coopLoadT<coop_mat8x8<f32, B>>(&wsm[ib{j}], 64u);").unwrap();
    }
    for i in 0..4 {
        for j in 0..4 {
            writeln!(w, "            c{i}{j} = coopMultiplyAdd(a{i}, b{j}, c{i}{j});").unwrap();
        }
    }
    writeln!(w, "        }}\n        workgroupBarrier();\n    }}\n    let ldy = p.n;").unwrap();
    // (`var`s and `p.n` bound to `let`s: naga does not emit them as coopStore arguments)
    for i in 0..4 {
        for j in 0..4 {
            writeln!(w, "    let o{i}{j} = (t0 + tm + {}u) * ldy + n0 + tn + {}u;", 8 * i, 8 * j).unwrap();
            writeln!(w, "    let r{i}{j} = c{i}{j};").unwrap();
            writeln!(w, "    coopStoreT(r{i}{j}, &y[o{i}{j}], ldy);").unwrap();
        }
    }
    s.push_str("}\n");
    s
}

/// Embedding gather from the bf16 table (two values per u32): one workgroup per row.
pub const EMBED: &str = r#"
struct P { h: u32, _a: u32, _b: u32, _c: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> table: array<u32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h2 = p.h / 2u;
    let src = ids[wg.x] * h2;
    let dst = wg.x * p.h;
    for (var i = li; i < h2; i += 256u) {
        let u = table[src + i];
        y[dst + 2u * i] = bitcast<f32>(u << 16u);
        y[dst + 2u * i + 1u] = bitcast<f32>(u & 0xffff0000u);
    }
}
"#;

/// The embedding table as the GGUF's Q4_K blocks, decoded a row at a time. `p.k` is the
/// row length (`p.h`), as the shared Q4_K weight access expects.
pub const EMBED_Q4K: &str = r#"
struct P { h: u32, k: u32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
{LOADER}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row = ids[wg.x];
    let dst = wg.x * p.h;
    for (var i = li; i < p.h / 4u; i += 256u) {
        let v = load4(row, i);
        y[dst + 4u * i] = v.x;
        y[dst + 4u * i + 1u] = v.y;
        y[dst + 4u * i + 2u] = v.z;
        y[dst + 4u * i + 3u] = v.w;
    }
}
"#;

/// Weight access for `[N, K]` Q4K matrices (GGUF Q4_K kept as is): 144-byte blocks of a
/// header and nibbles as in Q4, bound twice (`wq` for the nibbles, `wsc` for headers).
pub const W_Q4K: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Scale and min of 32-block `sub` of a row from its Q4_K header (the first 4 of the
// 36 u32 of a block: d and dmin as f16, then 12 bytes of packed 6-bit scales and
// mins), as ggml computes them. `wq` and `wsc` are the same buffer.
fn hbyte(m: u32, i: u32) -> u32 { return (wsc[m + 1u + i / 4u] >> (8u * (i % 4u))) & 255u; }
fn q4k_sm(row: u32, sub: u32) -> vec2<f32> {
    let m = (row * (p.k / 256u) + sub / 8u) * 36u;
    let dd = unpack2x16float(wsc[m]);
    let j = sub % 8u;
    let lo = j < 4u;
    let a = hbyte(m, select(j - 4u, j, lo));        // q[j] or q[j - 4]
    let b = hbyte(m, j + 4u);                        // q[j + 4]
    let c = hbyte(m, select(j, j, lo));              // q[j]
    let sc = select((b & 15u) | ((a >> 6u) << 4u), a & 63u, lo);
    let mn = select((b >> 4u) | ((c >> 6u) << 4u), b & 63u, lo);
    return vec2<f32>(dd.x * f32(sc), dd.y * f32(mn));
}
fn load4(row: u32, i: u32) -> vec4<f32> {
    let u = wq[(row * (p.k / 256u) + i / 64u) * 36u + 4u + (i % 64u) / 2u] >> (16u * (i & 1u));
    let sm = q4k_sm(row, i / 8u);
    return vec4<f32>(f32(u & 15u), f32((u >> 4u) & 15u), f32((u >> 8u) & 15u), f32((u >> 12u) & 15u)) * sm.x - sm.y;
}
"#;

pub const W_Q4K_16: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Scale and min of 32-block `sub` of a row from its Q4_K header (the first 4 of the
// 36 u32 of a block: d and dmin as f16, then 12 bytes of packed 6-bit scales and
// mins), as ggml computes them. `wq` and `wsc` are the same buffer.
fn hbyte(m: u32, i: u32) -> u32 { return (wsc[m + 1u + i / 4u] >> (8u * (i % 4u))) & 255u; }
fn q4k_sm(row: u32, sub: u32) -> vec2<f32> {
    let m = (row * (p.k / 256u) + sub / 8u) * 36u;
    let dd = unpack2x16float(wsc[m]);
    let j = sub % 8u;
    let lo = j < 4u;
    let a = hbyte(m, select(j - 4u, j, lo));        // q[j] or q[j - 4]
    let b = hbyte(m, j + 4u);                        // q[j + 4]
    let c = hbyte(m, select(j, j, lo));              // q[j]
    let sc = select((b & 15u) | ((a >> 6u) << 4u), a & 63u, lo);
    let mn = select((b >> 4u) | ((c >> 6u) << 4u), b & 63u, lo);
    return vec2<f32>(dd.x * f32(sc), dd.y * f32(mn));
}
fn unpack_q4k(u: u32, sm: vec2<f32>) -> array<vec4<f32>, 2> {
    let lo = vec4<f32>(f32(u & 15u), f32((u >> 4u) & 15u), f32((u >> 8u) & 15u), f32((u >> 12u) & 15u));
    let hi = vec4<f32>(f32((u >> 16u) & 15u), f32((u >> 20u) & 15u), f32((u >> 24u) & 15u), f32(u >> 28u));
    return array<vec4<f32>, 2>(lo * sm.x - sm.y, hi * sm.x - sm.y);
}
fn load16(row: u32, j: u32) -> array<vec4<f32>, 4> {
    let u = wq[(row * (p.k / 256u) + j / 16u) * 18u + 2u + j % 16u];
    let sm = q4k_sm(row, j / 2u);
    let a = unpack_q4k(u.x, sm);
    let c = unpack_q4k(u.y, sm);
    return array<vec4<f32>, 4>(a[0], a[1], c[0], c[1]);
}
fn wdot16(row: u32, j: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    let w = load16(row, j);
    return dot(w[0], x0) + dot(w[1], x1) + dot(w[2], x2) + dot(w[3], x3);
}
"#;

/// Helpers of IQ3_XXS (the kernels declare `wq` and `wsc` as `array<u32>`, and `p`, before them).
macro_rules! iq3_helpers {
    () => {
        r#"
// IQ3_XXS's grid (ggml's `iq3xxs_grid`): 4 values (bytes, 4..62) per entry.
const IQ3G = array<u32, 256>(
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
);
// `d` of block `blk` (f16, two to a u32).
fn iq3d(blk: u32) -> f32 {
    let v = unpack2x16float(wsc[blk / 2u]);
    return select(v.x, v.y, (blk & 1u) == 1u);
}
// The 8 signs of 7-bit sign index `s` (bit j: value j negated): ggml's `ksigns_iq2xs`, the
// bits and their parity.
fn iq3signs(s: u32) -> u32 { return s | ((countOneBits(s) & 1u) << 7u); }
// The 4 values in the bytes of `g` (never 0) as int8, negated where the low 4 bits of `s` say.
fn sgn4(g: u32, s: u32) -> u32 {
    let b = (s & 1u) | ((s & 2u) << 7u) | ((s & 4u) << 14u) | ((s & 8u) << 21u);
    return (g ^ (b * 255u)) + b;
}
// The scale of 32-block `sub` of a row (24 u32 of `wq` per 256 values: 16 of grid indices,
// then 8 of signs and scales).
fn iq3scale(row: u32, sub: u32) -> f32 {
    let blk = row * (p.k / 256u) + sub / 8u;
    let aux = wq[blk * 24u + 16u + sub % 8u];
    return iq3d(blk) * (0.5 + f32(aux >> 28u)) * 0.5;
}
fn i8x4(e: u32) -> vec4<f32> {
    let s = bitcast<i32>(e);
    return vec4<f32>(f32(extractBits(s, 0u, 8u)), f32(extractBits(s, 8u, 8u)), f32(extractBits(s, 16u, 8u)), f32(extractBits(s, 24u, 8u)));
}
"#
    };
}
pub(crate) use iq3_helpers;

/// The grid of [`iq3_helpers`] in workgroup memory (`g3`), for the integer kernels, which fill
/// it first ([`IQ3_TABLE_INIT`]).
macro_rules! iq3_table {
    () => {
        r#"
// The grid in workgroup memory, 4 copies interleaved (lane `l` reads copy `l % 4`, as `iq4t`;
// 9B decode 1, 4, 16 copies: 56.8, 55.1-58.0, 59.6-60.5 ms, HISTORY 8.28).
var<workgroup> iq3t: array<u32, 1024>;
var<private> tl3: u32;
fn g3(i: u32) -> u32 { return iq3t[i * 4u + tl3]; }
"#
    };
}
pub(crate) use iq3_table;

pub const IQ3_TABLE_INIT: &str = "tl3 = li % 4u; for (var e = li; e < 1024u; e += 256u) { iq3t[e] = IQ3G[e / 4u]; }";

/// Weight access for `[N, K]` IQ3X matrices (`layout::iq3x_from_iq3_xxs`).
pub const W_IQ3X: &str = concat!(
    r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
"#,
    iq3_helpers!(),
    r#"
// Values 4 i .. 4 i + 4 of a row.
fn load4(row: u32, i: u32) -> vec4<f32> {
    let blk = row * (p.k / 256u) + i / 64u;
    let g = i % 64u;
    let idx = (wq[blk * 24u + g / 4u] >> (8u * (g % 4u))) & 255u;
    let s = iq3signs((wq[blk * 24u + 16u + g / 8u] >> (7u * ((g % 8u) / 2u))) & 127u) >> (4u * (g & 1u));
    return i8x4(sgn4(IQ3G[idx], s)) * iq3scale(row, i / 8u);
}
"#
);

pub const W_IQ3X_16: &str = concat!(
    r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
"#,
    iq3_helpers!(),
    r#"
fn load4(row: u32, i: u32) -> vec4<f32> {
    let blk = row * (p.k / 256u) + i / 64u;
    let g = i % 64u;
    let idx = (wq[blk * 24u + g / 4u] >> (8u * (g % 4u))) & 255u;
    let s = iq3signs((wq[blk * 24u + 16u + g / 8u] >> (7u * ((g % 8u) / 2u))) & 127u) >> (4u * (g & 1u));
    return i8x4(sgn4(IQ3G[idx], s)) * iq3scale(row, i / 8u);
}
fn load16(row: u32, j: u32) -> array<vec4<f32>, 4> {
    return array<vec4<f32>, 4>(load4(row, 4u * j), load4(row, 4u * j + 1u), load4(row, 4u * j + 2u), load4(row, 4u * j + 3u));
}
fn wdot16(row: u32, j: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    let w = load16(row, j);
    return dot(w[0], x0) + dot(w[1], x1) + dot(w[2], x2) + dot(w[3], x3);
}
"#
);

/// [`W_IQ3X`]'s declarations with the grid in workgroup memory, for the integer GEMM.
pub const W_IQ3X_TABLE: &str = concat!(
    r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
"#,
    iq3_helpers!(),
    iq3_table!()
);

/// Helpers of IQ3_S (the kernels declare `wq` and `wsc` as `array<u32>`, and `p`, before them).
macro_rules! iq3s_helpers {
    () => {
        r#"
// IQ3_S's grid (ggml's `iq3s_grid`): 4 values (bytes, 1..15) per entry.
const IQ3SG = array<u32, 512>(
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
);
fn i8x4(e: u32) -> vec4<f32> {
    let s = bitcast<i32>(e);
    return vec4<f32>(f32(extractBits(s, 0u, 8u)), f32(extractBits(s, 8u, 8u)), f32(extractBits(s, 16u, 8u)), f32(extractBits(s, 24u, 8u)));
}
// The 4 values in the bytes of `g` (never 0) as int8, negated where the low 4 bits of `s` say.
fn sgn4(g: u32, s: u32) -> u32 {
    let b = (s & 1u) | ((s & 2u) << 7u) | ((s & 4u) << 14u) | ((s & 8u) << 21u);
    return (g ^ (b * 255u)) + b;
}
// `d` of block `blk` (f16, two to a u32).
fn iqd(blk: u32) -> f32 {
    let v = unpack2x16float(wsc[blk / 2u]);
    return select(v.x, v.y, (blk & 1u) == 1u);
}
// 27 u32 of `wq` per 256 values: 16 of grid indices (low 8 bits), 2 of their ninth bits, 8 of
// signs (a bit per value), 1 of 4-bit scales.
fn iq3sscale(row: u32, sub: u32) -> f32 {
    let blk = row * (p.k / 256u) + sub / 8u;
    let nib = (wq[blk * 27u + 26u] >> (4u * (sub % 8u))) & 15u;
    return iqd(blk) * f32(1u + 2u * nib);
}
// Grid indices `2 l` and `2 l + 1` of 32-block `ib` of block `blk` (two bytes of `qw`, ninth
// bits from `qh`, the block's byte of them).
fn iq3sidx(qw: u32, qh: u32, l: u32) -> vec2<u32> {
    return vec2<u32>((qw & 255u) | (((qh >> (2u * l)) & 1u) << 8u), ((qw >> 8u) & 255u) | (((qh >> (2u * l + 1u)) & 1u) << 8u));
}
"#
    };
}
pub(crate) use iq3s_helpers;

/// The grid of [`iq3s_helpers`] in workgroup memory, for the integer kernels, which fill it
/// first ([`IQ3S_TABLE_INIT`]).
macro_rules! iq3s_table {
    () => {
        r#"
// The grid in workgroup memory.
var<workgroup> iq3st: array<u32, 512>;
fn g3s(i: u32) -> u32 { return iq3st[i]; }
"#
    };
}
pub(crate) use iq3s_table;

pub const IQ3S_TABLE_INIT: &str = "for (var e = li; e < 512u; e += 256u) { iq3st[e] = IQ3SG[e]; }";

pub const W_IQ3S: &str = concat!(
    r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
"#,
    iq3s_helpers!(),
    r#"
fn load4(row: u32, i: u32) -> vec4<f32> {
    let blk = row * (p.k / 256u) + i / 64u;
    let g = i % 64u;
    let base = blk * 27u;
    let ib = g / 8u;
    let qsb = (wq[base + g / 4u] >> (8u * (g % 4u))) & 255u;
    let qh = (wq[base + 16u + ib / 4u] >> (8u * (ib % 4u))) & 255u;
    let idx = qsb | (((qh >> (g % 8u)) & 1u) << 8u);
    let s = ((wq[base + 18u + ib] >> (8u * ((g % 8u) / 2u))) & 255u) >> (4u * (g & 1u));
    return i8x4(sgn4(IQ3SG[idx], s)) * iq3sscale(row, i / 8u);
}
"#
);

pub const W_IQ3S_16: &str = concat!(
    r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
"#,
    iq3s_helpers!(),
    r#"
fn load4(row: u32, i: u32) -> vec4<f32> {
    let blk = row * (p.k / 256u) + i / 64u;
    let g = i % 64u;
    let base = blk * 27u;
    let ib = g / 8u;
    let qsb = (wq[base + g / 4u] >> (8u * (g % 4u))) & 255u;
    let qh = (wq[base + 16u + ib / 4u] >> (8u * (ib % 4u))) & 255u;
    let idx = qsb | (((qh >> (g % 8u)) & 1u) << 8u);
    let s = ((wq[base + 18u + ib] >> (8u * ((g % 8u) / 2u))) & 255u) >> (4u * (g & 1u));
    return i8x4(sgn4(IQ3SG[idx], s)) * iq3sscale(row, i / 8u);
}
fn load16(row: u32, j: u32) -> array<vec4<f32>, 4> {
    return array<vec4<f32>, 4>(load4(row, 4u * j), load4(row, 4u * j + 1u), load4(row, 4u * j + 2u), load4(row, 4u * j + 3u));
}
fn wdot16(row: u32, j: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    let w = load16(row, j);
    return dot(w[0], x0) + dot(w[1], x1) + dot(w[2], x2) + dot(w[3], x3);
}
"#
);

/// [`W_IQ3S`]'s declarations with the grid in workgroup memory, for the integer GEMM.
pub const W_IQ3S_TABLE: &str = concat!(
    r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
"#,
    iq3s_helpers!(),
    iq3s_table!()
);

/// Helpers of IQ2_S (the kernels declare `wq` and `wsc` as `array<u32>`, and `p`, before them).
macro_rules! iq2s_helpers {
    () => {
        r#"
// IQ2_S's grid (ggml's `iq2s_grid`): 8 values (bytes, 8, 25 or 43) per entry, as two u32.
const IQ2SG = array<u32, 2048>(
    0x8080808u, 0x8080808u, 0x808082bu, 0x8080808u, 0x8081919u, 0x8080808u, 0x8082b08u, 0x8080808u,
    0x8082b2bu, 0x8080808u, 0x8190819u, 0x8080808u, 0x8191908u, 0x8080808u, 0x819192bu, 0x8080808u,
    0x8192b19u, 0x8080808u, 0x82b0808u, 0x8080808u, 0x82b082bu, 0x8080808u, 0x82b1919u, 0x8080808u,
    0x82b2b08u, 0x8080808u, 0x19080819u, 0x8080808u, 0x19081908u, 0x8080808u, 0x1908192bu, 0x8080808u,
    0x19082b19u, 0x8080808u, 0x19190808u, 0x8080808u, 0x1919082bu, 0x8080808u, 0x19191919u, 0x8080808u,
    0x19192b08u, 0x8080808u, 0x192b0819u, 0x8080808u, 0x192b1908u, 0x8080808u, 0x192b192bu, 0x8080808u,
    0x192b2b19u, 0x8080808u, 0x2b080808u, 0x8080808u, 0x2b08082bu, 0x8080808u, 0x2b081919u, 0x8080808u,
    0x2b082b08u, 0x8080808u, 0x2b190819u, 0x8080808u, 0x2b191908u, 0x8080808u, 0x2b2b0808u, 0x8080808u,
    0x2b2b1919u, 0x8080808u, 0x2b2b2b2bu, 0x8080808u, 0x8080819u, 0x8080819u, 0x8081908u, 0x8080819u,
    0x808192bu, 0x8080819u, 0x8082b19u, 0x8080819u, 0x8190808u, 0x8080819u, 0x819082bu, 0x8080819u,
    0x8191919u, 0x8080819u, 0x8192b08u, 0x8080819u, 0x82b0819u, 0x8080819u, 0x82b1908u, 0x8080819u,
    0x19080808u, 0x8080819u, 0x1908082bu, 0x8080819u, 0x19081919u, 0x8080819u, 0x19082b08u, 0x8080819u,
    0x19190819u, 0x8080819u, 0x19191908u, 0x8080819u, 0x1919192bu, 0x8080819u, 0x19192b19u, 0x8080819u,
    0x192b0808u, 0x8080819u, 0x192b1919u, 0x8080819u, 0x192b2b08u, 0x8080819u, 0x2b080819u, 0x8080819u,
    0x2b081908u, 0x8080819u, 0x2b190808u, 0x8080819u, 0x2b19082bu, 0x8080819u, 0x2b191919u, 0x8080819u,
    0x2b2b0819u, 0x8080819u, 0x2b2b1908u, 0x8080819u, 0x8080808u, 0x808082bu, 0x808082bu, 0x808082bu,
    0x8081919u, 0x808082bu, 0x8082b08u, 0x808082bu, 0x8190819u, 0x808082bu, 0x8191908u, 0x808082bu,
    0x82b0808u, 0x808082bu, 0x82b2b2bu, 0x808082bu, 0x19080819u, 0x808082bu, 0x19081908u, 0x808082bu,
    0x1908192bu, 0x808082bu, 0x19082b19u, 0x808082bu, 0x19190808u, 0x808082bu, 0x19191919u, 0x808082bu,
    0x2b080808u, 0x808082bu, 0x2b081919u, 0x808082bu, 0x2b082b2bu, 0x808082bu, 0x2b191908u, 0x808082bu,
    0x2b2b082bu, 0x808082bu, 0x8080819u, 0x8081908u, 0x8081908u, 0x8081908u, 0x808192bu, 0x8081908u,
    0x8082b19u, 0x8081908u, 0x8190808u, 0x8081908u, 0x819082bu, 0x8081908u, 0x8191919u, 0x8081908u,
    0x8192b08u, 0x8081908u, 0x82b0819u, 0x8081908u, 0x82b1908u, 0x8081908u, 0x82b192bu, 0x8081908u,
    0x82b2b19u, 0x8081908u, 0x19080808u, 0x8081908u, 0x1908082bu, 0x8081908u, 0x19081919u, 0x8081908u,
    0x19082b08u, 0x8081908u, 0x19082b2bu, 0x8081908u, 0x19190819u, 0x8081908u, 0x19191908u, 0x8081908u,
    0x1919192bu, 0x8081908u, 0x19192b19u, 0x8081908u, 0x192b0808u, 0x8081908u, 0x192b082bu, 0x8081908u,
    0x192b1919u, 0x8081908u, 0x2b080819u, 0x8081908u, 0x2b081908u, 0x8081908u, 0x2b08192bu, 0x8081908u,
    0x2b082b19u, 0x8081908u, 0x2b190808u, 0x8081908u, 0x2b191919u, 0x8081908u, 0x2b192b08u, 0x8081908u,
    0x2b2b0819u, 0x8081908u, 0x2b2b1908u, 0x8081908u, 0x8080808u, 0x8081919u, 0x808082bu, 0x8081919u,
    0x8081919u, 0x8081919u, 0x8082b08u, 0x8081919u, 0x8082b2bu, 0x8081919u, 0x8190819u, 0x8081919u,
    0x8191908u, 0x8081919u, 0x819192bu, 0x8081919u, 0x8192b19u, 0x8081919u, 0x82b0808u, 0x8081919u,
    0x82b1919u, 0x8081919u, 0x82b2b08u, 0x8081919u, 0x19080819u, 0x8081919u, 0x19081908u, 0x8081919u,
    0x1908192bu, 0x8081919u, 0x19082b19u, 0x8081919u, 0x19190808u, 0x8081919u, 0x1919082bu, 0x8081919u,
    0x19191919u, 0x8081919u, 0x19192b08u, 0x8081919u, 0x192b0819u, 0x8081919u, 0x192b1908u, 0x8081919u,
    0x2b080808u, 0x8081919u, 0x2b08082bu, 0x8081919u, 0x2b081919u, 0x8081919u, 0x2b082b08u, 0x8081919u,
    0x2b190819u, 0x8081919u, 0x2b191908u, 0x8081919u, 0x2b2b0808u, 0x8081919u, 0x8080819u, 0x808192bu,
    0x8081908u, 0x808192bu, 0x808192bu, 0x808192bu, 0x8082b19u, 0x808192bu, 0x8190808u, 0x808192bu,
    0x8191919u, 0x808192bu, 0x19080808u, 0x808192bu, 0x19081919u, 0x808192bu, 0x19082b08u, 0x808192bu,
    0x19190819u, 0x808192bu, 0x19191908u, 0x808192bu, 0x192b0808u, 0x808192bu, 0x2b080819u, 0x808192bu,
    0x2b081908u, 0x808192bu, 0x2b190808u, 0x808192bu, 0x8080808u, 0x8082b08u, 0x808082bu, 0x8082b08u,
    0x8081919u, 0x8082b08u, 0x8082b08u, 0x8082b08u, 0x8190819u, 0x8082b08u, 0x8191908u, 0x8082b08u,
    0x819192bu, 0x8082b08u, 0x8192b19u, 0x8082b08u, 0x82b0808u, 0x8082b08u, 0x82b1919u, 0x8082b08u,
    0x82b2b2bu, 0x8082b08u, 0x19080819u, 0x8082b08u, 0x19081908u, 0x8082b08u, 0x1908192bu, 0x8082b08u,
    0x19082b19u, 0x8082b08u, 0x19190808u, 0x8082b08u, 0x1919082bu, 0x8082b08u, 0x19191919u, 0x8082b08u,
    0x19192b08u, 0x8082b08u, 0x192b0819u, 0x8082b08u, 0x192b1908u, 0x8082b08u, 0x2b080808u, 0x8082b08u,
    0x2b081919u, 0x8082b08u, 0x2b191908u, 0x8082b08u, 0x2b2b2b2bu, 0x8082b08u, 0x8080819u, 0x8082b19u,
    0x8081908u, 0x8082b19u, 0x8190808u, 0x8082b19u, 0x819082bu, 0x8082b19u, 0x8191919u, 0x8082b19u,
    0x8192b08u, 0x8082b19u, 0x82b0819u, 0x8082b19u, 0x19080808u, 0x8082b19u, 0x19081919u, 0x8082b19u,
    0x19082b08u, 0x8082b19u, 0x19190819u, 0x8082b19u, 0x19191908u, 0x8082b19u, 0x192b0808u, 0x8082b19u,
    0x2b080819u, 0x8082b19u, 0x2b190808u, 0x8082b19u, 0x8080808u, 0x8082b2bu, 0x8190819u, 0x8082b2bu,
    0x8191908u, 0x8082b2bu, 0x82b082bu, 0x8082b2bu, 0x82b2b08u, 0x8082b2bu, 0x82b2b2bu, 0x8082b2bu,
    0x19190808u, 0x8082b2bu, 0x2b192b19u, 0x8082b2bu, 0x8080819u, 0x8190808u, 0x8081908u, 0x8190808u,
    0x808192bu, 0x8190808u, 0x8082b19u, 0x8190808u, 0x8190808u, 0x8190808u, 0x819082bu, 0x8190808u,
    0x8191919u, 0x8190808u, 0x8192b08u, 0x8190808u, 0x82b0819u, 0x8190808u, 0x82b1908u, 0x8190808u,
    0x82b192bu, 0x8190808u, 0x19080808u, 0x8190808u, 0x1908082bu, 0x8190808u, 0x19081919u, 0x8190808u,
    0x19082b08u, 0x8190808u, 0x19190819u, 0x8190808u, 0x19191908u, 0x8190808u, 0x1919192bu, 0x8190808u,
    0x19192b19u, 0x8190808u, 0x192b0808u, 0x8190808u, 0x192b082bu, 0x8190808u, 0x192b1919u, 0x8190808u,
    0x192b2b08u, 0x8190808u, 0x2b080819u, 0x8190808u, 0x2b081908u, 0x8190808u, 0x2b08192bu, 0x8190808u,
    0x2b190808u, 0x8190808u, 0x2b191919u, 0x8190808u, 0x2b192b08u, 0x8190808u, 0x2b2b0819u, 0x8190808u,
    0x2b2b1908u, 0x8190808u, 0x8080808u, 0x8190819u, 0x808082bu, 0x8190819u, 0x8081919u, 0x8190819u,
    0x8082b08u, 0x8190819u, 0x8082b2bu, 0x8190819u, 0x8190819u, 0x8190819u, 0x8191908u, 0x8190819u,
    0x819192bu, 0x8190819u, 0x8192b19u, 0x8190819u, 0x82b0808u, 0x8190819u, 0x82b082bu, 0x8190819u,
    0x82b1919u, 0x8190819u, 0x82b2b08u, 0x8190819u, 0x19080819u, 0x8190819u, 0x19081908u, 0x8190819u,
    0x1908192bu, 0x8190819u, 0x19082b19u, 0x8190819u, 0x19190808u, 0x8190819u, 0x1919082bu, 0x8190819u,
    0x19191919u, 0x8190819u, 0x19192b08u, 0x8190819u, 0x192b0819u, 0x8190819u, 0x192b1908u, 0x8190819u,
    0x2b080808u, 0x8190819u, 0x2b08082bu, 0x8190819u, 0x2b081919u, 0x8190819u, 0x2b082b08u, 0x8190819u,
    0x2b190819u, 0x8190819u, 0x2b191908u, 0x8190819u, 0x8080819u, 0x819082bu, 0x8081908u, 0x819082bu,
    0x8082b19u, 0x819082bu, 0x8190808u, 0x819082bu, 0x8191919u, 0x819082bu, 0x82b0819u, 0x819082bu,
    0x82b1908u, 0x819082bu, 0x19080808u, 0x819082bu, 0x19081919u, 0x819082bu, 0x19190819u, 0x819082bu,
    0x19191908u, 0x819082bu, 0x2b080819u, 0x819082bu, 0x2b081908u, 0x819082bu, 0x2b190808u, 0x819082bu,
    0x8080808u, 0x8191908u, 0x808082bu, 0x8191908u, 0x8081919u, 0x8191908u, 0x8082b08u, 0x8191908u,
    0x8190819u, 0x8191908u, 0x8191908u, 0x8191908u, 0x819192bu, 0x8191908u, 0x8192b19u, 0x8191908u,
    0x82b0808u, 0x8191908u, 0x82b1919u, 0x8191908u, 0x82b2b08u, 0x8191908u, 0x19080819u, 0x8191908u,
    0x19081908u, 0x8191908u, 0x1908192bu, 0x8191908u, 0x19082b19u, 0x8191908u, 0x19190808u, 0x8191908u,
    0x1919082bu, 0x8191908u, 0x19191919u, 0x8191908u, 0x19192b08u, 0x8191908u, 0x192b0819u, 0x8191908u,
    0x192b1908u, 0x8191908u, 0x2b080808u, 0x8191908u, 0x2b08082bu, 0x8191908u, 0x2b081919u, 0x8191908u,
    0x2b082b08u, 0x8191908u, 0x2b190819u, 0x8191908u, 0x2b191908u, 0x8191908u, 0x2b2b0808u, 0x8191908u,
    0x8080819u, 0x8191919u, 0x8081908u, 0x8191919u, 0x808192bu, 0x8191919u, 0x8082b19u, 0x8191919u,
    0x8190808u, 0x8191919u, 0x819082bu, 0x8191919u, 0x8191919u, 0x8191919u, 0x8192b08u, 0x8191919u,
    0x82b0819u, 0x8191919u, 0x82b1908u, 0x8191919u, 0x19080808u, 0x8191919u, 0x1908082bu, 0x8191919u,
    0x19081919u, 0x8191919u, 0x19082b08u, 0x8191919u, 0x19190819u, 0x8191919u, 0x19191908u, 0x8191919u,
    0x192b0808u, 0x8191919u, 0x2b080819u, 0x8191919u, 0x2b081908u, 0x8191919u, 0x2b190808u, 0x8191919u,
    0x8080808u, 0x819192bu, 0x8081919u, 0x819192bu, 0x8082b08u, 0x819192bu, 0x8190819u, 0x819192bu,
    0x8191908u, 0x819192bu, 0x82b0808u, 0x819192bu, 0x19080819u, 0x819192bu, 0x19081908u, 0x819192bu,
    0x19190808u, 0x819192bu, 0x2b080808u, 0x819192bu, 0x2b2b2b2bu, 0x819192bu, 0x8080819u, 0x8192b08u,
    0x8081908u, 0x8192b08u, 0x808192bu, 0x8192b08u, 0x8082b19u, 0x8192b08u, 0x8190808u, 0x8192b08u,
    0x8191919u, 0x8192b08u, 0x8192b08u, 0x8192b08u, 0x82b0819u, 0x8192b08u, 0x19080808u, 0x8192b08u,
    0x1908082bu, 0x8192b08u, 0x19081919u, 0x8192b08u, 0x19082b08u, 0x8192b08u, 0x19190819u, 0x8192b08u,
    0x19191908u, 0x8192b08u, 0x192b0808u, 0x8192b08u, 0x2b080819u, 0x8192b08u, 0x2b081908u, 0x8192b08u,
    0x8080808u, 0x8192b19u, 0x808082bu, 0x8192b19u, 0x8081919u, 0x8192b19u, 0x8082b08u, 0x8192b19u,
    0x8190819u, 0x8192b19u, 0x8191908u, 0x8192b19u, 0x82b0808u, 0x8192b19u, 0x19080819u, 0x8192b19u,
    0x19081908u, 0x8192b19u, 0x19190808u, 0x8192b19u, 0x192b2b19u, 0x8192b19u, 0x2b2b082bu, 0x8192b19u,
    0x8081908u, 0x8192b2bu, 0x8190808u, 0x8192b2bu, 0x19080808u, 0x8192b2bu, 0x1919192bu, 0x8192b2bu,
    0x8080808u, 0x82b0808u, 0x808082bu, 0x82b0808u, 0x8081919u, 0x82b0808u, 0x8082b08u, 0x82b0808u,
    0x8190819u, 0x82b0808u, 0x8191908u, 0x82b0808u, 0x819192bu, 0x82b0808u, 0x8192b19u, 0x82b0808u,
    0x82b0808u, 0x82b0808u, 0x82b1919u, 0x82b0808u, 0x82b2b2bu, 0x82b0808u, 0x19080819u, 0x82b0808u,
    0x19081908u, 0x82b0808u, 0x19190808u, 0x82b0808u, 0x1919082bu, 0x82b0808u, 0x19191919u, 0x82b0808u,
    0x192b1908u, 0x82b0808u, 0x2b080808u, 0x82b0808u, 0x2b082b2bu, 0x82b0808u, 0x2b191908u, 0x82b0808u,
    0x2b2b2b2bu, 0x82b0808u, 0x8080819u, 0x82b0819u, 0x8081908u, 0x82b0819u, 0x8190808u, 0x82b0819u,
    0x819082bu, 0x82b0819u, 0x8191919u, 0x82b0819u, 0x82b0819u, 0x82b0819u, 0x19080808u, 0x82b0819u,
    0x1908082bu, 0x82b0819u, 0x19081919u, 0x82b0819u, 0x19190819u, 0x82b0819u, 0x19191908u, 0x82b0819u,
    0x192b0808u, 0x82b0819u, 0x2b080819u, 0x82b0819u, 0x2b081908u, 0x82b0819u, 0x2b190808u, 0x82b0819u,
    0x8080808u, 0x82b082bu, 0x8082b2bu, 0x82b082bu, 0x82b082bu, 0x82b082bu, 0x82b2b08u, 0x82b082bu,
    0x82b2b2bu, 0x82b082bu, 0x19081908u, 0x82b082bu, 0x19190808u, 0x82b082bu, 0x2b082b08u, 0x82b082bu,
    0x2b082b2bu, 0x82b082bu, 0x2b2b2b08u, 0x82b082bu, 0x8080819u, 0x82b1908u, 0x8081908u, 0x82b1908u,
    0x808192bu, 0x82b1908u, 0x8082b19u, 0x82b1908u, 0x8190808u, 0x82b1908u, 0x8191919u, 0x82b1908u,
    0x8192b08u, 0x82b1908u, 0x82b0819u, 0x82b1908u, 0x82b1908u, 0x82b1908u, 0x19080808u, 0x82b1908u,
    0x1908082bu, 0x82b1908u, 0x19081919u, 0x82b1908u, 0x19082b08u, 0x82b1908u, 0x19190819u, 0x82b1908u,
    0x19191908u, 0x82b1908u, 0x192b0808u, 0x82b1908u, 0x2b080819u, 0x82b1908u, 0x2b081908u, 0x82b1908u,
    0x2b190808u, 0x82b1908u, 0x8080808u, 0x82b1919u, 0x8081919u, 0x82b1919u, 0x8082b08u, 0x82b1919u,
    0x8190819u, 0x82b1919u, 0x8191908u, 0x82b1919u, 0x82b0808u, 0x82b1919u, 0x19080819u, 0x82b1919u,
    0x19081908u, 0x82b1919u, 0x19190808u, 0x82b1919u, 0x192b192bu, 0x82b1919u, 0x2b080808u, 0x82b1919u,
    0x8080819u, 0x82b192bu, 0x8081908u, 0x82b192bu, 0x8190808u, 0x82b192bu, 0x19080808u, 0x82b192bu,
    0x19192b19u, 0x82b192bu, 0x8080808u, 0x82b2b08u, 0x8081919u, 0x82b2b08u, 0x8190819u, 0x82b2b08u,
    0x8191908u, 0x82b2b08u, 0x19080819u, 0x82b2b08u, 0x19081908u, 0x82b2b08u, 0x19190808u, 0x82b2b08u,
    0x2b082b2bu, 0x82b2b08u, 0x2b2b2b2bu, 0x82b2b08u, 0x8080819u, 0x82b2b19u, 0x8081908u, 0x82b2b19u,
    0x8190808u, 0x82b2b19u, 0x2b191919u, 0x82b2b19u, 0x8082b2bu, 0x82b2b2bu, 0x82b082bu, 0x82b2b2bu,
    0x192b1908u, 0x82b2b2bu, 0x2b082b08u, 0x82b2b2bu, 0x2b082b2bu, 0x82b2b2bu, 0x8080819u, 0x19080808u,
    0x8081908u, 0x19080808u, 0x808192bu, 0x19080808u, 0x8082b19u, 0x19080808u, 0x8190808u, 0x19080808u,
    0x819082bu, 0x19080808u, 0x8191919u, 0x19080808u, 0x8192b08u, 0x19080808u, 0x8192b2bu, 0x19080808u,
    0x82b0819u, 0x19080808u, 0x82b1908u, 0x19080808u, 0x82b192bu, 0x19080808u, 0x19080808u, 0x19080808u,
    0x1908082bu, 0x19080808u, 0x19081919u, 0x19080808u, 0x19082b08u, 0x19080808u, 0x19082b2bu, 0x19080808u,
    0x19190819u, 0x19080808u, 0x19191908u, 0x19080808u, 0x1919192bu, 0x19080808u, 0x19192b19u, 0x19080808u,
    0x192b0808u, 0x19080808u, 0x192b082bu, 0x19080808u, 0x192b1919u, 0x19080808u, 0x2b080819u, 0x19080808u,
    0x2b081908u, 0x19080808u, 0x2b190808u, 0x19080808u, 0x2b191919u, 0x19080808u, 0x2b192b08u, 0x19080808u,
    0x2b2b0819u, 0x19080808u, 0x2b2b1908u, 0x19080808u, 0x8080808u, 0x19080819u, 0x808082bu, 0x19080819u,
    0x8081919u, 0x19080819u, 0x8082b08u, 0x19080819u, 0x8190819u, 0x19080819u, 0x8191908u, 0x19080819u,
    0x819192bu, 0x19080819u, 0x8192b19u, 0x19080819u, 0x82b0808u, 0x19080819u, 0x82b082bu, 0x19080819u,
    0x82b1919u, 0x19080819u, 0x19080819u, 0x19080819u, 0x19081908u, 0x19080819u, 0x1908192bu, 0x19080819u,
    0x19082b19u, 0x19080819u, 0x19190808u, 0x19080819u, 0x1919082bu, 0x19080819u, 0x19191919u, 0x19080819u,
    0x19192b08u, 0x19080819u, 0x192b0819u, 0x19080819u, 0x192b1908u, 0x19080819u, 0x2b080808u, 0x19080819u,
    0x2b08082bu, 0x19080819u, 0x2b081919u, 0x19080819u, 0x2b082b08u, 0x19080819u, 0x2b190819u, 0x19080819u,
    0x2b191908u, 0x19080819u, 0x2b2b0808u, 0x19080819u, 0x8080819u, 0x1908082bu, 0x8081908u, 0x1908082bu,
    0x8190808u, 0x1908082bu, 0x819082bu, 0x1908082bu, 0x8191919u, 0x1908082bu, 0x8192b08u, 0x1908082bu,
    0x82b1908u, 0x1908082bu, 0x19080808u, 0x1908082bu, 0x19081919u, 0x1908082bu, 0x19082b08u, 0x1908082bu,
    0x19190819u, 0x1908082bu, 0x19191908u, 0x1908082bu, 0x192b0808u, 0x1908082bu, 0x2b080819u, 0x1908082bu,
    0x2b081908u, 0x1908082bu, 0x8080808u, 0x19081908u, 0x808082bu, 0x19081908u, 0x8081919u, 0x19081908u,
    0x8082b08u, 0x19081908u, 0x8082b2bu, 0x19081908u, 0x8190819u, 0x19081908u, 0x8191908u, 0x19081908u,
    0x819192bu, 0x19081908u, 0x8192b19u, 0x19081908u, 0x82b0808u, 0x19081908u, 0x82b082bu, 0x19081908u,
    0x82b1919u, 0x19081908u, 0x82b2b08u, 0x19081908u, 0x19080819u, 0x19081908u, 0x19081908u, 0x19081908u,
    0x1908192bu, 0x19081908u, 0x19082b19u, 0x19081908u, 0x19190808u, 0x19081908u, 0x1919082bu, 0x19081908u,
    0x19191919u, 0x19081908u, 0x19192b08u, 0x19081908u, 0x192b0819u, 0x19081908u, 0x192b1908u, 0x19081908u,
    0x2b080808u, 0x19081908u, 0x2b08082bu, 0x19081908u, 0x2b081919u, 0x19081908u, 0x2b082b08u, 0x19081908u,
    0x2b190819u, 0x19081908u, 0x2b191908u, 0x19081908u, 0x2b2b0808u, 0x19081908u, 0x8080819u, 0x19081919u,
    0x8081908u, 0x19081919u, 0x808192bu, 0x19081919u, 0x8082b19u, 0x19081919u, 0x8190808u, 0x19081919u,
    0x819082bu, 0x19081919u, 0x8191919u, 0x19081919u, 0x8192b08u, 0x19081919u, 0x82b0819u, 0x19081919u,
    0x82b1908u, 0x19081919u, 0x19080808u, 0x19081919u, 0x1908082bu, 0x19081919u, 0x19081919u, 0x19081919u,
    0x19082b08u, 0x19081919u, 0x19190819u, 0x19081919u, 0x19191908u, 0x19081919u, 0x192b0808u, 0x19081919u,
    0x192b2b2bu, 0x19081919u, 0x2b080819u, 0x19081919u, 0x2b081908u, 0x19081919u, 0x2b190808u, 0x19081919u,
    0x8080808u, 0x1908192bu, 0x808082bu, 0x1908192bu, 0x8081919u, 0x1908192bu, 0x8082b08u, 0x1908192bu,
    0x8190819u, 0x1908192bu, 0x8191908u, 0x1908192bu, 0x82b0808u, 0x1908192bu, 0x19080819u, 0x1908192bu,
    0x19081908u, 0x1908192bu, 0x19190808u, 0x1908192bu, 0x2b080808u, 0x1908192bu, 0x2b2b1919u, 0x1908192bu,
    0x8080819u, 0x19082b08u, 0x8081908u, 0x19082b08u, 0x8082b19u, 0x19082b08u, 0x8190808u, 0x19082b08u,
    0x819082bu, 0x19082b08u, 0x8191919u, 0x19082b08u, 0x8192b08u, 0x19082b08u, 0x82b0819u, 0x19082b08u,
    0x82b1908u, 0x19082b08u, 0x19080808u, 0x19082b08u, 0x1908082bu, 0x19082b08u, 0x19081919u, 0x19082b08u,
    0x19082b08u, 0x19082b08u, 0x19190819u, 0x19082b08u, 0x19191908u, 0x19082b08u, 0x192b0808u, 0x19082b08u,
    0x2b081908u, 0x19082b08u, 0x2b190808u, 0x19082b08u, 0x8080808u, 0x19082b19u, 0x808082bu, 0x19082b19u,
    0x8081919u, 0x19082b19u, 0x8082b08u, 0x19082b19u, 0x8190819u, 0x19082b19u, 0x8191908u, 0x19082b19u,
    0x82b0808u, 0x19082b19u, 0x19080819u, 0x19082b19u, 0x19081908u, 0x19082b19u, 0x19190808u, 0x19082b19u,
    0x2b080808u, 0x19082b19u, 0x2b19192bu, 0x19082b19u, 0x8080819u, 0x19082b2bu, 0x8081908u, 0x19082b2bu,
    0x8190808u, 0x19082b2bu, 0x19080808u, 0x19082b2bu, 0x8080808u, 0x19190808u, 0x808082bu, 0x19190808u,
    0x8081919u, 0x19190808u, 0x8082b08u, 0x19190808u, 0x8190819u, 0x19190808u, 0x8191908u, 0x19190808u,
    0x819192bu, 0x19190808u, 0x8192b19u, 0x19190808u, 0x82b0808u, 0x19190808u, 0x82b082bu, 0x19190808u,
    0x82b1919u, 0x19190808u, 0x82b2b08u, 0x19190808u, 0x19080819u, 0x19190808u, 0x19081908u, 0x19190808u,
    0x1908192bu, 0x19190808u, 0x19082b19u, 0x19190808u, 0x19190808u, 0x19190808u, 0x1919082bu, 0x19190808u,
    0x19191919u, 0x19190808u, 0x19192b08u, 0x19190808u, 0x192b0819u, 0x19190808u, 0x192b1908u, 0x19190808u,
    0x2b080808u, 0x19190808u, 0x2b08082bu, 0x19190808u, 0x2b081919u, 0x19190808u, 0x2b082b08u, 0x19190808u,
    0x2b190819u, 0x19190808u, 0x2b191908u, 0x19190808u, 0x8080819u, 0x19190819u, 0x8081908u, 0x19190819u,
    0x808192bu, 0x19190819u, 0x8082b19u, 0x19190819u, 0x8190808u, 0x19190819u, 0x819082bu, 0x19190819u,
    0x8191919u, 0x19190819u, 0x8192b08u, 0x19190819u, 0x82b0819u, 0x19190819u, 0x82b1908u, 0x19190819u,
    0x19080808u, 0x19190819u, 0x1908082bu, 0x19190819u, 0x19081919u, 0x19190819u, 0x19082b08u, 0x19190819u,
    0x19190819u, 0x19190819u, 0x19191908u, 0x19190819u, 0x192b0808u, 0x19190819u, 0x2b080819u, 0x19190819u,
    0x2b081908u, 0x19190819u, 0x2b190808u, 0x19190819u, 0x8080808u, 0x1919082bu, 0x8081919u, 0x1919082bu,
    0x8082b08u, 0x1919082bu, 0x8190819u, 0x1919082bu, 0x8191908u, 0x1919082bu, 0x82b0808u, 0x1919082bu,
    0x19080819u, 0x1919082bu, 0x19081908u, 0x1919082bu, 0x19190808u, 0x1919082bu, 0x192b2b19u, 0x1919082bu,
    0x2b080808u, 0x1919082bu, 0x8080819u, 0x19191908u, 0x8081908u, 0x19191908u, 0x808192bu, 0x19191908u,
    0x8082b19u, 0x19191908u, 0x8190808u, 0x19191908u, 0x819082bu, 0x19191908u, 0x8191919u, 0x19191908u,
    0x8192b08u, 0x19191908u, 0x82b0819u, 0x19191908u, 0x82b1908u, 0x19191908u, 0x19080808u, 0x19191908u,
    0x1908082bu, 0x19191908u, 0x19081919u, 0x19191908u, 0x19082b08u, 0x19191908u, 0x19190819u, 0x19191908u,
    0x19191908u, 0x19191908u, 0x192b0808u, 0x19191908u, 0x2b080819u, 0x19191908u, 0x2b081908u, 0x19191908u,
    0x2b190808u, 0x19191908u, 0x8080808u, 0x19191919u, 0x808082bu, 0x19191919u, 0x8081919u, 0x19191919u,
    0x8082b08u, 0x19191919u, 0x8190819u, 0x19191919u, 0x8191908u, 0x19191919u, 0x82b0808u, 0x19191919u,
    0x19080819u, 0x19191919u, 0x19081908u, 0x19191919u, 0x19190808u, 0x19191919u, 0x2b080808u, 0x19191919u,
    0x8080819u, 0x1919192bu, 0x8081908u, 0x1919192bu, 0x8190808u, 0x1919192bu, 0x82b192bu, 0x1919192bu,
    0x19080808u, 0x1919192bu, 0x8080808u, 0x19192b08u, 0x808082bu, 0x19192b08u, 0x8081919u, 0x19192b08u,
    0x8082b08u, 0x19192b08u, 0x8190819u, 0x19192b08u, 0x8191908u, 0x19192b08u, 0x82b0808u, 0x19192b08u,
    0x19080819u, 0x19192b08u, 0x19081908u, 0x19192b08u, 0x19190808u, 0x19192b08u, 0x19192b2bu, 0x19192b08u,
    0x2b080808u, 0x19192b08u, 0x8080819u, 0x19192b19u, 0x8081908u, 0x19192b19u, 0x8190808u, 0x19192b19u,
    0x19080808u, 0x19192b19u, 0x8080808u, 0x19192b2bu, 0x8192b19u, 0x19192b2bu, 0x2b081919u, 0x19192b2bu,
    0x2b2b2b08u, 0x19192b2bu, 0x8080819u, 0x192b0808u, 0x8081908u, 0x192b0808u, 0x808192bu, 0x192b0808u,
    0x8190808u, 0x192b0808u, 0x819082bu, 0x192b0808u, 0x8191919u, 0x192b0808u, 0x8192b08u, 0x192b0808u,
    0x82b0819u, 0x192b0808u, 0x82b1908u, 0x192b0808u, 0x19080808u, 0x192b0808u, 0x19081919u, 0x192b0808u,
    0x19082b08u, 0x192b0808u, 0x19190819u, 0x192b0808u, 0x19191908u, 0x192b0808u, 0x192b0808u, 0x192b0808u,
    0x2b081908u, 0x192b0808u, 0x2b190808u, 0x192b0808u, 0x8080808u, 0x192b0819u, 0x808082bu, 0x192b0819u,
    0x8081919u, 0x192b0819u, 0x8082b08u, 0x192b0819u, 0x8190819u, 0x192b0819u, 0x8191908u, 0x192b0819u,
    0x82b0808u, 0x192b0819u, 0x19080819u, 0x192b0819u, 0x19081908u, 0x192b0819u, 0x19190808u, 0x192b0819u,
    0x2b080808u, 0x192b0819u, 0x2b192b19u, 0x192b0819u, 0x8081908u, 0x192b082bu, 0x8190808u, 0x192b082bu,
    0x19080808u, 0x192b082bu, 0x1919192bu, 0x192b082bu, 0x2b2b0819u, 0x192b082bu, 0x8080808u, 0x192b1908u,
    0x8081919u, 0x192b1908u, 0x8082b08u, 0x192b1908u, 0x8190819u, 0x192b1908u, 0x8191908u, 0x192b1908u,
    0x82b0808u, 0x192b1908u, 0x19080819u, 0x192b1908u, 0x19081908u, 0x192b1908u, 0x19190808u, 0x192b1908u,
    0x2b080808u, 0x192b1908u, 0x8080819u, 0x192b1919u, 0x8081908u, 0x192b1919u, 0x8190808u, 0x192b1919u,
    0x19080808u, 0x192b1919u, 0x19082b2bu, 0x192b1919u, 0x192b2b08u, 0x192b1919u, 0x2b19082bu, 0x192b1919u,
    0x8080808u, 0x192b192bu, 0x2b191908u, 0x192b192bu, 0x8080819u, 0x192b2b08u, 0x8081908u, 0x192b2b08u,
    0x8190808u, 0x192b2b08u, 0x192b1919u, 0x192b2b08u, 0x2b192b08u, 0x192b2b08u, 0x8080808u, 0x192b2b19u,
    0x82b2b2bu, 0x192b2b19u, 0x1908082bu, 0x192b2b2bu, 0x2b2b0819u, 0x192b2b2bu, 0x8080808u, 0x2b080808u,
    0x808082bu, 0x2b080808u, 0x8081919u, 0x2b080808u, 0x8082b08u, 0x2b080808u, 0x8190819u, 0x2b080808u,
    0x8191908u, 0x2b080808u, 0x8192b19u, 0x2b080808u, 0x82b0808u, 0x2b080808u, 0x82b1919u, 0x2b080808u,
    0x19080819u, 0x2b080808u, 0x19081908u, 0x2b080808u, 0x19190808u, 0x2b080808u, 0x1919082bu, 0x2b080808u,
    0x19191919u, 0x2b080808u, 0x19192b08u, 0x2b080808u, 0x192b0819u, 0x2b080808u, 0x2b080808u, 0x2b080808u,
    0x2b081919u, 0x2b080808u, 0x2b190819u, 0x2b080808u, 0x2b191908u, 0x2b080808u, 0x8080819u, 0x2b080819u,
    0x8081908u, 0x2b080819u, 0x8082b19u, 0x2b080819u, 0x8190808u, 0x2b080819u, 0x819082bu, 0x2b080819u,
    0x8191919u, 0x2b080819u, 0x8192b08u, 0x2b080819u, 0x82b0819u, 0x2b080819u, 0x82b1908u, 0x2b080819u,
    0x19080808u, 0x2b080819u, 0x1908082bu, 0x2b080819u, 0x19081919u, 0x2b080819u, 0x19082b08u, 0x2b080819u,
    0x19190819u, 0x2b080819u, 0x19191908u, 0x2b080819u, 0x2b080819u, 0x2b080819u, 0x2b081908u, 0x2b080819u,
    0x2b190808u, 0x2b080819u, 0x2b2b2b19u, 0x2b080819u, 0x8080808u, 0x2b08082bu, 0x8081919u, 0x2b08082bu,
    0x8082b2bu, 0x2b08082bu, 0x8190819u, 0x2b08082bu, 0x8191908u, 0x2b08082bu, 0x19080819u, 0x2b08082bu,
    0x19081908u, 0x2b08082bu, 0x19190808u, 0x2b08082bu, 0x8080819u, 0x2b081908u, 0x8081908u, 0x2b081908u,
    0x808192bu, 0x2b081908u, 0x8082b19u, 0x2b081908u, 0x8190808u, 0x2b081908u, 0x819082bu, 0x2b081908u,
    0x8191919u, 0x2b081908u, 0x8192b08u, 0x2b081908u, 0x82b0819u, 0x2b081908u, 0x19080808u, 0x2b081908u,
    0x1908082bu, 0x2b081908u, 0x19081919u, 0x2b081908u, 0x19082b08u, 0x2b081908u, 0x19190819u, 0x2b081908u,
    0x19191908u, 0x2b081908u, 0x192b0808u, 0x2b081908u, 0x2b080819u, 0x2b081908u, 0x2b081908u, 0x2b081908u,
    0x2b190808u, 0x2b081908u, 0x8080808u, 0x2b081919u, 0x808082bu, 0x2b081919u, 0x8081919u, 0x2b081919u,
    0x8082b08u, 0x2b081919u, 0x8190819u, 0x2b081919u, 0x8191908u, 0x2b081919u, 0x82b0808u, 0x2b081919u,
    0x19080819u, 0x2b081919u, 0x19081908u, 0x2b081919u, 0x19190808u, 0x2b081919u, 0x2b080808u, 0x2b081919u,
    0x2b082b2bu, 0x2b081919u, 0x8080819u, 0x2b08192bu, 0x8081908u, 0x2b08192bu, 0x8190808u, 0x2b08192bu,
    0x82b2b19u, 0x2b08192bu, 0x19080808u, 0x2b08192bu, 0x8080808u, 0x2b082b08u, 0x8081919u, 0x2b082b08u,
    0x8190819u, 0x2b082b08u, 0x8191908u, 0x2b082b08u, 0x19080819u, 0x2b082b08u, 0x19081908u, 0x2b082b08u,
    0x19190808u, 0x2b082b08u, 0x2b2b082bu, 0x2b082b08u, 0x8080819u, 0x2b082b19u, 0x8081908u, 0x2b082b19u,
    0x19080808u, 0x2b082b19u, 0x192b1919u, 0x2b082b19u, 0x82b082bu, 0x2b082b2bu, 0x19192b08u, 0x2b082b2bu,
    0x19192b2bu, 0x2b082b2bu, 0x2b08082bu, 0x2b082b2bu, 0x2b2b082bu, 0x2b082b2bu, 0x8080819u, 0x2b190808u,
    0x8081908u, 0x2b190808u, 0x8082b19u, 0x2b190808u, 0x8190808u, 0x2b190808u, 0x819082bu, 0x2b190808u,
    0x8191919u, 0x2b190808u, 0x8192b08u, 0x2b190808u, 0x82b1908u, 0x2b190808u, 0x19080808u, 0x2b190808u,
    0x1908082bu, 0x2b190808u, 0x19081919u, 0x2b190808u, 0x19082b08u, 0x2b190808u, 0x19190819u, 0x2b190808u,
    0x19191908u, 0x2b190808u, 0x192b0808u, 0x2b190808u, 0x2b080819u, 0x2b190808u, 0x2b081908u, 0x2b190808u,
    0x2b190808u, 0x2b190808u, 0x8080808u, 0x2b190819u, 0x8081919u, 0x2b190819u, 0x8190819u, 0x2b190819u,
    0x8191908u, 0x2b190819u, 0x19080819u, 0x2b190819u, 0x19081908u, 0x2b190819u, 0x19190808u, 0x2b190819u,
    0x19192b2bu, 0x2b190819u, 0x8080819u, 0x2b19082bu, 0x8081908u, 0x2b19082bu, 0x8190808u, 0x2b19082bu,
    0x19080808u, 0x2b19082bu, 0x2b2b192bu, 0x2b19082bu, 0x8080808u, 0x2b191908u, 0x808082bu, 0x2b191908u,
    0x8081919u, 0x2b191908u, 0x8082b08u, 0x2b191908u, 0x8190819u, 0x2b191908u, 0x8191908u, 0x2b191908u,
    0x82b0808u, 0x2b191908u, 0x19080819u, 0x2b191908u, 0x19081908u, 0x2b191908u, 0x19190808u, 0x2b191908u,
    0x2b080808u, 0x2b191908u, 0x2b19192bu, 0x2b191908u, 0x8080819u, 0x2b191919u, 0x8081908u, 0x2b191919u,
    0x8190808u, 0x2b191919u, 0x19080808u, 0x2b191919u, 0x2b192b08u, 0x2b191919u, 0x2b2b0819u, 0x2b191919u,
    0x8080808u, 0x2b19192bu, 0x1908192bu, 0x2b19192bu, 0x192b1908u, 0x2b19192bu, 0x8080819u, 0x2b192b08u,
    0x8081908u, 0x2b192b08u, 0x8190808u, 0x2b192b08u, 0x82b192bu, 0x2b192b08u, 0x19080808u, 0x2b192b08u,
    0x2b2b2b19u, 0x2b192b08u, 0x8080808u, 0x2b192b19u, 0x19082b19u, 0x2b192b19u, 0x1919082bu, 0x2b192b19u,
    0x2b190808u, 0x2b192b2bu, 0x8080808u, 0x2b2b0808u, 0x8081919u, 0x2b2b0808u, 0x8082b2bu, 0x2b2b0808u,
    0x8191908u, 0x2b2b0808u, 0x82b082bu, 0x2b2b0808u, 0x82b2b2bu, 0x2b2b0808u, 0x19080819u, 0x2b2b0808u,
    0x19081908u, 0x2b2b0808u, 0x19190808u, 0x2b2b0808u, 0x2b2b082bu, 0x2b2b0808u, 0x2b2b2b2bu, 0x2b2b0808u,
    0x19080808u, 0x2b2b0819u, 0x192b1919u, 0x2b2b0819u, 0x808082bu, 0x2b2b082bu, 0x8082b2bu, 0x2b2b082bu,
    0x82b082bu, 0x2b2b082bu, 0x82b2b08u, 0x2b2b082bu, 0x82b2b2bu, 0x2b2b082bu, 0x2b08082bu, 0x2b2b082bu,
    0x2b082b08u, 0x2b2b082bu, 0x2b082b2bu, 0x2b2b082bu, 0x2b2b2b08u, 0x2b2b082bu, 0x8080819u, 0x2b2b1908u,
    0x8081908u, 0x2b2b1908u, 0x8190808u, 0x2b2b1908u, 0x19080808u, 0x2b2b1908u, 0x2b082b19u, 0x2b2b1908u,
    0x2b2b1908u, 0x2b2b1908u, 0x8080808u, 0x2b2b1919u, 0x8192b19u, 0x2b2b1919u, 0x19190819u, 0x2b2b192bu,
    0x8082b2bu, 0x2b2b2b08u, 0x82b2b08u, 0x2b2b2b08u, 0x2b2b082bu, 0x2b2b2b08u, 0x19191908u, 0x2b2b2b19u,
    0x2b08192bu, 0x2b2b2b19u, 0x8082b08u, 0x2b2b2b2bu, 0x8082b2bu, 0x2b2b2b2bu, 0x82b0808u, 0x2b2b2b2bu,
    0x82b082bu, 0x2b2b2b2bu, 0x82b2b08u, 0x2b2b2b2bu, 0x2b082b08u, 0x2b2b2b2bu, 0x2b2b2b2bu, 0x2b2b2b2bu,
);
fn i8x4(e: u32) -> vec4<f32> {
    let s = bitcast<i32>(e);
    return vec4<f32>(f32(extractBits(s, 0u, 8u)), f32(extractBits(s, 8u, 8u)), f32(extractBits(s, 16u, 8u)), f32(extractBits(s, 24u, 8u)));
}
// The 4 values in the bytes of `g` (never 0) as int8, negated where the low 4 bits of `s` say.
fn sgn4(g: u32, s: u32) -> u32 {
    let b = (s & 1u) | ((s & 2u) << 7u) | ((s & 4u) << 14u) | ((s & 8u) << 21u);
    return (g ^ (b * 255u)) + b;
}
// `d` of block `blk` (f16, two to a u32).
fn iqd(blk: u32) -> f32 {
    let v = unpack2x16float(wsc[blk / 2u]);
    return select(v.x, v.y, (blk & 1u) == 1u);
}
// 20 u32 of `wq` per 256 values: 8 of grid indices (low 8 bits), 8 of signs (a bit per
// value), 2 of their high 2 bits, 2 of 4-bit scales (per 16 values).
fn iq2sscale(row: u32, sub: u32, h: u32) -> f32 {
    let blk = row * (p.k / 256u) + sub / 8u;
    let ib = sub % 8u;
    let nib = (wq[blk * 20u + 18u + ib / 4u] >> (8u * (ib % 4u) + 4u * h)) & 15u;
    return iqd(blk) * (0.5 + f32(nib)) * 0.25;
}
"#
    };
}
pub(crate) use iq2s_helpers;

/// The grid of [`iq2s_helpers`] in workgroup memory, for the integer kernels, which fill it
/// first ([`IQ2S_TABLE_INIT`]).
macro_rules! iq2s_table {
    () => {
        r#"
// The grid in workgroup memory.
var<workgroup> iq2st: array<u32, 2048>;
fn g2s(i: u32) -> vec2<u32> { return vec2<u32>(iq2st[2u * i], iq2st[2u * i + 1u]); }
"#
    };
}
pub(crate) use iq2s_table;

pub const IQ2S_TABLE_INIT: &str = "for (var e = li; e < 2048u; e += 256u) { iq2st[e] = IQ2SG[e]; }";

pub const W_IQ2S: &str = concat!(
    r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
"#,
    iq2s_helpers!(),
    r#"
fn load4(row: u32, i: u32) -> vec4<f32> {
    let blk = row * (p.k / 256u) + i / 64u;
    let g = i % 64u;
    let base = blk * 20u;
    let ib = g / 8u;
    let l = (g % 8u) / 2u;
    let qh = (wq[base + 16u + ib / 4u] >> (8u * (ib % 4u))) & 255u;
    let idx = ((wq[base + ib] >> (8u * l)) & 255u) | (((qh >> (2u * l)) & 3u) << 8u);
    let s = ((wq[base + 8u + ib] >> (8u * l)) & 255u) >> (4u * (g & 1u));
    return i8x4(sgn4(IQ2SG[2u * idx + (g & 1u)], s)) * iq2sscale(row, i / 8u, l / 2u);
}
"#
);

pub const W_IQ2S_16: &str = concat!(
    r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
"#,
    iq2s_helpers!(),
    r#"
fn load4(row: u32, i: u32) -> vec4<f32> {
    let blk = row * (p.k / 256u) + i / 64u;
    let g = i % 64u;
    let base = blk * 20u;
    let ib = g / 8u;
    let l = (g % 8u) / 2u;
    let qh = (wq[base + 16u + ib / 4u] >> (8u * (ib % 4u))) & 255u;
    let idx = ((wq[base + ib] >> (8u * l)) & 255u) | (((qh >> (2u * l)) & 3u) << 8u);
    let s = ((wq[base + 8u + ib] >> (8u * l)) & 255u) >> (4u * (g & 1u));
    return i8x4(sgn4(IQ2SG[2u * idx + (g & 1u)], s)) * iq2sscale(row, i / 8u, l / 2u);
}
fn load16(row: u32, j: u32) -> array<vec4<f32>, 4> {
    return array<vec4<f32>, 4>(load4(row, 4u * j), load4(row, 4u * j + 1u), load4(row, 4u * j + 2u), load4(row, 4u * j + 3u));
}
fn wdot16(row: u32, j: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    let w = load16(row, j);
    return dot(w[0], x0) + dot(w[1], x1) + dot(w[2], x2) + dot(w[3], x3);
}
"#
);

/// [`W_IQ2S`]'s declarations with the grid in workgroup memory, for the integer GEMM.
pub const W_IQ2S_TABLE: &str = concat!(
    r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
"#,
    iq2s_helpers!(),
    iq2s_table!()
);

/// Helpers of the IQ4 formats (the kernels declare `wsc` and `p` before them).
macro_rules! iq4_helpers {
    () => {
        r#"
// u32 of a row of values: `w`, padded when a multiple of {QMOD} (see `pad_rows` on the host).
fn qstride(w: u32) -> u32 { return w + select(0u, {QPAD}u, w % {QMOD}u == 0u); }
// IQ4_XS's 16 values (`ggml::IQ4_VALUES`) as int8, four to a u32.
const IQ4T0: u32 = 0xbfad9881u;
const IQ4T1: u32 = 0xf6eaddcfu;
const IQ4T2: u32 = 0x26190d01u;
const IQ4T3: u32 = 0x71594535u;
// The values (int8) of the indices in the low nibbles of the four bytes of `x`, by selects
// (Mesa makes a table indexed in registers a chain of compares, HISTORY 8.1).
fn iq4lut(x: u32) -> u32 {
    let n = (vec4<u32>(x) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(15u);
    let b2 = (n & vec4<u32>(4u)) != vec4<u32>(0u);
    let lo = select(vec4<u32>(IQ4T0), vec4<u32>(IQ4T1), b2);
    let hi = select(vec4<u32>(IQ4T2), vec4<u32>(IQ4T3), b2);
    let w = select(lo, hi, (n & vec4<u32>(8u)) != vec4<u32>(0u));
    let b = (w >> ((n & vec4<u32>(3u)) * 8u)) & vec4<u32>(255u);
    return b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
}
// The scale of 32-block `sub` of a row: 2 u32 per 256 values (d and scales_h, scales_l).
fn iq4s(row: u32, sub: u32) -> f32 {
    let m = (row * (p.k / 256u) + sub / 8u) * 2u;
    let h = wsc[m];
    let j = sub % 8u;
    let ls = ((wsc[m + 1u] >> (4u * j)) & 15u) | (((h >> (16u + 2u * j)) & 3u) << 4u);
    return unpack2x16float(h).x * f32(i32(ls) - 32);
}
// Four nibbles (the low 16 bits of `u`) to the low nibbles of four bytes.
fn nib4(u: u32) -> u32 { return (u & 15u) | ((u & 0xf0u) << 4u) | ((u & 0xf00u) << 8u) | ((u & 0xf000u) << 12u); }
fn i8x4(e: u32) -> vec4<f32> {
    let s = bitcast<i32>(e);
    return vec4<f32>(f32(extractBits(s, 0u, 8u)), f32(extractBits(s, 8u, 8u)), f32(extractBits(s, 16u, 8u)), f32(extractBits(s, 24u, 8u)));
}
"#
    };
}

pub(crate) use iq4_helpers;

/// The table of `lut8` for the integer kernels, which fill it first ([`IQ4_TABLE_INIT`], every
/// lane of a workgroup of 256, then a barrier).
macro_rules! iq4_table {
    () => {
        r#"
// The values of the bytes of indices (bytes 0 and 2: the values of the low and the high
// nibble), 16 copies interleaved: lane `l` reads copy `l % 16`, which keeps the 32 lanes of a
// wave from piling onto the same banks (one copy: decode 66.4 ms/token on the 9B, 16: 61.5;
// HISTORY 8.27).
var<workgroup> iq4t: array<u32, 4096>;
var<private> tl: u32;
// The values (int8) of the 8 indices of `v` (byte j: elements 2 j and 2 j + 1), the even
// elements then the odd ones.
fn lut8(v: u32) -> vec2<u32> {
    let x = iq4t[(v & 255u) * 16u + tl] | (iq4t[((v >> 8u) & 255u) * 16u + tl] << 8u);
    let y = iq4t[((v >> 16u) & 255u) * 16u + tl] | (iq4t[(v >> 24u) * 16u + tl] << 8u);
    return vec2<u32>((x & 0xffffu) | (y << 16u), (x >> 16u) | (y & 0xffff0000u));
}
"#
    };
}
pub(crate) use iq4_table;

pub const IQ4_TABLE_INIT: &str = "tl = li % 16u; for (var e = li; e < 4096u; e += 256u) { let b = e / 16u; iq4t[e] = iq4lut((b & 15u) | ((b >> 4u) << 16u)) & 0x00ff00ffu; }";

/// Weight access for `[N, K]` IQ4 matrices (`layout::iq4_from_iq4_xs`): `wq` the indices, 32
/// u32 per 256 values in element order, `wsc` the scales, 2 u32 per 256 values.
pub const W_IQ4: &str = concat!(
    r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
"#,
    iq4_helpers!(),
    r#"
fn load4(row: u32, i: u32) -> vec4<f32> {
    let u = wq[row * qstride(p.k / 8u) + i / 2u] >> (16u * (i & 1u));
    return i8x4(iq4lut(nib4(u))) * iq4s(row, i / 8u);
}
"#
);

/// [`W_IQ4`] with the table of byte values in workgroup memory (`lut8`), for kernels that fill
/// it first (the integer GEMM).
pub const W_IQ4_TABLE: &str = concat!(
    r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
"#,
    iq4_helpers!(),
    iq4_table!()
);

pub const W_IQ4_16: &str = concat!(
    r#"
@group(0) @binding(2) var<storage, read> wq: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
"#,
    iq4_helpers!(),
    r#"
fn load16(row: u32, j: u32) -> array<vec4<f32>, 4> {
    let u = wq[row * (qstride(p.k / 8u) / 2u) + j];
    let s = iq4s(row, j / 2u);
    return array<vec4<f32>, 4>(i8x4(iq4lut(nib4(u.x))) * s, i8x4(iq4lut(nib4(u.x >> 16u))) * s,
        i8x4(iq4lut(nib4(u.y))) * s, i8x4(iq4lut(nib4(u.y >> 16u))) * s);
}
fn wdot16(row: u32, j: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    let w = load16(row, j);
    return dot(w[0], x0) + dot(w[1], x1) + dot(w[2], x2) + dot(w[3], x3);
}
"#
);

/// Weight access for `[N, K]` Q5K matrices (`layout::q5k_from_q5_k`): 44 u32 per 256 values,
/// the Q4_K header (4), the nibbles in element order (32), then the fifth bits (8).
pub const W_Q5K: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
fn hbyte(m: u32, i: u32) -> u32 { return (wsc[m + 1u + i / 4u] >> (8u * (i % 4u))) & 255u; }
fn q5k_sm(row: u32, sub: u32) -> vec2<f32> {
    let m = (row * (p.k / 256u) + sub / 8u) * 44u;
    let dd = unpack2x16float(wsc[m]);
    let j = sub % 8u;
    let lo = j < 4u;
    let a = hbyte(m, select(j - 4u, j, lo));
    let b = hbyte(m, j + 4u);
    let c = hbyte(m, j);
    let sc = select((b & 15u) | ((a >> 6u) << 4u), a & 63u, lo);
    let mn = select((b >> 4u) | ((c >> 6u) << 4u), b & 63u, lo);
    return vec2<f32>(dd.x * f32(sc), dd.y * f32(mn));
}
fn load4(row: u32, i: u32) -> vec4<f32> {
    let m = (row * (p.k / 256u) + i / 64u) * 44u;
    let g = i % 64u;
    let u = wq[m + 4u + g / 2u] >> (16u * (g & 1u));
    let h = wq[m + 36u + g / 8u] >> (4u * (g % 8u));
    let q = vec4<u32>(u & 15u, (u >> 4u) & 15u, (u >> 8u) & 15u, (u >> 12u) & 15u)
        | ((vec4<u32>(h, h >> 1u, h >> 2u, h >> 3u) & vec4<u32>(1u)) << vec4<u32>(4u));
    let sm = q5k_sm(row, i / 8u);
    return vec4<f32>(q) * sm.x - sm.y;
}
"#;

pub const W_Q5K_16: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
fn hbyte(m: u32, i: u32) -> u32 { return (wsc[m + 1u + i / 4u] >> (8u * (i % 4u))) & 255u; }
fn q5k_sm(row: u32, sub: u32) -> vec2<f32> {
    let m = (row * (p.k / 256u) + sub / 8u) * 44u;
    let dd = unpack2x16float(wsc[m]);
    let j = sub % 8u;
    let lo = j < 4u;
    let a = hbyte(m, select(j - 4u, j, lo));
    let b = hbyte(m, j + 4u);
    let c = hbyte(m, j);
    let sc = select((b & 15u) | ((a >> 6u) << 4u), a & 63u, lo);
    let mn = select((b >> 4u) | ((c >> 6u) << 4u), b & 63u, lo);
    return vec2<f32>(dd.x * f32(sc), dd.y * f32(mn));
}
// 8 values from 8 nibbles of `u` and their fifth bits, the low 8 bits of `h`.
fn unpack_q5k(u: u32, h: u32, sm: vec2<f32>) -> array<vec4<f32>, 2> {
    let one = vec4<u32>(1u);
    let lo = vec4<u32>(u & 15u, (u >> 4u) & 15u, (u >> 8u) & 15u, (u >> 12u) & 15u)
        | ((vec4<u32>(h, h >> 1u, h >> 2u, h >> 3u) & one) << vec4<u32>(4u));
    let hi = vec4<u32>((u >> 16u) & 15u, (u >> 20u) & 15u, (u >> 24u) & 15u, u >> 28u)
        | ((vec4<u32>(h >> 4u, h >> 5u, h >> 6u, h >> 7u) & one) << vec4<u32>(4u));
    return array<vec4<f32>, 2>(vec4<f32>(lo) * sm.x - sm.y, vec4<f32>(hi) * sm.x - sm.y);
}
fn load16(row: u32, j: u32) -> array<vec4<f32>, 4> {
    let blk = row * (p.k / 256u) + j / 16u;
    let u = wq[blk * 22u + 2u + j % 16u];
    let h = wsc[blk * 44u + 36u + (j % 16u) / 2u] >> (16u * (j & 1u));
    let sm = q5k_sm(row, j / 2u);
    let a = unpack_q5k(u.x, h, sm);
    let c = unpack_q5k(u.y, h >> 8u, sm);
    return array<vec4<f32>, 4>(a[0], a[1], c[0], c[1]);
}
fn wdot16(row: u32, j: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    let w = load16(row, j);
    return dot(w[0], x0) + dot(w[1], x1) + dot(w[2], x2) + dot(w[3], x3);
}
"#;

/// Weight access for `[N, K]` Q6 matrices (GGUF Q6_K): 6 u32 per 32 values (4 of low
/// nibbles, 2 of high 2-bit fields). The decode kernels (`W_Q6_16`) read the scales as in
/// Q6_K (int8 per 16 times f16 per 256); the prefill ones (`W_Q6`) an f16 per 16.
pub const W_Q6: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Per-row scale blocks, padded when their count is a multiple of 256 (`pad_scales`).
fn sstride(blocks: u32) -> u32 { return blocks + select(0u, {SPAD}u, blocks % 256u == 0u); }
// The prefill kernels read a second scale array: one f16 (`d * sc`) per 16 values, so a
// lookup is a single load (the compact one costs the matrix-core GEMM 1.5x).
fn q6scale(row: u32, blk: u32) -> f32 {
    let b = row * sstride(p.k / 16u) + blk;
    let s2 = unpack2x16float(wsc[b / 2u]);
    return select(s2.x, s2.y, (b & 1u) == 1u);
}
fn q6x4(lo: u32, hi: u32) -> vec4<f32> {
    let q = (vec4<u32>(lo, lo >> 4u, lo >> 8u, lo >> 12u) & vec4<u32>(15u))
          | ((vec4<u32>(hi, hi >> 2u, hi >> 4u, hi >> 6u) & vec4<u32>(3u)) << vec4<u32>(4u));
    return vec4<f32>(q) - 32.0;
}
fn load4(row: u32, i: u32) -> vec4<f32> {
    let g = row * (3u * p.k / 16u) + (i / 8u) * 6u;
    let lo = wq[g + (i % 8u) / 2u] >> (16u * (i & 1u));
    let hi = wq[g + 4u + (i % 8u) / 4u] >> (8u * (i & 3u));
    return q6x4(lo, hi) * q6scale(row, i / 4u);
}
"#;

pub const W_Q6_16: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Per-row scale blocks, padded when their count is a multiple of 256 (`pad_scales`).
fn sstride(blocks: u32) -> u32 { return blocks + select(0u, {SPAD}u, blocks % 256u == 0u); }
// Per row: K / 256 f16 `d`, then K / 16 int8 scales (`layout::meta_stride` on the host).
fn q6scale(row: u32, blk: u32) -> f32 {
    let hb = p.k / 256u;
    var rs = (18u * hb + 3u) / 4u;
    rs += select(0u, 4u, (rs * 4u) % 512u == 0u);
    let base = row * rs;
    let d = unpack2x16float(wsc[base + blk / 32u])[(blk / 16u) & 1u];
    let off = 2u * hb + blk;
    let sc = extractBits(bitcast<i32>(wsc[base + off / 4u]), 8u * (off % 4u), 8u);
    return d * f32(sc);
}
fn q6x4(lo: u32, hi: u32) -> vec4<f32> {
    let q = (vec4<u32>(lo, lo >> 4u, lo >> 8u, lo >> 12u) & vec4<u32>(15u))
          | ((vec4<u32>(hi, hi >> 2u, hi >> 4u, hi >> 6u) & vec4<u32>(3u)) << vec4<u32>(4u));
    return vec4<f32>(q) - 32.0;
}
fn load16(row: u32, j: u32) -> array<vec4<f32>, 4> {
    let g = row * (3u * p.k / 16u) + (j / 2u) * 6u;
    let l0 = wq[g + 2u * (j & 1u)];
    let l1 = wq[g + 2u * (j & 1u) + 1u];
    let h = wq[g + 4u + (j & 1u)];
    let s = q6scale(row, j);
    return array<vec4<f32>, 4>(q6x4(l0, h) * s, q6x4(l0 >> 16u, h >> 8u) * s, q6x4(l1, h >> 16u) * s, q6x4(l1 >> 16u, h >> 24u) * s);
}
fn wdot16(row: u32, j: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    let w = load16(row, j);
    return dot(w[0], x0) + dot(w[1], x1) + dot(w[2], x2) + dot(w[3], x3);
}
"#;

/// Weight access for `[N, K]` Q3 matrices (GGUF Q3_K): 3 u32 per 32 values (2 of low
/// 2-bit fields, 1 of high bits), scales as for Q6.
pub const W_Q3: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Per-row scale blocks, padded when their count is a multiple of 256 (`pad_scales`).
fn sstride(blocks: u32) -> u32 { return blocks + select(0u, {SPAD}u, blocks % 256u == 0u); }
fn q3scale(row: u32, blk: u32) -> f32 {
    let b = row * sstride(p.k / 16u) + blk;
    let s2 = unpack2x16float(wsc[b / 2u]);
    return select(s2.x, s2.y, (b & 1u) == 1u);
}
fn q3x4(lo: u32, hi: u32) -> vec4<f32> {
    let q = (vec4<u32>(lo, lo >> 2u, lo >> 4u, lo >> 6u) & vec4<u32>(3u))
          | ((vec4<u32>(hi, hi >> 1u, hi >> 2u, hi >> 3u) & vec4<u32>(1u)) << vec4<u32>(2u));
    return vec4<f32>(q) - 4.0;
}
fn load4(row: u32, i: u32) -> vec4<f32> {
    let g = row * (3u * p.k / 32u) + (i / 8u) * 3u;
    let lo = wq[g + (i % 8u) / 4u] >> (8u * (i & 3u));
    let hi = wq[g + 2u] >> (4u * (i % 8u));
    return q3x4(lo, hi) * q3scale(row, i / 4u);
}
"#;

pub const W_Q3_16: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Per row: K / 256 f16 `d`, then K / 16 int8 scales (`layout::meta_stride` on the host).
fn q3scale(row: u32, blk: u32) -> f32 {
    let hb = p.k / 256u;
    var rs = (18u * hb + 3u) / 4u;
    rs += select(0u, 4u, (rs * 4u) % 512u == 0u);
    let base = row * rs;
    let d = unpack2x16float(wsc[base + blk / 32u])[(blk / 16u) & 1u];
    let off = 2u * hb + blk;
    let sc = extractBits(bitcast<i32>(wsc[base + off / 4u]), 8u * (off % 4u), 8u);
    return d * f32(sc);
}
fn q3x4(lo: u32, hi: u32) -> vec4<f32> {
    let q = (vec4<u32>(lo, lo >> 2u, lo >> 4u, lo >> 6u) & vec4<u32>(3u))
          | ((vec4<u32>(hi, hi >> 1u, hi >> 2u, hi >> 3u) & vec4<u32>(1u)) << vec4<u32>(2u));
    return vec4<f32>(q) - 4.0;
}
fn load16(row: u32, j: u32) -> array<vec4<f32>, 4> {
    let g = row * (3u * p.k / 32u) + (j / 2u) * 3u;
    let lo = wq[g + (j & 1u)];
    let h = wq[g + 2u] >> (16u * (j & 1u));
    let s = q3scale(row, j);
    return array<vec4<f32>, 4>(q3x4(lo, h) * s, q3x4(lo >> 8u, h >> 4u) * s, q3x4(lo >> 16u, h >> 8u) * s, q3x4(lo >> 24u, h >> 12u) * s);
}
// One scale per 16 values: it multiplies the sum, not every weight.
fn wdot16(row: u32, j: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    let g = row * (3u * p.k / 32u) + (j / 2u) * 3u;
    let lo = wq[g + (j & 1u)];
    let h = wq[g + 2u] >> (16u * (j & 1u));
    let d = dot(q3x4(lo, h), x0) + dot(q3x4(lo >> 8u, h >> 4u), x1)
          + dot(q3x4(lo >> 16u, h >> 8u), x2) + dot(q3x4(lo >> 24u, h >> 12u), x3);
    return d * q3scale(row, j);
}
"#;

/// Weight access for `[N, K]` Q2 matrices (GGUF Q2_K): 16 values per u32, weight =
/// `q * scale - min`. The decode kernels (`W_Q2_16`) read both as in Q2_K (two f16 per 256,
/// two nibbles per 16); the prefill ones (`W_Q2`) a pair of f16 per 16.
pub const W_Q2: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Per-row pairs, padded when their count is a multiple of 256 (`pad_scales`).
fn sstride(blocks: u32) -> u32 { return blocks + select(0u, {SPAD}u, blocks % 256u == 0u); }
fn load4(row: u32, i: u32) -> vec4<f32> {
    let u = wq[row * (p.k / 16u) + i / 4u] >> (8u * (i & 3u));
    let sm = unpack2x16float(wsc[row * sstride(p.k / 16u) + i / 4u]);
    return vec4<f32>(vec4<u32>(u, u >> 2u, u >> 4u, u >> 6u) & vec4<u32>(3u)) * sm.x - sm.y;
}
"#;

pub const W_Q2_16: &str = r#"
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> wsc: array<u32>;
// Per row: K / 256 pairs of f16 (`d`, `dmin`), then K / 16 bytes of scale | min << 4.
fn q2sm(row: u32, blk: u32) -> vec2<f32> {
    let hb = p.k / 256u;
    let base = row * 5u * hb;
    let dd = unpack2x16float(wsc[base + blk / 16u]);
    let b = wsc[base + hb + blk / 4u] >> (8u * (blk % 4u));
    return dd * vec2<f32>(f32(b & 15u), f32((b >> 4u) & 15u));
}
fn q2x4(u: u32) -> vec4<f32> {
    return vec4<f32>(vec4<u32>(u, u >> 2u, u >> 4u, u >> 6u) & vec4<u32>(3u));
}
fn load16(row: u32, j: u32) -> array<vec4<f32>, 4> {
    let u = wq[row * (p.k / 16u) + j];
    let sm = q2sm(row, j);
    return array<vec4<f32>, 4>(q2x4(u) * sm.x - sm.y, q2x4(u >> 8u) * sm.x - sm.y,
                               q2x4(u >> 16u) * sm.x - sm.y, q2x4(u >> 24u) * sm.x - sm.y);
}
// sum((q * s - m) * x) = s * sum(q * x) - m * sum(x).
fn wdot16(row: u32, j: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    let u = wq[row * (p.k / 16u) + j];
    let sm = q2sm(row, j);
    let d = dot(q2x4(u), x0) + dot(q2x4(u >> 8u), x1) + dot(q2x4(u >> 16u), x2) + dot(q2x4(u >> 24u), x3);
    return sm.x * d - sm.y * dot(x0 + x1 + x2 + x3, vec4<f32>(1.0));
}
"#;

/// Split-key attention for passes with few rows (decode, verification), part 1 of 2.
/// One workgroup of 128 per (row, KV head, chunk of 64 keys): it handles all
/// `G = hq / hkv` query heads sharing the KV head, so each key/value is read once, and
/// writes per head the chunk's max score, sum of exp and unnormalized output for
/// `ATTN_COMBINE`. Scores: two lanes per key (half the dimensions each, joined with a
/// subgroup shuffle); values: one lane per dimension accumulating every head. `G <= 16`.
pub const ATTN_SPLIT: &str = r#"
struct P { hq: u32, hkv: u32, window: u32, scale: f32, nch: u32, _a: u32, _b: u32, _c: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> part: array<f32>;  // [row][hkv][nch][G][128]
@group(0) @binding(1) var<storage, read_write> ml: array<vec2<f32>>; // [row][hkv][nch][G]
@group(0) @binding(2) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> kc: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> vc: array<f32>;
@group(0) @binding(5) var<storage, read> rmeta: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> pages: array<u32>;

const G: u32 = {G}u;            // query heads per workgroup
const GF: u32 = {GF}u;          // query heads per KV head (a multiple of G)
const SPLIT: u32 = GF / G;      // workgroups per KV head and chunk
const CH: u32 = {CH}u;          // keys per chunk
const LPK: u32 = 128u / CH;     // lanes per key (scores)
const DV4: u32 = 32u / LPK;     // vec4 of the key per lane

var<workgroup> qs: array<vec4<f32>, 512>;  // [G][32]
var<workgroup> sc: array<f32, {GCH}>;      // [G][CH] scores, then exp(score - max)
var<workgroup> kslot: array<u32, CH>;
var<workgroup> hm: array<f32, 16>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let g = G;
    let v = wg.x % (p.hkv * SPLIT);
    let kh = v / SPLIT;
    let hg = v % SPLIT;
    let c = wg.x / (p.hkv * SPLIT);
    let t = wg.y;
    let kvd = p.hkv * 128u;
    let m4 = rmeta[t];
    let pos = m4.x;
    let pt = m4.z;
    var lo = 0u;
    if (p.window > 0u && pos + 1u > p.window) { lo = pos + 1u - p.window; }
    let start = lo + c * CH;
    let base = (((t * p.hkv + kh) * p.nch) + c) * GF + hg * G;
    // Uniform per workgroup: chunks past this row's context only mark themselves empty.
    if (start > pos) {
        if (li < g) { ml[base + li] = vec2<f32>(-1e30, 0.0); }
        return;
    }
    for (var i = li; i < g * 32u; i += 128u) {
        qs[i] = q[(t * p.hq + kh * GF + hg * G) * 32u + i];
    }
    workgroupBarrier();
    let j = li / LPK;
    let sub = li % LPK;
    let key = start + j;
    let live = key <= pos;
    var d: array<f32, G>;
    for (var h = 0u; h < G; h++) { d[h] = 0.0; }
    var ks = 0u;
    if (live) {
        ks = pages[pt + key / 128u] * 128u + key % 128u;
        let off = (ks * kvd + kh * 128u) / 4u + sub * DV4;
        for (var i = 0u; i < DV4; i++) {
            let kv = kc[off + i];
            for (var h = 0u; h < G; h++) { d[h] += dot(qs[h * 32u + sub * DV4 + i], kv); }
        }
    }
    for (var h = 0u; h < G; h++) {
        var full = d[h];
        for (var s = 1u; s < LPK; s <<= 1u) { full += subgroupShuffleXor(full, s); }
        if (sub == 0u) { sc[h * CH + j] = select(-1e30, full * p.scale, live); }
    }
    if (sub == 0u) { kslot[j] = ks; }
    workgroupBarrier();
    let n = min(CH, pos + 1u - start);
    if (li < g) {
        var mx = -1e30;
        for (var k = 0u; k < n; k++) { mx = max(mx, sc[li * CH + k]); }
        hm[li] = mx;
    }
    workgroupBarrier();
    for (var i = li; i < g * CH; i += 128u) {
        sc[i] = select(0.0, exp(sc[i] - hm[i / CH]), i % CH < n);
    }
    workgroupBarrier();
    if (li < g) {
        var l = 0.0;
        for (var k = 0u; k < n; k++) { l += sc[li * CH + k]; }
        ml[base + li] = vec2<f32>(hm[li], l);
    }
    var acc: array<f32, G>;
    for (var h = 0u; h < G; h++) { acc[h] = 0.0; }
    let vo = kh * 128u + li;
    var k = 0u;
    // Four independent loads in flight per step.
    for (; k + 4u <= n; k += 4u) {
        let v0 = vc[kslot[k] * kvd + vo];
        let v1 = vc[kslot[k + 1u] * kvd + vo];
        let v2 = vc[kslot[k + 2u] * kvd + vo];
        let v3 = vc[kslot[k + 3u] * kvd + vo];
        for (var h = 0u; h < G; h++) {
            let w = h * CH + k;
            acc[h] += sc[w] * v0 + sc[w + 1u] * v1 + sc[w + 2u] * v2 + sc[w + 3u] * v3;
        }
    }
    for (; k < n; k++) {
        let v = vc[kslot[k] * kvd + vo];
        for (var h = 0u; h < G; h++) { acc[h] += sc[h * CH + k] * v; }
    }
    for (var h = 0u; h < G; h++) { part[(base + h) * 128u + li] = acc[h]; }
}
"#;

/// Split-key attention, part 2: merges the chunks of each (row, query head).
pub const ATTN_COMBINE: &str = r#"
struct P { hq: u32, hkv: u32, nch: u32, _a: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read> part: array<f32>;
@group(0) @binding(2) var<storage, read> ml: array<vec2<f32>>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let t = wg.y;
    let g = p.hq / p.hkv;
    let kh = h / g;
    let hi = h % g;
    // One pass with a running maximum; four chunks per step keep loads in flight.
    // Empty chunks have (max, sum) = (-1e30, 0) and never wrote `part`: they are
    // dropped by value, not just by weight.
    let b0 = ((t * p.hkv + kh) * p.nch) * g + hi;
    var mx = -1e30;
    var l = 0.0;
    var acc = 0.0;
    var c = 0u;
    for (; c + 4u <= p.nch; c += 4u) {
        let i0 = b0 + c * g;
        let e0 = ml[i0];
        let e1 = ml[i0 + g];
        let e2 = ml[i0 + 2u * g];
        let e3 = ml[i0 + 3u * g];
        let a0 = part[i0 * 128u + li];
        let a1 = part[(i0 + g) * 128u + li];
        let a2 = part[(i0 + 2u * g) * 128u + li];
        let a3 = part[(i0 + 3u * g) * 128u + li];
        let nm = max(max(mx, max(e0.x, e1.x)), max(e2.x, e3.x));
        let r = exp(mx - nm);
        let w0 = select(0.0, exp(e0.x - nm), e0.y > 0.0);
        let w1 = select(0.0, exp(e1.x - nm), e1.y > 0.0);
        let w2 = select(0.0, exp(e2.x - nm), e2.y > 0.0);
        let w3 = select(0.0, exp(e3.x - nm), e3.y > 0.0);
        l = l * r + e0.y * w0 + e1.y * w1 + e2.y * w2 + e3.y * w3;
        acc = acc * r + select(0.0, a0 * w0, e0.y > 0.0) + select(0.0, a1 * w1, e1.y > 0.0)
            + select(0.0, a2 * w2, e2.y > 0.0) + select(0.0, a3 * w3, e3.y > 0.0);
        mx = nm;
    }
    for (; c < p.nch; c++) {
        let i = b0 + c * g;
        let e = ml[i];
        let nm = max(mx, e.x);
        let r = exp(mx - nm);
        let w = select(0.0, exp(e.x - nm), e.y > 0.0);
        l = l * r + e.y * w;
        acc = acc * r + select(0.0, part[i * 128u + li] * w, e.y > 0.0);
        mx = nm;
    }
    o[(t * p.hq + h) * 128u + li] = acc / l;
}
"#;

/// The experts of each row from its router logits (`ops::moe`): the `k` largest of the first
/// `e` (ties to the lower index, largest first) into `ids [row][k]`, the softmax of their
/// logits (times the expert's factor `esc[id]` with `flags & 1`) into `wts [row][k]`, and the
/// sigmoid of logit `e` (the shared expert's gate, with `flags & 2`; else 0) into
/// `wts [rows * k + row]`. One workgroup per row.
pub const MOE_ROUTE: &str = "struct P { e: u32, k: u32, cols: u32, rows: u32, flags: u32, _a: u32, _b: u32, _c: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> ids: array<u32>;
@group(0) @binding(1) var<storage, read_write> wts: array<f32>;
@group(0) @binding(2) var<storage, read> l: array<f32>;
@group(0) @binding(3) var<storage, read> esc: array<f32>;
var<workgroup> val: array<f32, 1024>;
var<workgroup> rv: array<f32, 256>;
var<workgroup> ri: array<u32, 256>;
var<workgroup> sv: array<f32, 64>;
var<workgroup> si: array<u32, 64>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row = wg.y;
    let low = bitcast<f32>(0xff800000u);
    for (var i = li; i < p.e; i += 256u) { val[i] = l[row * p.cols + i]; }
    workgroupBarrier();
    for (var j = 0u; j < p.k; j++) {
        var bv = low;
        var bi = 0xffffffffu;
        for (var i = li; i < p.e; i += 256u) {
            let v = val[i];
            if (v > bv) { bv = v; bi = i; }
        }
        rv[li] = bv;
        ri[li] = bi;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s >>= 1u) {
            if (li < s) {
                let ov = rv[li + s];
                let oi = ri[li + s];
                if (ov > rv[li] || (ov == rv[li] && oi < ri[li])) { rv[li] = ov; ri[li] = oi; }
            }
            workgroupBarrier();
        }
        if (li == 0u) {
            sv[j] = rv[0];
            si[j] = ri[0];
            val[ri[0]] = low;
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        var sum = 0.0;
        for (var j = 0u; j < p.k; j++) { sum += exp(sv[j] - sv[0]); }
        for (var j = 0u; j < p.k; j++) {
            ids[row * p.k + j] = si[j];
            let f = select(1.0, esc[si[j]], (p.flags & 1u) != 0u);
            wts[row * p.k + j] = exp(sv[j] - sv[0]) / sum * f;
        }
        var gate = 0.0;
        if ((p.flags & 2u) != 0u) { gate = 1.0 / (1.0 + exp(-l[row * p.cols + p.e])); }
        wts[p.rows * p.k + row] = gate;
    }
}
";

/// `out [row] = wts[rows * k + row] * shared[row] + sum_j wts[row][j] * y[row * k + j]` (the
/// first term with `shared`); with `perm` the pairs' rows of `y` are `pinv[pair]` (the tiles of
/// `MOE_TILES` laid end to end).
pub const MOE_COMBINE: &str =
    "struct P { h: u32, k: u32, rows: u32, has_sh: u32, perm: u32, _a: u32, _b: u32, _c: u32 }
var<immediate> p: P;
@group(0) @binding(4) var<storage, read> pinv: array<u32>;
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> wts: array<f32>;
@group(0) @binding(3) var<storage, read> sh: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let row = gid.y;
    if (c >= p.h) { return; }
    var v = 0.0;
    if (p.has_sh == 1u) { v = wts[p.rows * p.k + row] * sh[row * p.h + c]; }
    for (var j = 0u; j < p.k; j++) {
        let pr = row * p.k + j;
        let yr = select(pr, pinv[pr], p.perm == 1u);
        v += wts[pr] * y[yr * p.h + c];
    }
    out[row * p.h + c] = v;
}
";

/// The pairs of a pass grouped by expert for the integer GEMM (`ops::moe::moe_gemm`), in
/// entries of 32 rows: an expert's first pairs in big tiles of `{B}` entries (as many as
/// fill), the rest in entries of their own. The big tiles take entries `0 ..` (`tab[0]` of
/// them), the other entries are counted down from entry `p.ne - 1` (`tab[1]` of them; at
/// most `p.ne` entries in all with `p.ne` = pairs / 32 + experts). Entry `j` is at `2 + 33 j`:
/// its expert, then 32 pairs (`0xffffffff` past the expert's last). `pinv [pair]` is the
/// pair's row (`32 j + slot`). The order of the pairs within an expert is that of the
/// atomics; each row's results do not depend on it. One workgroup, at most 1024 experts.
pub fn moe_tiles_gemm(big: usize) -> String {
    MOE_TILES_GEMM.replace("{BR}", &(32 * big).to_string()).replace("{B}", &big.to_string())
}

const MOE_TILES_GEMM: &str = "struct P { e: u32, pairs: u32, ne: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> tab: array<u32>;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> pinv: array<u32>;
var<workgroup> cnt: array<atomic<u32>, 1024>;
var<workgroup> tot: array<u32, 1024>;
var<workgroup> boff: array<u32, 1024>;
var<workgroup> soff: array<u32, 1024>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
    for (var e = li; e < p.e; e += 256u) { atomicStore(&cnt[e], 0u); }
    workgroupBarrier();
    for (var i = li; i < p.pairs; i += 256u) { atomicAdd(&cnt[ids[i]], 1u); }
    workgroupBarrier();
    for (var e = li; e < p.e; e += 256u) {
        let n = atomicLoad(&cnt[e]);
        tot[e] = n;
        boff[e] = n / {BR}u;
        soff[e] = (n % {BR}u + 31u) / 32u;
        atomicStore(&cnt[e], 0u);
    }
    workgroupBarrier();
    if (li == 0u) {
        var ab = 0u;
        var as_ = 0u;
        for (var e = 0u; e < p.e; e++) {
            let b = boff[e];
            let c = soff[e];
            boff[e] = ab;
            soff[e] = as_;
            ab += b;
            as_ += c;
        }
        tab[0] = ab;
        tab[1] = as_;
    }
    workgroupBarrier();
    for (var i = li; i < p.pairs; i += 256u) {
        let e = ids[i];
        let s = atomicAdd(&cnt[e], 1u);
        let nb = (tot[e] / {BR}u) * {BR}u;
        let j = select(p.ne - 1u - soff[e] - (s - nb) / 32u, boff[e] * {B}u + s / 32u, s < nb);
        tab[2u + j * 33u] = e;
        tab[3u + j * 33u + s % 32u] = i;
        pinv[i] = j * 32u + s % 32u;
    }
    // (the slots past an expert's last pair)
    for (var e = li; e < p.e; e += 256u) {
        let n = tot[e];
        if (n % 32u != 0u) {
            let j = p.ne - 1u - soff[e] - (n % {BR}u) / 32u;
            for (var s = n % 32u; s < 32u; s++) { tab[3u + j * 33u + s] = 0xffffffffu; }
        }
    }
}
";

/// The (token, expert) pairs of a pass grouped by expert into tiles of `{T}` (`ops::moe`):
/// `tab[0]` the number of tiles, then per tile its expert and `{T}` pairs in order of pair
/// (`0xffffffff` past the expert's last), and `pinv [pair]` the pair's row in the tiles laid
/// end to end. One workgroup, for at most 1024 experts; the experts of up to 8192 pairs are
/// read from workgroup memory, more from `ids`.
pub const MOE_TILES: &str = "struct P { e: u32, pairs: u32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> tab: array<u32>;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> pinv: array<u32>;
var<workgroup> wid: array<u32, 8192>;
var<workgroup> off: array<u32, 1024>;

fn expert(i: u32) -> u32 { return select(ids[i], wid[i], p.pairs <= 8192u); }

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
    for (var i = li; i < min(p.pairs, 8192u); i += 256u) { wid[i] = ids[i]; }
    workgroupBarrier();
    for (var e = li; e < p.e; e += 256u) {
        var n = 0u;
        for (var i = 0u; i < p.pairs; i++) { n += select(0u, 1u, expert(i) == e); }
        off[e] = (n + {T1}u) / {T}u;
    }
    workgroupBarrier();
    if (li == 0u) {
        var acc = 0u;
        for (var e = 0u; e < p.e; e++) {
            let c = off[e];
            off[e] = acc;
            acc += c;
        }
        tab[0] = acc;
    }
    workgroupBarrier();
    for (var e = li; e < p.e; e += 256u) {
        var tile = off[e];
        var slot = 0u;
        for (var i = 0u; i < p.pairs; i++) {
            if (expert(i) == e) {
                if (slot == 0u) { tab[1u + tile * {T2}u] = e; }
                tab[2u + tile * {T2}u + slot] = i;
                pinv[i] = tile * {T}u + slot;
                slot++;
                if (slot == {T}u) { slot = 0u; tile++; }
            }
        }
        if (slot > 0u) {
            for (; slot < {T}u; slot++) { tab[2u + tile * {T2}u + slot] = 0xffffffffu; }
        }
    }
}
";
