//! Qwen4's kernels (WGSL): the hyper-connections, the PLE layer and the indexed attention. Each
//! follows `opokay_model::cpu_qwen4` (which `tests/qwen4.rs` checks against HF); the tests of
//! `tests/qwen4_vs_cpu.rs` check these against it.
//!
//! Row metadata (`rmeta`): `(position, KV slot, page-table offset, 0)` per row; `qrows`:
//! `(state slot, first row of the row's run, run, 0)` per row; `runs`: `(first row, rows,
//! state slot, 0)` per run.

/// `y[r] = x[r]` repeated `n` times, `[rows, n * cols]` (the residual streams, started from the
/// embeddings).
pub const REPEAT_COLS: &str = r#"
struct P { cols: u32, n: u32, total: u32, _a: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = gid.y * nw.x * 256u + gid.x;
    if (idx >= p.total) { return; }
    let wide = p.cols * p.n;
    let r = idx / wide;
    y[idx] = x[r * p.cols + idx % p.cols];
}
"#;

/// RMSNorm of each group of `h` values of a row on its own, scaled by `1 + w` (`w` as long as the
/// row). One workgroup per (group, row).
pub const GROUP_NORM: &str = r#"
struct P { h: u32, eps: f32, wide: u32, _a: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let at = wg.y * p.wide + wg.x * p.h;
    let wat = wg.x * p.h;
    var s = 0.0;
    for (var i = li; i < p.h; i += 128u) { let v = x[at + i]; s += v * v; }
    red[li] = s;
    workgroupBarrier();
    for (var st = 64u; st > 0u; st >>= 1u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let r = 1.0 / sqrt(red[0] / f32(p.h) + p.eps);
    for (var i = li; i < p.h; i += 128u) {
        y[at + i] = x[at + i] * r * (1.0 + w[wat + i]);
    }
}
"#;

/// In place: mode 0 `silu(v / hc)`, 1 `sigmoid(v)`, 2 `2 * sigmoid(v / hc)`.
pub const HC_ACT: &str = r#"
struct P { total: u32, mode: u32, hc: f32, _a: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = gid.y * nw.x * 256u + gid.x;
    if (idx >= p.total) { return; }
    var v = x[idx];
    if (p.mode == 0u) {
        v = v / p.hc;
        x[idx] = v / (1.0 + exp(-v));
    } else if (p.mode == 1u) {
        x[idx] = 1.0 / (1.0 + exp(-v));
    } else {
        x[idx] = 2.0 / (1.0 + exp(-(v / p.hc)));
    }
}
"#;

/// `y[r][j] = (sum over streams s of gate[r][s * h + j] * normed[r][s * h + j]) / hc`.
pub const HC_MIX: &str = r#"
struct P { h: u32, hc: u32, total: u32, _a: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> normed: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = gid.y * nw.x * 256u + gid.x;
    if (idx >= p.total) { return; }
    let r = idx / p.h;
    let j = idx % p.h;
    let wide = p.h * p.hc;
    var s = 0.0;
    for (var k = 0u; k < p.hc; k++) {
        let at = r * wide + k * p.h + j;
        s += gate[at] * normed[at];
    }
    y[idx] = s / f32(p.hc);
}
"#;

/// `out[r][s * h + j] = res[r][s * h + j] + y[r][j] * inject[r][s]`.
pub const HC_COMBINE: &str = r#"
struct P { h: u32, hc: u32, total: u32, _a: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@group(0) @binding(1) var<storage, read> res: array<f32>;
@group(0) @binding(2) var<storage, read> y: array<f32>;
@group(0) @binding(3) var<storage, read> inject: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = gid.y * nw.x * 256u + gid.x;
    if (idx >= p.total) { return; }
    let wide = p.h * p.hc;
    let r = idx / wide;
    let c = idx % wide;
    out[idx] = res[idx] + y[r * p.h + c % p.h] * inject[r * p.hc + c / p.h];
}
"#;

/// The PLE layer's gate, one workgroup per (stream, row): with `kn = norm(key)` and `qn =
/// norm(res)` over the stream's `h` values, `a = kn . qn / sqrt(h)`, then `sqrt(|a|)` with a's sign
/// (|a| at least 1e-6) through a sigmoid, and `gated = sigmoid(..) * value`; also `gated`
/// normed (the convolution's input).
pub const PLE_GATE: &str = r#"
struct P { h: u32, eps: f32, wide: u32, _a: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> gated: array<f32>;
@group(0) @binding(1) var<storage, read_write> normed: array<f32>;
@group(0) @binding(2) var<storage, read> key: array<f32>;
@group(0) @binding(3) var<storage, read> value: array<f32>;
@group(0) @binding(4) var<storage, read> res: array<f32>;
@group(0) @binding(5) var<storage, read> wk: array<f32>;
@group(0) @binding(6) var<storage, read> wq: array<f32>;
@group(0) @binding(7) var<storage, read> wc: array<f32>;
var<workgroup> red: array<f32, 128>;

fn reduce(li: u32, v: f32) -> f32 {
    red[li] = v;
    workgroupBarrier();
    for (var st = 64u; st > 0u; st >>= 1u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let s = wg.x;
    let r = wg.y;
    let at = r * p.wide + s * p.h;
    let wat = s * p.h;
    let vat = r * p.h;
    var sk = 0.0;
    var sq = 0.0;
    for (var i = li; i < p.h; i += 128u) {
        let a = key[at + i];
        let b = res[at + i];
        sk += a * a;
        sq += b * b;
    }
    let rk = 1.0 / sqrt(reduce(li, sk) / f32(p.h) + p.eps);
    let rq = 1.0 / sqrt(reduce(li, sq) / f32(p.h) + p.eps);
    var d = 0.0;
    for (var i = li; i < p.h; i += 128u) {
        d += (key[at + i] * rk * (1.0 + wk[wat + i])) * (res[at + i] * rq * (1.0 + wq[wat + i]));
    }
    var a = reduce(li, d) / sqrt(f32(p.h));
    var sgn = 0.0;
    if (a > 0.0) { sgn = 1.0; } else if (a < 0.0) { sgn = -1.0; }
    a = sqrt(max(abs(a), 1e-6)) * sgn;
    let sg = 1.0 / (1.0 + exp(-a));
    var sv = 0.0;
    for (var i = li; i < p.h; i += 128u) {
        let g = sg * value[vat + i];
        gated[at + i] = g;
        sv += g * g;
    }
    let rg = 1.0 / sqrt(reduce(li, sv) / f32(p.h) + p.eps);
    for (var i = li; i < p.h; i += 128u) {
        normed[at + i] = gated[at + i] * rg * (1.0 + wc[wat + i]);
    }
}
"#;

/// `out = res + gated + silu(conv)`, the causal depthwise convolution (kernel `kern`, taps `dil`
/// rows apart) over the run's rows of `normed` after the `hist = (kern - 1) * dil` rows of its
/// state (`st`: `[slot][hist][wide]`).
/// The PLE convolution state after each of the first `maxck` rows of each run, for a rollback
/// to one of them (before [`PLE_STATE`] moves the state to the run's end): one workgroup row
/// per (run, row), `ck[(run * maxck + row) * hist + k]` = row `row + 1 + k` of the state and the run.
pub const PLE_CKPT: &str = r#"
struct P { wide: u32, hist: u32, maxck: u32, _a: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> ck: array<f32>;
@group(0) @binding(1) var<storage, read> st: array<f32>;
@group(0) @binding(2) var<storage, read> normed: array<f32>;
@group(0) @binding(3) var<storage, read> runs: array<vec4<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= p.wide) { return; }
    let ri = gid.y / p.maxck;
    let j = gid.y % p.maxck;
    let run = runs[ri];
    if (j >= run.y) { return; }
    for (var k = 0u; k < p.hist; k++) {
        let e = j + 1u + k;
        var v: f32;
        if (e < p.hist) { v = st[(run.z * p.hist + e) * p.wide + c]; }
        else { v = normed[(run.x + e - p.hist) * p.wide + c]; }
        ck[(gid.y * p.hist + k) * p.wide + c] = v;
    }
}
"#;

pub const PLE_CONV: &str = r#"
struct P { wide: u32, kern: u32, dil: u32, total: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@group(0) @binding(1) var<storage, read> res: array<f32>;
@group(0) @binding(2) var<storage, read> gated: array<f32>;
@group(0) @binding(3) var<storage, read> normed: array<f32>;
@group(0) @binding(4) var<storage, read> st: array<f32>;
@group(0) @binding(5) var<storage, read> cw: array<f32>;
@group(0) @binding(6) var<storage, read> qrows: array<vec4<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let idx = gid.y * nw.x * 256u + gid.x;
    if (idx >= p.total) { return; }
    let r = idx / p.wide;
    let c = idx % p.wide;
    let m = qrows[r];
    let t = r - m.y;
    let hist = (p.kern - 1u) * p.dil;
    var acc = 0.0;
    for (var j = 0u; j < p.kern; j++) {
        let i = hist + t - (p.kern - 1u - j) * p.dil;
        var v: f32;
        if (i < hist) { v = st[(m.x * hist + i) * p.wide + c]; } else { v = normed[(m.y + i - hist) * p.wide + c]; }
        acc += cw[c * p.kern + j] * v;
    }
    out[idx] = res[idx] + (gated[idx] + acc / (1.0 + exp(-acc)));
}
"#;

/// The convolution's state after a pass: the last `hist` rows of [state, the run's rows].
pub const PLE_STATE: &str = r#"
struct P { wide: u32, hist: u32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> st: array<f32>;
@group(0) @binding(1) var<storage, read> normed: array<f32>;
@group(0) @binding(2) var<storage, read> runs: array<vec4<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= p.wide) { return; }
    let run = runs[gid.y];
    var tmp: array<f32, 32>;
    for (var k = 0u; k < p.hist; k++) {
        let e = run.y + k;
        if (e < p.hist) { tmp[k] = st[(run.z * p.hist + e) * p.wide + c]; }
        else { tmp[k] = normed[(run.x + e - p.hist) * p.wide + c]; }
    }
    for (var k = 0u; k < p.hist; k++) {
        st[(run.z * p.hist + k) * p.wide + c] = tmp[k];
    }
}
"#;

/// The indexer's per-row work, one workgroup per (head, row) with the key as head `ih`: a query
/// head is normed (`1 + qn`) and rotated (RoPE on the leading `2 * half` dimensions, as
/// `QK_PREP`), the key is kept raw in the layer's `ik` arena at the row's KV slot.
pub const IDX_PREP: &str = r#"
struct P { ih: u32, id: u32, eps: f32, half: u32, max_pos: u32, _a: u32, _b: u32, _c: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> iq: array<f32>;
@group(0) @binding(1) var<storage, read_write> ik: array<f32>;
@group(0) @binding(2) var<storage, read> iqk: array<f32>;
@group(0) @binding(3) var<storage, read> qn: array<f32>;
@group(0) @binding(4) var<storage, read> rope: array<f32>;
@group(0) @binding(5) var<storage, read> rmeta: array<vec4<u32>>;
var<workgroup> red: array<f32, 128>;
var<workgroup> row: array<f32, 256>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let hh = wg.x;
    let r = wg.y;
    let m = rmeta[r];
    let src = (r * (p.ih + 1u) + hh) * p.id;
    if (hh == p.ih) {
        for (var i = li; i < p.id; i += 128u) { ik[m.y * p.id + i] = iqk[src + i]; }
        return;
    }
    var s = 0.0;
    for (var i = li; i < p.id; i += 128u) { let v = iqk[src + i]; row[i] = v; s += v * v; }
    red[li] = s;
    workgroupBarrier();
    for (var st = 64u; st > 0u; st >>= 1u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let rr = 1.0 / sqrt(red[0] / f32(p.id) + p.eps);
    for (var i = li; i < p.id; i += 128u) { row[i] = row[i] * rr * (1.0 + qn[i]); }
    workgroupBarrier();
    let tab = m.x * p.half;
    let sin0 = p.max_pos * p.half;
    for (var i = li; i < p.id; i += 128u) {
        var out = row[i];
        if (i < p.half) {
            out = row[i] * rope[tab + i] - row[i + p.half] * rope[sin0 + tab + i];
        } else if (i < 2u * p.half) {
            let k = i - p.half;
            out = row[i] * rope[tab + k] + row[k] * rope[sin0 + tab + k];
        }
        iq[(r * p.ih + hh) * p.id + i] = out;
    }
}
"#;

/// The pooled key of each group of `ratio` positions a pass completes, per (group, run): the mean
/// of the group's raw keys, normed (`1 + kn`) and rotated to the group's first position, kept in
/// `pk` at `(slot of the first position / ratio) * id`.
pub const IDX_POOL: &str = r#"
struct P { id: u32, ratio: u32, eps: f32, half: u32, max_pos: u32, page: u32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> pk: array<f32>;
@group(0) @binding(1) var<storage, read> ik: array<f32>;
@group(0) @binding(2) var<storage, read> kn: array<f32>;
@group(0) @binding(3) var<storage, read> rope: array<f32>;
@group(0) @binding(4) var<storage, read> rmeta: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> pages: array<u32>;
@group(0) @binding(6) var<storage, read> runs: array<vec4<u32>>;
var<workgroup> red: array<f32, 128>;
var<workgroup> row: array<f32, 256>;

fn slot_of(pt: u32, pos: u32) -> u32 {
    return pages[pt + pos / p.page] * p.page + pos % p.page;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let run = runs[wg.y];
    let first = rmeta[run.x].x;
    let last = rmeta[run.x + run.y - 1u].x;
    let g = first / p.ratio + wg.x;
    if (g >= (last + 1u) / p.ratio) { return; }
    let pt = rmeta[run.x].z;
    var s = 0.0;
    for (var i = li; i < p.id; i += 128u) {
        var mean = 0.0;
        for (var k = 0u; k < p.ratio; k++) {
            mean += ik[slot_of(pt, g * p.ratio + k) * p.id + i];
        }
        mean = mean / f32(p.ratio);
        row[i] = mean;
        s += mean * mean;
    }
    red[li] = s;
    workgroupBarrier();
    for (var st = 64u; st > 0u; st >>= 1u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let rr = 1.0 / sqrt(red[0] / f32(p.id) + p.eps);
    for (var i = li; i < p.id; i += 128u) { row[i] = row[i] * rr * (1.0 + kn[i]); }
    workgroupBarrier();
    let pos = g * p.ratio;
    let tab = pos * p.half;
    let sin0 = p.max_pos * p.half;
    let at = (slot_of(pt, pos) / p.ratio) * p.id;
    for (var i = li; i < p.id; i += 128u) {
        var out = row[i];
        if (i < p.half) {
            out = row[i] * rope[tab + i] - row[i + p.half] * rope[sin0 + tab + i];
        } else if (i < 2u * p.half) {
            let k = i - p.half;
            out = row[i] * rope[tab + k] + row[k] * rope[sin0 + tab + k];
        }
        pk[at + i] = out;
    }
}
"#;

/// The score of each group complete before a row, for the rows that have more than `nb` of
/// them: `sum over heads of max(iq_h . pooled key, 0) / sqrt(id)`. One workgroup per (128
/// groups, row), for `ih` heads (see [`idx_score`]).
pub const IDX_SCORE: &str = r#"
struct P { ih: u32, id: u32, ratio: u32, nb: u32, stride: u32, page: u32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> sc: array<f32>;
@group(0) @binding(1) var<storage, read> iq: array<f32>;
@group(0) @binding(2) var<storage, read> pk: array<f32>;
@group(0) @binding(3) var<storage, read> rmeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> pages: array<u32>;
var<workgroup> qs: array<f32, 1024>;
var<workgroup> ks: array<f32, 4224>;
var<workgroup> ats: array<u32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r = wg.y;
    let m = rmeta[r];
    let complete = (m.x + 1u) / p.ratio;
    if (complete <= p.nb) { return; }
    for (var i = li; i < p.ih * p.id; i += 128u) { qs[i] = iq[r * p.ih * p.id + i]; }
    let g = wg.x * 128u + li;
    // (the pooled key of each group of the tile; a group past the last one reads the first)
    var at = 0u;
    if (g < complete) {
        let pos = g * p.ratio;
        let slot = pages[m.z + pos / p.page] * p.page + pos % p.page;
        at = (slot / p.ratio) * p.id;
    }
    ats[li] = at;
    // (the keys go through the workgroup memory 32 dimensions at a time, the 128 lanes reading
    // 32 consecutive floats of a key each; a key's row is 33 long, so the lanes' own reads do not
    // meet in a bank)
    DECL
    for (var c = 0u; c < p.id; c += 32u) {
        workgroupBarrier();
        let w = min(32u, p.id - c);
        for (var i = li; i < 128u * w; i += 128u) {
            ks[(i / w) * 33u + i % w] = pk[ats[i / w] + c + i % w];
        }
        workgroupBarrier();
        for (var i = 0u; i < w; i++) {
            let kv = ks[li * 33u + i];
            ACC
        }
    }
    if (g >= complete) { return; }
    sc[r * p.stride + g] = (SUM) / sqrt(f32(p.id));
}
"#;

/// [`IDX_SCORE`] for `ih` indexer heads (at most 4; the loop over them written out).
pub fn idx_score(ih: usize) -> String {
    assert!((1..=4).contains(&ih), "indexer score for {ih} heads");
    let each = |f: &dyn Fn(usize) -> String, sep: &str| (0..ih).map(f).collect::<Vec<_>>().join(sep);
    IDX_SCORE
        .replace("DECL", &each(&|h| format!("var d{h} = 0.0;"), " "))
        .replace("ACC", &each(&|h| format!("d{h} += qs[{h}u * p.id + c + i] * kv;"), "\n            "))
        .replace("SUM", &each(&|h| format!("max(d{h}, 0.0)"), " + "))
}

/// The `nb` best groups of each row with more than `nb` complete ones, in ascending order (a tie
/// goes to the lower group), as `sel[r * nb + i]`. The scores are not negative: the bits of an f32
/// order them. The `nb`-th largest is found 8 bits at a time with a histogram, then the groups
/// above it and the first of those equal to it (as many as are missing) are written in order
/// through two scans of 256.
pub const IDX_SELECT: &str = r#"
struct P { nb: u32, ratio: u32, stride: u32, _a: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> sel: array<u32>;
@group(0) @binding(1) var<storage, read> sc: array<f32>;
@group(0) @binding(2) var<storage, read> rmeta: array<vec4<u32>>;
var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> scan: array<u32, 256>;
var<workgroup> pick: array<u32, 2>;

fn scan256(li: u32, v: u32) -> u32 {
    scan[li] = v;
    workgroupBarrier();
    for (var off = 1u; off < 256u; off <<= 1u) {
        var x = scan[li];
        if (li >= off) { x += scan[li - off]; }
        workgroupBarrier();
        scan[li] = x;
        workgroupBarrier();
    }
    return scan[li];
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r = wg.y;
    let complete = (rmeta[r].x + 1u) / p.ratio;
    if (complete <= p.nb) { return; }
    let base = r * p.stride;
    var prefix = 0u;
    var rem = p.nb;
    for (var rd = 0u; rd < 4u; rd++) {
        let shift = 24u - 8u * rd;
        atomicStore(&hist[li], 0u);
        workgroupBarrier();
        for (var g = li; g < complete; g += 256u) {
            let key = bitcast<u32>(sc[base + g]);
            var hit = true;
            if (rd > 0u) { hit = (key >> (shift + 8u)) == prefix; }
            if (hit) { atomicAdd(&hist[(key >> shift) & 255u], 1u); }
        }
        workgroupBarrier();
        if (li == 0u) {
            var acc = 0u;
            var b = 255u;
            loop {
                let c = atomicLoad(&hist[b]);
                if (acc + c >= rem || b == 0u) { break; }
                acc += c;
                b -= 1u;
            }
            pick[0] = b;
            pick[1] = rem - acc;
        }
        workgroupBarrier();
        prefix = (prefix << 8u) | pick[0];
        rem = pick[1];
        workgroupBarrier();
    }
    // (`prefix` is the nb-th largest key; `rem` of the groups equal to it are taken, the first)
    var base_eq = 0u;
    var base_sel = 0u;
    for (var c0 = 0u; c0 < complete; c0 += 256u) {
        let g = c0 + li;
        var e = 0u;
        var a = 0u;
        if (g < complete) {
            let key = bitcast<u32>(sc[base + g]);
            if (key == prefix) { e = 1u; }
            if (key > prefix) { a = 1u; }
        }
        let eq_incl = scan256(li, e);
        let eq_total = scan[255];
        workgroupBarrier();
        var flag = a;
        if (e == 1u && base_eq + (eq_incl - 1u) < rem) { flag = 1u; }
        let f_incl = scan256(li, flag);
        let f_total = scan[255];
        workgroupBarrier();
        if (flag == 1u) { sel[r * p.nb + base_sel + f_incl - 1u] = g; }
        base_eq += eq_total;
        base_sel += f_total;
    }
}
"#;

/// The indexed attention of each (KV head, row), for the `G` query heads that share the KV head:
/// the row's keys are all of its positions when it has at most `nb` complete groups, else the
/// positions of its `nb` selected groups (`sel`) and of the group it is in. The keys go in chunks of
/// 256, a lane scoring one key for the `G` heads (the key is read once), then each head's running
/// maximum (a tree of 32 lanes), the weights, and the values (lane `d` accumulates dimension `d` of
/// the `G` outputs: a value is read once); then the output gate `sigmoid(gate)` (the second half of
/// each head's `[q, gate]` row of `qa`). `HD <= 256`, `G <= 8`. The loops over the heads are written
/// out (see [`crate::qwen::shaders::attention`]).
pub const IDX_ATTN: &str = r#"
struct P { nh: u32, nkv: u32, ratio: u32, nb: u32, scale: f32, page: u32, splits: u32, _b: u32 }
var<immediate> p: P;
const HD: u32 = HDu;
const G: u32 = Gu;
const GPV: u32 = GPVu;
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: KVTYPE;
@group(0) @binding(3) var<storage, read> vc: KVTYPE;
@group(0) @binding(4) var<storage, read> qa: array<f32>;
@group(0) @binding(5) var<storage, read> sel: array<u32>;
@group(0) @binding(6) var<storage, read> rmeta: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read> pages: array<u32>;
var<workgroup> qs: array<vec4<f32>, QSLEN>;
var<workgroup> sc: array<vec4<f32>, SCLEN>;
var<workgroup> slots: array<u32, 256>;
var<workgroup> red: array<f32, 256>;

KV_READ

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    KVH
    let r = wg.y;
    let m = rmeta[r];
    let h0 = kvh * G;
    let kvd = p.nkv * HD;
    let len = m.x + 1u;
    let complete = len / p.ratio;
    var n = len;
    if (complete > p.nb) { n = p.nb * p.ratio + len - complete * p.ratio; }
    for (var i = li; i < G * HD / 4u; i += 256u) {
        let b = (r * p.nh + h0) * HD + i * 4u;
        qs[i] = vec4<f32>(q[b], q[b + 1u], q[b + 2u], q[b + 3u]);
    }
    workgroupBarrier();
    STATE
    CHUNKS
    for (var ck = c_lo; ck < c_hi; ck += 256u) {
        let j = ck + li;
        if (j < n) {
            var pos = j;
            if (complete > p.nb) {
                if (j < p.nb * p.ratio) { pos = sel[r * p.nb + j / p.ratio] * p.ratio + j % p.ratio; }
                else { pos = complete * p.ratio + (j - p.nb * p.ratio); }
            }
            let slot = pages[m.z + pos / p.page] * p.page + pos % p.page;
            slots[li] = slot;
            let base = slot * kvd + kvh * HD;
            DOT_INIT
            for (var i = 0u; i < HD; i += 8u) {
                let kk0 = vec4<f32>(read_k(base + i), read_k(base + i + 2u));
                let kk1 = vec4<f32>(read_k(base + i + 4u), read_k(base + i + 6u));
                DOT_ACC0
                DOT_ACC1
            }
            SC_STORE
        } else {
            slots[li] = 0u;
            SC_INVALID
        }
        workgroupBarrier();
        // (each head's maximum over the chunk: a tree over 32 lanes)
        if (li < G * 32u) {
            let hh = li / 32u;
            var v = -3.0e38;
            for (var k = 0u; k < 8u; k++) { v = max(v, sc[(li % 32u + 32u * k) * GPV + hh / 4u][hh % 4u]); }
            red[li] = v;
        }
        workgroupBarrier();
        for (var s = 16u; s > 0u; s >>= 1u) {
            if (li < G * 32u && li % 32u < s) { red[li] = max(red[li], red[li + s]); }
            workgroupBarrier();
        }
        RESCALE
        // (the weights, by the lane that scored the key)
        WEIGHTS
        workgroupBarrier();
        if (li < HD) {
            // (4 keys at a time, their values read first; the keys past the last have no weight)
            let jn = min(256u, n - ck);
            for (var j0 = 0u; j0 < jn; j0 += 4u) {
                let v0 = read_v(slots[j0] * kvd + kvh * HD + li);
                let v1 = read_v(slots[j0 + 1u] * kvd + kvh * HD + li);
                let v2 = read_v(slots[j0 + 2u] * kvd + kvh * HD + li);
                let v3 = read_v(slots[j0 + 3u] * kvd + kvh * HD + li);
                ACCUM0
                ACCUM1
                ACCUM2
                ACCUM3
            }
        }
        workgroupBarrier();
    }
    if (li < HD) {
        OUTPUT
    }
}
"#;

/// The merge of the parts of [`IDX_ATTN`]'s split form: a (KV head, row) per workgroup, the
/// part of each of `splits` ranges of keys (per head: `[acc (HD), max, sum]`) put together by the
/// maxima, then the output gate as there.
pub const IDX_MERGE: &str = r#"
struct P { nh: u32, nkv: u32, splits: u32, hd: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read> part: array<f32>;
@group(0) @binding(2) var<storage, read> qa: array<f32>;
const G: u32 = Gu;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let kvh = wg.x;
    let r = wg.y;
    if (li >= p.hd) { return; }
    let w = p.hd + 2u;
    for (var h = 0u; h < G; h++) {
        var mx = -3.0e38;
        for (var s = 0u; s < p.splits; s++) {
            mx = max(mx, part[((r * p.nkv + kvh) * p.splits + s) * G * w + h * w + p.hd]);
        }
        var l = 0.0;
        var a = 0.0;
        for (var s = 0u; s < p.splits; s++) {
            let at = ((r * p.nkv + kvh) * p.splits + s) * G * w + h * w;
            let c = exp(part[at + p.hd] - mx);
            l += part[at + p.hd + 1u] * c;
            a += part[at + li] * c;
        }
        let gv = qa[((r * p.nh + kvh * G + h) * 2u + 1u) * p.hd + li];
        o[(r * p.nh + kvh * G + h) * p.hd + li] = a / l * (1.0 / (1.0 + exp(-gv)));
    }
}
"#;

/// [`IDX_MERGE`] for `g` query heads per KV head.
pub fn idx_merge(g: usize) -> String {
    IDX_MERGE.replace("Gu", &format!("{g}u"))
}

/// [`IDX_ATTN`] for a head size, `g` query heads per KV head, and KV arenas in f32 or in f16 pairs
/// (as `qk_prep`). `split`: a workgroup takes one of `p.splits` ranges of a (KV head, row)'s keys
/// and writes its part for [`IDX_MERGE`] (few rows, so few workgroups, otherwise).
pub fn idx_attn(hd: usize, g: usize, f16: bool, split: bool) -> String {
    assert!((1..=8).contains(&g) && hd <= 256 && hd.is_multiple_of(8), "indexed attention for {g} heads of {hd}");
    // (the scores of a key as `gpv` vec4s, a head to a component)
    let gpv = g.div_ceil(4);
    let at = |h: usize| format!("sc[li * {gpv}u + {}u].{}", h / 4, ["x", "y", "z", "w"][h % 4]);
    let each = |f: &dyn Fn(usize) -> String| (0..g).map(f).collect::<Vec<_>>().join("\n");
    // (the weights of the key `k` of 4 of the chunk, and its value `v{k}`, into the heads' sums)
    let accum = |k: usize| {
        format!(
            "{}\n                {}",
            (0..gpv)
                .map(|c| format!("let wv{k}_{c} = sc[(j0 + {k}u) * {gpv}u + {c}u];"))
                .collect::<Vec<_>>()
                .join("\n                "),
            each(&|h| format!(
                "let w{k}_{h} = wv{k}_{}.{}; a{h} += w{k}_{h} * v{k}; l{h} += w{k}_{h};",
                h / 4,
                ["x", "y", "z", "w"][h % 4]
            ))
        )
    };
    let src = IDX_ATTN
        .replace("HDu", &format!("{hd}u"))
        .replace("Gu", &format!("{g}u"))
        .replace("QSLEN", &(g * hd / 4).to_string())
        .replace("SCLEN", &(256 * gpv).to_string())
        .replace("GPVu", &format!("{gpv}u"))
        .replace("STATE", &each(&|h| format!("var m{h} = -3.0e38; var l{h} = 0.0; var a{h} = 0.0;")))
        .replace("DOT_INIT", &each(&|h| format!("var d{h} = 0.0;")))
        .replace("DOT_ACC0", &each(&|h| format!("d{h} += dot(qs[{h}u * (HD / 4u) + i / 4u], kk0);")))
        .replace("DOT_ACC1", &each(&|h| format!("d{h} += dot(qs[{h}u * (HD / 4u) + i / 4u + 1u], kk1);")))
        .replace("SC_STORE", &each(&|h| format!("{} = d{h} * p.scale;", at(h))))
        .replace("SC_INVALID", &each(&|h| format!("{} = -3.0e38;", at(h))))
        .replace(
            "RESCALE",
            &each(&|h| {
                format!(
                    "let mn{h} = max(m{h}, red[{h}u * 32u]);\n        let c{h} = exp(m{h} - mn{h});\n        a{h} *= c{h}; l{h} *= c{h}; m{h} = mn{h};"
                )
            }),
        )
        .replace("WEIGHTS", &each(&|h| format!("{0} = exp({0} - m{h});", at(h))))
        .replace("ACCUM0", &accum(0))
        .replace("ACCUM1", &accum(1))
        .replace("ACCUM2", &accum(2))
        .replace("ACCUM3", &accum(3))
        .replace("KVH", if split { "let kvh = wg.x / p.splits;\n    let sp = wg.x % p.splits;" } else { "let kvh = wg.x;" })
        .replace(
            "CHUNKS",
            if split {
                "let nchunk = (n + 255u) / 256u;\n    let c_lo = (sp * nchunk / p.splits) * 256u;\n    let c_hi = min(n, ((sp + 1u) * nchunk / p.splits) * 256u);"
            } else {
                "let c_lo = 0u;\n    let c_hi = n;"
            },
        )
        .replace(
            "OUTPUT",
            &each(&|h| {
                if split {
                    format!(
                        "let at{h} = ((r * p.nkv + kvh) * p.splits + sp) * G * (HD + 2u) + {h}u * (HD + 2u);\n        o[at{h} + li] = a{h};\n        if (li == 0u) {{ o[at{h} + HD] = m{h}; o[at{h} + HD + 1u] = l{h}; }}"
                    )
                } else {
                    format!(
                        "let gv{h} = qa[((r * p.nh + h0 + {h}u) * 2u + 1u) * HD + li];\n        o[(r * p.nh + h0 + {h}u) * HD + li] = a{h} / l{h} * (1.0 / (1.0 + exp(-gv{h})));"
                    )
                }
            }),
        );
    if f16 {
        src.replace("KVTYPE", "array<u32>").replace(
            "KV_READ",
            "fn read_k(i: u32) -> vec2<f32> { return unpack2x16float(kc[i / 2u]); }
fn read_v(i: u32) -> f32 { let v = unpack2x16float(vc[i / 2u]); if ((i & 1u) == 0u) { return v.x; } return v.y; }",
        )
    } else {
        src.replace("KVTYPE", "array<f32>").replace(
            "KV_READ",
            "fn read_k(i: u32) -> vec2<f32> { return vec2<f32>(kc[i], kc[i + 1u]); }
fn read_v(i: u32) -> f32 { return vc[i]; }",
        )
    }
}
