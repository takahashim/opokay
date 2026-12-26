//! The WGSL kernels of the qwen35 layers (f32 throughout). Their arithmetic follows the CPU
//! reference (`opokay_model::cpu`) term by term; only the order of the sums differs.
//!
//! Row metadata (`MetaBuf::Rows`): `(position, kv slot, page-table offset, 0)` per row.
//! DeltaNet metadata: `QwRows[row] = (state slot, first row of its run, 0, 0)` and
//! `QwRuns[run] = (first row, rows, state slot, 0)`, a run being the rows of one sequence.

/// Causal depthwise convolution (kernel `kern`) over the state's last `kern - 1` inputs and
/// the pass's rows, then SiLU. One lane per (channel, row); reads the state, which
/// `CONV_STATE` updates afterwards. Rows `< ckrows` of each run also write the window after
/// them to `ck` (`[run][row < stride][cd][kern - 1]`, the checkpoints of a verification).
pub const CONV: &str = r#"
struct P { cd: u32, kern: u32, ckrows: u32, stride: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> st: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read> rows: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> ck: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch = gid.x;
    let r = gid.y;
    if (ch >= p.cd) { return; }
    let info = rows[r];
    let i = r - info.y;
    let hist = p.kern - 1u;
    if (i < p.ckrows) {
        for (var m = 0u; m < hist; m++) {
            let e = i + 1u + m;
            var v: f32;
            if (e < hist) { v = st[(info.x * p.cd + ch) * hist + e]; } else { v = x[(info.y + e - hist) * p.cd + ch]; }
            ck[((info.z * p.stride + i) * p.cd + ch) * hist + m] = v;
        }
    }
    var s = 0.0;
    for (var j = 0u; j < p.kern; j++) {
        let m = i + j;
        var e: f32;
        if (m < hist) { e = st[(info.x * p.cd + ch) * hist + m]; } else { e = x[(info.y + m - hist) * p.cd + ch]; }
        s += w[ch * p.kern + j] * e;
    }
    y[r * p.cd + ch] = s / (1.0 + exp(-s));
}
"#;

/// The convolution state after a run: the last `kern - 1` inputs of each channel. One lane
/// per (channel, run).
pub const CONV_STATE: &str = r#"
struct P { cd: u32, kern: u32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> st: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> runs: array<vec4<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch = gid.x;
    if (ch >= p.cd) { return; }
    let run = runs[gid.y];
    let hist = p.kern - 1u;
    let base = (run.z * p.cd + ch) * hist;
    // (in place: entry `m` takes entry `m + rows` of [state, inputs], which is later)
    for (var m = 0u; m < hist; m++) {
        let e = m + run.y;
        var v: f32;
        if (e < hist) { v = st[base + e]; } else { v = x[(run.x + e - hist) * p.cd + ch]; }
        st[base + m] = v;
    }
}
"#;

/// L2 normalisation of the q and k heads of the convolution's output (q also scaled by
/// `1/sqrt(dk)`): `y[row][head]` with the `nk` q heads, then the `nk` k heads. One
/// workgroup per (head, row).
pub const L2NORM: &str = r#"
struct P { cd: u32, nk: u32, dk: u32, scale: f32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let hh = wg.x;
    let r = wg.y;
    // (q heads at 0, k heads at nk * dk: head hh starts at hh * dk either way)
    let src = r * p.cd + hh * p.dk;
    var s = 0.0;
    for (var i = li; i < p.dk; i += 128u) { let v = x[src + i]; s += v * v; }
    red[li] = s;
    workgroupBarrier();
    for (var st = 64u; st > 0u; st >>= 1u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let f = 1.0 / sqrt(red[0] + 1e-6);
    let dst = (r * 2u * p.nk + hh) * p.dk;
    for (var i = li; i < p.dk; i += 128u) {
        var v = x[src + i] * f;
        if (hh < p.nk) { v = v * p.scale; }
        y[dst + i] = v;
    }
}
"#;

/// The gates of each (row, value head): `exp(g)` with `g = a_neg * softplus(a + dt_bias)`,
/// and `beta = sigmoid(b)`, from the rows `[b (nv) | a (nv)]`.
pub const GATES: &str = r#"
struct P { nv: u32, _a: u32, _b: u32, _c: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> gb: array<f32>;
@group(0) @binding(1) var<storage, read> ba: array<f32>;
@group(0) @binding(2) var<storage, read> a_neg: array<f32>;
@group(0) @binding(3) var<storage, read> dt: array<f32>;

// log(1 + y), accurate for small y.
fn log1p(y: f32) -> f32 {
    let u = 1.0 + y;
    if (u == 1.0) { return y; }
    return log(u) * y / (u - 1.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = gid.x;
    let r = gid.y;
    if (h >= p.nv) { return; }
    let b = ba[r * 2u * p.nv + h];
    let x = ba[r * 2u * p.nv + p.nv + h] + dt[h];
    var sp = x;
    if (x <= 20.0) { sp = log1p(exp(x)); }
    let g = a_neg[h] * sp;
    let o = (r * p.nv + h) * 2u;
    gb[o] = exp(g);
    gb[o + 1u] = 1.0 / (1.0 + exp(-b));
}
"#;

/// The gated RMSNorm of each (row, value head): `o * rsqrt(mean(o²) + eps) * w * silu(z)` (Qwen4:
/// `sigmoid(z)`).
pub const GATED_NORM: &str = r#"
struct P { nv: u32, dv: u32, eps: f32, sigmoid: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> o: array<f32>;
@group(0) @binding(2) var<storage, read> z: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = (wg.y * p.nv + wg.x) * p.dv;
    var s = 0.0;
    for (var i = li; i < p.dv; i += 128u) { let v = o[base + i]; s += v * v; }
    red[li] = s;
    workgroupBarrier();
    for (var st = 64u; st > 0u; st >>= 1u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let r = 1.0 / sqrt(red[0] / f32(p.dv) + p.eps);
    for (var i = li; i < p.dv; i += 128u) {
        let zv = z[base + i];
        var gate = zv / (1.0 + exp(-zv));
        if (p.sigmoid != 0u) { gate = 1.0 / (1.0 + exp(-zv)); }
        y[base + i] = o[base + i] * r * w[i] * gate;
    }
}
"#;

/// The delta rule over the rows of each run, one workgroup per (value head, run, block of
/// `COLS` state columns), the head's 128x128 state in registers: lane `li` holds column
/// `li % COLS` of its block for key rows `[r0, r0 + ROWS)`, `r0 = (li / COLS) * ROWS`, so
/// the `G = 256 / COLS` lanes of a column sum its dot products in workgroup memory (in the
/// order of the row groups). The columns of a head are independent. `S *= exp(g);
/// delta = (v - Sᵀk) * beta; S += k deltaᵀ; o = Sᵀq`. The loops over a lane's entries are
/// written out (see [`recurrence`]).
const RECURRENCE: &str = r#"
struct P { nv: u32, nk: u32, tiled: u32, cd: u32, vofs: u32, ckrows: u32, stride: u32, _c: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read_write> s: array<f32>;
@group(0) @binding(2) var<storage, read> qk: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
@group(0) @binding(4) var<storage, read> gb: array<f32>;
@group(0) @binding(5) var<storage, read> runs: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> ck: array<f32>;

const COLS: u32 = COLSu;
const ROWS: u32 = ROWSu;

var<workgroup> sk: array<vec4<f32>, 32>;
var<workgroup> sq: array<vec4<f32>, 32>;
var<workgroup> part: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x / (128u / COLS);
    let run = runs[wg.y];
    let kh = select(h / (p.nv / p.nk), h % p.nk, p.tiled != 0u);
    let lc = li % COLS;
    let j = (wg.x % (128u / COLS)) * COLS + lc;
    let r0 = (li / COLS) * ROWS;
    let c0 = r0 / 4u;
    let base = (run.z * p.nv + h) * 16384u;
    var st: array<f32, ROWS>;
    LOAD
    let n = run.y;
    for (var t = 0u; t < n; t++) {
        let r = run.x + t;
        let kq = (r * 2u * p.nk + kh) * 32u;
        let kk = (r * 2u * p.nk + p.nk + kh) * 32u;
        if (li < 32u) { sk[li] = qk[kk + li]; } else if (li < 64u) { sq[li - 32u] = qk[kq + li - 32u]; }
        let hv = r * p.nv + h;
        let decay = gb[hv * 2u];
        let beta = gb[hv * 2u + 1u];
        let vj = x[r * p.cd + p.vofs + h * 128u + j];
        workgroupBarrier();
        var acc = 0.0;
        var kc: vec4<f32>;
        var qc: vec4<f32>;
        DECAY_DOT
        part[li] = acc;
        workgroupBarrier();
        let delta = (vj - (SUM)) * beta;
        var oa = 0.0;
        UPDATE_OUT
        workgroupBarrier();
        part[li] = oa;
        workgroupBarrier();
        if (li < COLS) {
            o[hv * 128u + j] = SUM;
        }
        // (a checkpoint: the state after this row, `[run][row < stride][nv][128][128]`)
        if (t < p.ckrows) {
            let cb = ((wg.y * p.stride + t) * p.nv + h) * 16384u;
            CKPT
        }
    }
    STORE
}
"#;

/// State columns per workgroup of [`recurrence`]: 32 on Apple GPUs, where a head's 128 in
/// one workgroup leave most of the GPU idle (0.8B, M2: 100 -> 40 µs a decode step, 1.59 ->
/// 0.76 ms a 512-row pass; 64 columns 73 µs / 1.00 ms, 16 columns 42 µs / 0.85 ms, HISTORY
/// 8.78); 128 elsewhere (not measured on the 780M). One width for every pass, so that a row's
/// state does not depend on the pass (the sums of a column go by the row groups).
pub fn recurrence_cols(caps: &crate::device::DeviceCaps) -> usize {
    if caps.vendor == crate::device::Vendor::Apple { 32 } else { 128 }
}

/// [`RECURRENCE`] with `cols` state columns per workgroup (128, 64 or 32), the loops over a
/// lane's entries written out: indexed by a loop variable, Mesa turns each access to the
/// register array into a chain of selects (HISTORY 8.1). With 128 columns, two row groups of
/// 64 rows (the kernel of HISTORY 8.1).
pub fn recurrence(cols: usize) -> String {
    assert!(matches!(cols, 16 | 32 | 64 | 128), "{cols} columns");
    let groups = 256 / cols;
    let rows = 128 / groups;
    let lines = |f: &dyn Fn(usize) -> String| (0..rows).map(f).collect::<Vec<_>>().join("\n        ");
    let sum = (0..groups).map(|g| format!("part[lc + {}u]", g * cols)).collect::<Vec<_>>().join(" + ");
    RECURRENCE
        .replace("COLSu", &format!("{cols}u"))
        .replace("ROWSu", &format!("{rows}u"))
        .replace("SUM", &sum)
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
        .replace("CKPT", &lines(&|i| format!("ck[cb + (r0 + {i}u) * 128u + j] = st[{i}];")))
}

/// Per-head RMSNorm (`1 + w`) and half-split RoPE on the leading `2 * half` dimensions, for
/// the q heads (from rows `[q, gate]` per head) and the k heads; writes q to `qo` and the
/// row's K and V to its KV slot. One workgroup per (head, row), `head_dim <= 256`. The RoPE
/// table is `[cos | sin][max_pos][half]`. See [`qk_prep`] for the KV in f16.
const QK_PREP: &str = r#"
// `plain` 1: no q / k norm (Qwen2); `qw`: the width of a head's row of q in head sizes (2: query and
// gate, 1: the query alone).
struct P { nh: u32, nkv: u32, hd: u32, eps: f32, half: u32, max_pos: u32, plain: u32, qw: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> qo: array<f32>;
@group(0) @binding(1) var<storage, read_write> kc: array<f32>;
@group(0) @binding(2) var<storage, read_write> vc: array<f32>;
@group(0) @binding(3) var<storage, read> qa: array<f32>;
@group(0) @binding(4) var<storage, read> ka: array<f32>;
@group(0) @binding(5) var<storage, read> va: array<f32>;
@group(0) @binding(6) var<storage, read> qn: array<f32>;
@group(0) @binding(7) var<storage, read> kn: array<f32>;
@group(0) @binding(8) var<storage, read> rope: array<f32>;
@group(0) @binding(9) var<storage, read> rmeta: array<vec4<u32>>;
var<workgroup> red: array<f32, 256>;
var<workgroup> row: array<f32, 256>;
KV_SHARED

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let hh = wg.x;
    let r = wg.y;
    let m = rmeta[r];
    let is_q = hh < p.nh;
    let kh = hh - select(p.nh, 0u, is_q);
    var src: u32;
    if (is_q) { src = (r * p.nh + hh) * p.qw * p.hd; } else { src = (r * p.nkv + kh) * p.hd; }
    var s = 0.0;
    for (var i = li; i < p.hd; i += 256u) {
        var v: f32;
        if (is_q) { v = qa[src + i]; } else { v = ka[src + i]; }
        row[i] = v;
        s += v * v;
    }
    red[li] = s;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let rr = 1.0 / sqrt(red[0] / f32(p.hd) + p.eps);
    if (p.plain == 0u) {
        for (var i = li; i < p.hd; i += 256u) {
            var w: f32;
            if (is_q) { w = qn[i]; } else { w = kn[i]; }
            row[i] = row[i] * rr * (1.0 + w);
        }
    }
    workgroupBarrier();
    let tab = m.x * p.half;
    let sin0 = p.max_pos * p.half;
    let kvd = p.nkv * p.hd;
    for (var i = li; i < p.hd; i += 256u) {
        var out = row[i];
        if (i < p.half) {
            out = row[i] * rope[tab + i] - row[i + p.half] * rope[sin0 + tab + i];
        } else if (i < 2u * p.half) {
            let k = i - p.half;
            out = row[i] * rope[tab + k] + row[k] * rope[sin0 + tab + k];
        }
        if (is_q) {
            qo[(r * p.nh + hh) * p.hd + i] = out;
        } else {
            KV_WRITE
        }
    }
    KV_PACK
}
"#;

/// [`QK_PREP`] with the KV arena in f32, or with `f16` in pairs of f16 per u32 (each lane writes
/// one pair, from workgroup memory: two lanes writing halves of a u32 would race).
pub fn qk_prep(f16: bool) -> String {
    if !f16 {
        return QK_PREP
            .replace("KV_SHARED", "")
            .replace(
                "KV_WRITE",
                "let at = m.y * kvd + kh * p.hd + i;\n            kc[at] = out;\n            vc[at] = va[src + i];",
            )
            .replace("KV_PACK", "");
    }
    QK_PREP
        .replace("var<storage, read_write> kc: array<f32>;", "var<storage, read_write> kc: array<u32>;")
        .replace("var<storage, read_write> vc: array<f32>;", "var<storage, read_write> vc: array<u32>;")
        .replace("KV_SHARED", "var<workgroup> kout: array<f32, 256>;\nvar<workgroup> vout: array<f32, 256>;")
        .replace("KV_WRITE", "kout[i] = out;\n            vout[i] = va[src + i];")
        .replace(
            "KV_PACK",
            "workgroupBarrier();
    if (!is_q) {
        let base = (m.y * kvd + kh * p.hd) / 2u;
        for (var i = li; i < p.hd / 2u; i += 256u) {
            kc[base + i] = pack2x16float(vec2<f32>(kout[2u * i], kout[2u * i + 1u]));
            vc[base + i] = pack2x16float(vec2<f32>(vout[2u * i], vout[2u * i + 1u]));
        }
    }",
        )
}

/// Causal GQA attention of each (KV head, group of up to `R` rows of one sequence) for the `G`
/// query heads that share the KV head, over the sequence in the paged arena, `KC` keys per step
/// with an online softmax, then the output gate `sigmoid(gate)` (the second half of each head's
/// `[q, gate]` rows). The rows of a group share the loads of the keys and values (a
/// verification's rows read the same KV: HISTORY 8.79). Lane `li` scores dimensions `sl + 8 i`
/// of key `li / 8` (`sl = li % 8`) for every (row, head) and accumulates output dimension `li`;
/// `head_dim = HD <= 256`. The loops over the rows and heads are written out (see
/// [`attention`]).
///
/// A row's keys may be split over `nsplit` workgroups (`wg.x = kvh * nsplit + split`), `span`
/// keys each (or its own span, `row_span`): each one then writes its unnormalised output and
/// its (max, sum) per head, and [`ATTN_COMBINE`] merges them. The groups are `cpr` per run
/// (`QwRuns`: `wg.y = run * cpr + c`, rows `R c ..` of the run). A workgroup steps over the
/// union of its rows' keys of the split in the same chunks of 32 as a row alone (they start at
/// the same key, `first` in split 0 and a multiple of 32 after), a row's keys outside its own
/// range masked: a chunk with none of a row's keys leaves its sums as they were, so that a row
/// comes out the same, bit for bit, whatever rows it is grouped with.
const ATTENTION: &str = r#"
struct P { nh: u32, nkv: u32, nsplit: u32, scale: f32, span: u32, first: u32, cpr: u32, gated: u32 }
var<immediate> p: P;
const G: u32 = {G}u;
const R: u32 = {R}u;
const GR: u32 = {GR}u;
const HD: u32 = {HD}u;
const SL: u32 = {SL}u;
const KC: u32 = 32u;
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read> qa: array<f32>;
@group(0) @binding(5) var<storage, read> rmeta: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> pages: array<u32>;
@group(0) @binding(7) var<storage, read_write> po: array<f32>;
@group(0) @binding(8) var<storage, read_write> pml: array<f32>;
@group(0) @binding(9) var<storage, read> runs: array<vec4<u32>>;
var<workgroup> qs: array<f32, {GRHD}>;
var<workgroup> part: array<f32, {GR256}>;
var<workgroup> pw: array<f32, {GRKC}>;
var<workgroup> corr: array<f32, {GR}>;
var<workgroup> mst: array<f32, {GR}>;
var<workgroup> lst: array<f32, {GR}>;
var<workgroup> rk0: array<u32, {R}>;
var<workgroup> rk1: array<u32, {R}>;
var<workgroup> slots: array<u32, 32>;

// Keys per split: `span`, or with 0 the row's own (its `keys` in about 256 / nkv splits of at
// least 256, as the host splits a pass of one row): the row's splits are then those it has
// alone, whatever the other rows of the pass (the extra splits are empty, weighted 0).
fn row_span(span: u32, keys: u32, nkv: u32) -> u32 {
    if (span > 0u) { return span; }
    let ns = max(1u, min((256u + nkv - 1u) / nkv, (keys + 255u) / 256u));
    return (((keys + ns - 1u) / ns + 31u) / 32u) * 32u;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let kvh = wg.x / p.nsplit;
    let sp = wg.x % p.nsplit;
    let run = runs[wg.y / p.cpr];
    let c = wg.y % p.cpr;
    if (run.y <= c * R) { return; }
    let r0 = run.x + c * R;
    let nr = min(R, run.y - c * R);
    let mz = rmeta[r0].z;
    let kvd = p.nkv * HD;
    let koff = kvh * HD;
    let h0 = kvh * G;
    for (var i = li; i < GR * HD; i += 256u) {
        let ri = i / (G * HD);
        var x = 0.0;
        if (ri < nr) { x = q[((r0 + ri) * p.nh + h0) * HD + i % (G * HD)]; }
        qs[i] = x;
    }
    if (li < GR) { mst[li] = -3.0e38; lst[li] = 0.0; }
    // (each row's keys of this split, and the union of them)
    var g0 = 0xffffffffu;
    var g1 = 0u;
    for (var ri = 0u; ri < R; ri++) {
        var k0 = 0u;
        var k1 = 0u;
        if (ri < nr) {
            let len = rmeta[r0 + ri].x + 1u;
            let span = row_span(p.span, len, p.nkv);
            k0 = max(sp * span, p.first);
            k1 = min(len, sp * span + span);
        }
        if (k0 < k1) { g0 = min(g0, k0); g1 = max(g1, k1); }
        if (li == 0u) { rk0[ri] = k0; rk1[ri] = k1; }
    }
    let key = li / 8u;
    let sl = li % 8u;
    ACC_DECL
    workgroupBarrier();
    for (var c0 = g0; c0 < g1; c0 += KC) {
        if (li < KC && c0 + li < g1) {
            let j = c0 + li;
            slots[li] = pages[mz + j / 128u] * 128u + j % 128u;
        }
        workgroupBarrier();
        if (c0 + key < g1) {
            let at = slots[key] * kvd + koff;
            DOT_DECL
            KLOOP
            DOT_STORE
        }
        workgroupBarrier();
        for (var e = li; e < KC * GR; e += 256u) {
            let k = e / GR;
            let j = e % GR;
            let ri = j / G;
            var sv = -3.0e38;
            if (c0 + k >= rk0[ri] && c0 + k < rk1[ri]) {
                var d = 0.0;
                for (var t = 0u; t < 8u; t++) { d += part[(k * 8u + t) * GR + j]; }
                sv = d * p.scale;
            }
            pw[j * KC + k] = sv;
        }
        workgroupBarrier();
        if (li < GR) {
            let ri = li / G;
            var mx = mst[li];
            for (var k = 0u; k < KC; k++) { mx = max(mx, pw[li * KC + k]); }
            var sum = 0.0;
            for (var k = 0u; k < KC; k++) {
                var e = 0.0;
                if (c0 + k >= rk0[ri] && c0 + k < rk1[ri]) { e = exp(pw[li * KC + k] - mx); }
                pw[li * KC + k] = e;
                sum += e;
            }
            let cr = exp(mst[li] - mx);
            corr[li] = cr;
            lst[li] = lst[li] * cr + sum;
            mst[li] = mx;
        }
        workgroupBarrier();
        if (li < HD) {
            ACC_SCALE
            let cnt = min(KC, g1 - c0);
            for (var k = 0u; k < cnt; k++) {
                let vi = slots[k] * kvd + koff + li;
                let vv = VREAD;
                ACC_ADD
            }
        }
        workgroupBarrier();
    }
    if (p.nsplit == 1u) {
        if (li < HD) {
            OUT
        }
    } else {
        // (partials of row r, KV head kvh, split sp: [rows][nkv][nsplit][G] heads)
        if (li < HD) {
            PARTIAL
        }
        if (li < GR) {
            let ri = li / G;
            if (ri < nr) {
                let at = (((r0 + ri) * p.nkv + kvh) * p.nsplit + sp) * G + li % G;
                pml[at * 2u] = mst[li];
                pml[at * 2u + 1u] = lst[li];
            }
        }
    }
}
"#;

/// Workgroup memory of [`attn_tile`]: K of 32 keys (head size 256) and their slots.
pub const ATTN_TILE_BYTES: u32 = 32 * 256 * 4 + 32 * 4;

/// Causal attention of a tile of up to 32 rows (consecutive positions of one sequence,
/// `MetaBuf::Tiles`) for one query head, over its sequence's keys in the paged arena, 32
/// keys at a time. Lane `li` takes row `li / 8` and the vec4 `s, s + 8, .., s + 56` (`s =
/// li % 8`) of its query and output, in registers: a row's 8 lanes read 128 contiguous bytes
/// at a time (with a lane's vec4 side by side, they read 128 bytes apart: 8-way bank
/// conflicts in workgroup memory, 8 cache lines per load in the arena). K goes to workgroup memory and serves every
/// row of the tile; a lane's partial dot products are summed over its row's 8 lanes by
/// subgroup shuffles, so every lane has its row's 32 scores (in registers: the loops over the
/// keys are written out). V is read from the arena, a row's 8 lanes reading a key's 256 values
/// in order (the other rows read the same). Online softmax per row, then the output gate.
/// Keys before `first` are skipped (the MTP head's position 0). Needs subgroups of 8 lanes or
/// more.
const ATTN_TILE: &str = r#"
struct P { nh: u32, nkv: u32, first: u32, scale: f32 }
var<immediate> p: P;
const HD: u32 = 256u;
const BC: u32 = 32u;
@group(0) @binding(0) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kc: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vc: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> qa: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> rmeta: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> pages: array<u32>;
@group(0) @binding(7) var<storage, read> tiles: array<vec4<u32>>;
var<workgroup> ks: array<vec4<f32>, 2048>;
var<workgroup> slots: array<u32, 32>;

// Keys per split: `span`, or with 0 the row's own (its `keys` in about 256 / nkv splits of at
// least 256, as the host splits a pass of one row): the row's splits are then those it has
// alone, whatever the other rows of the pass (the extra splits are empty, weighted 0).
fn row_span(span: u32, keys: u32, nkv: u32) -> u32 {
    if (span > 0u) { return span; }
    let ns = max(1u, min((256u + nkv - 1u) / nkv, (keys + 255u) / 256u));
    return (((keys + ns - 1u) / ns + 31u) / 32u) * 32u;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let tile = tiles[wg.x];
    let h = wg.y;
    let row = li / 8u;
    let sub = li % 8u;
    let n = tile.y;
    let live = row < n;
    let r = tile.x + min(row, n - 1u);
    let pos = rmeta[r].x;
    let pt = rmeta[tile.x].z;
    let len = rmeta[tile.x + n - 1u].x + 1u;
    let kvh = h / (p.nh / p.nkv);
    let kvd4 = p.nkv * HD / 4u;
    let koff4 = kvh * HD / 4u + sub;
    let qb = (r * p.nh + h) * (HD / 4u) + sub;
    QLOAD
    var mx = -3.0e38;
    var l = 0.0;
    ACCDECL
    for (var c0 = p.first; c0 < len; c0 += BC) {
        if (li < BC && c0 + li < len) {
            let j = c0 + li;
            slots[li] = pages[pt + j / 128u] * 128u + j % 128u;
        }
        workgroupBarrier();
        // (lane li loads the vec4 sub, sub + 8, .. of key li / 8)
        if (c0 + row < len) {
            let at = slots[row] * kvd4 + koff4;
            for (var e = 0u; e < 8u; e++) { ks[row * 64u + e * 8u + sub] = kv4(kc[at + e * 8u]); }
        }
        workgroupBarrier();
        SCORES
        var cm = mx;
        MAX
        let corr = exp(mx - cm);
        l = l * corr;
        SCALE
        PV
        mx = cm;
        workgroupBarrier();
    }
    if (live) {
        let gb = (r * p.nh + h) * (HD / 2u) + HD / 4u + sub;
        OUT
    }
}
"#;

/// [`ATTN_TILE`] for head size `hd` (256), the loops over a lane's 8 vec4 and over the 32
/// keys of a step written out (scores and accumulators stay in registers), with the KV arena
/// in f32 or f16 pairs (a vec4 of values as a `vec2<u32>`).
pub fn attn_tile(hd: usize, f16: bool) -> String {
    assert_eq!(hd, 256, "the tiled attention is written for head_dim 256");
    let (decl, kv4) = if f16 {
        (
            "array<vec2<u32>>",
            "fn kv4(u: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(u.x), unpack2x16float(u.y)); }",
        )
    } else {
        ("array<vec4<f32>>", "fn kv4(u: vec4<f32>) -> vec4<f32> { return u; }")
    };
    let ind = |n: usize| " ".repeat(n);
    let join = |v: Vec<String>, n: usize| v.join(&format!("\n{}", ind(n)));
    let mut scores = Vec::new();
    for k in 0..32 {
        let dots: Vec<String> = (0..8).map(|i| format!("dot(q{i}, ks[{}u + sub])", k * 64 + i * 8)).collect();
        scores.push(format!("var d{k} = {};", dots.join(" + ")));
        scores.push(format!("d{k} += subgroupShuffleXor(d{k}, 1u);"));
        scores.push(format!("d{k} += subgroupShuffleXor(d{k}, 2u);"));
        scores.push(format!("d{k} += subgroupShuffleXor(d{k}, 4u);"));
        scores
            .push(format!("let s{k} = select(-3.0e38, d{k} * p.scale, live && c0 + {k}u < len && c0 + {k}u <= pos);"));
    }
    let max: Vec<String> = (0..32).map(|k| format!("cm = max(cm, s{k});")).collect();
    let scale: Vec<String> = (0..8).map(|i| format!("a{i} = a{i} * corr;")).collect();
    let mut pv = Vec::new();
    for k in 0..32 {
        pv.push(format!("if (s{k} > -1.0e38) {{"));
        pv.push(format!("    let pk = exp(s{k} - cm);"));
        pv.push("    l += pk;".to_string());
        pv.push(format!("    let vb = slots[{k}u] * kvd4 + koff4;"));
        for i in 0..8 {
            pv.push(format!("    a{i} += pk * kv4(vc[vb + {}u]);", i * 8));
        }
        pv.push("}".to_string());
    }
    let out: Vec<String> = (0..8)
        .map(|i| {
            format!(
                "{{ let g = qa[gb + {j}u]; o[qb + {j}u] = a{i} / l * (vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g))); }}",
                j = i * 8
            )
        })
        .collect();
    ATTN_TILE
        .replace("var<storage, read> kc: array<vec4<f32>>;", &format!("var<storage, read> kc: {decl};\n{kv4}"))
        .replace("var<storage, read> vc: array<vec4<f32>>;", &format!("var<storage, read> vc: {decl};"))
        .replace(
            "QLOAD",
            &join((0..8).map(|i| format!("let q{i} = select(vec4<f32>(0.0), q[qb + {}u], live);", i * 8)).collect(), 4),
        )
        .replace("ACCDECL", &join((0..8).map(|i| format!("var a{i} = vec4<f32>(0.0);")).collect(), 4))
        .replace("SCORES", &join(scores, 8))
        .replace("MAX", &join(max, 8))
        .replace("SCALE", &join(scale, 8))
        .replace("PV", &join(pv, 8))
        .replace("OUT", &join(out, 8))
}

/// Merges the `nsplit` partial attentions of each (head, row) of [`ATTENTION`], then the
/// output gate. One workgroup per (head, row), lane `li` = output dimension.
pub const ATTN_COMBINE: &str = r#"
struct P { nh: u32, nkv: u32, nsplit: u32, hd: u32, gated: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read> po: array<f32>;
@group(0) @binding(2) var<storage, read> pml: array<f32>;
@group(0) @binding(3) var<storage, read> qa: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let r = wg.y;
    if (li >= p.hd) { return; }
    let g = p.nh / p.nkv;
    let kvh = h / g;
    let base = (r * p.nkv + kvh) * p.nsplit;
    var mx = -3.0e38;
    for (var s = 0u; s < p.nsplit; s++) { mx = max(mx, pml[((base + s) * g + h % g) * 2u]); }
    var l = 0.0;
    var acc = 0.0;
    for (var s = 0u; s < p.nsplit; s++) {
        let at = (base + s) * g + h % g;
        let c = exp(pml[at * 2u] - mx);
        l += pml[at * 2u + 1u] * c;
        acc += po[at * p.hd + li] * c;
    }
    var gate = 1.0;
    if (p.gated != 0u) { gate = 1.0 / (1.0 + exp(-qa[(r * p.nh + h) * 2u * p.hd + p.hd + li])); }
    o[(r * p.nh + h) * p.hd + li] = acc / l * gate;
}
"#;

/// [`ATTENTION`] with subgroups of 32 lanes or more: a key's 8 lanes sum their dot products
/// by shuffles (only the sums go to workgroup memory), and the online softmax of a chunk runs
/// on a 32-lane block per (row, head), a lane per key, its maximum and sum by shuffles. The
/// same groups of rows, the same masking.
const ATTENTION_SG: &str = r#"
struct P { nh: u32, nkv: u32, nsplit: u32, scale: f32, span: u32, first: u32, cpr: u32, gated: u32 }
var<immediate> p: P;
const G: u32 = {G}u;
const R: u32 = {R}u;
const GR: u32 = {GR}u;
const HD: u32 = {HD}u;
const SL: u32 = {SL}u;
const KC: u32 = 32u;
const NB: u32 = {NB}u;
// (about this many workgroups split a row's keys: fewer than 256 read faster here, HISTORY 8.79)
const SG_WGS: u32 = {SG_WGS}u;
const GR4: u32 = {GR4}u;
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read> qa: array<f32>;
@group(0) @binding(5) var<storage, read> rmeta: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> pages: array<u32>;
@group(0) @binding(7) var<storage, read_write> po: array<f32>;
@group(0) @binding(8) var<storage, read_write> pml: array<f32>;
@group(0) @binding(9) var<storage, read> runs: array<vec4<u32>>;
var<workgroup> qs: array<vec4<f32>, {GRHD4}>;
var<workgroup> part: array<f32, {GRKC}>;
// (the weights of a chunk's keys, [key][row, head] padded to GR4, read 4 at a time. Scalars,
// not vec4s: lanes write the components of one vec4, and Apple's compiler writes a component as
// a read-modify-write of the whole vector, so the lanes lose each other's)
var<workgroup> pw: array<f32, {PW}>;
var<workgroup> corr: array<f32, {GR}>;
var<workgroup> mst: array<f32, {GR}>;
var<workgroup> lst: array<f32, {GR}>;
var<workgroup> rk0: array<u32, {R}>;
var<workgroup> rk1: array<u32, {R}>;
var<workgroup> slots: array<u32, 32>;

fn row_span(span: u32, keys: u32, nkv: u32) -> u32 {
    if (span > 0u) { return span; }
    let ns = max(1u, min((SG_WGS + nkv - 1u) / nkv, (keys + 255u) / 256u));
    return (((keys + ns - 1u) / ns + 31u) / 32u) * 32u;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let kvh = wg.x / p.nsplit;
    let sp = wg.x % p.nsplit;
    let run = runs[wg.y / p.cpr];
    let c = wg.y % p.cpr;
    if (run.y <= c * R) { return; }
    let r0 = run.x + c * R;
    let nr = min(R, run.y - c * R);
    let mz = rmeta[r0].z;
    let kvd = p.nkv * HD;
    let koff = kvh * HD;
    let h0 = kvh * G;
    for (var i = li; i < GR * HD / 4u; i += 256u) {
        let ri = (4u * i) / (G * HD);
        var x = vec4<f32>(0.0);
        if (ri < nr) {
            let at = ((r0 + ri) * p.nh + h0) * HD + (4u * i) % (G * HD);
            x = vec4<f32>(q[at], q[at + 1u], q[at + 2u], q[at + 3u]);
        }
        qs[i] = x;
    }
    if (li < GR) { mst[li] = -3.0e38; lst[li] = 0.0; }
    var g0 = 0xffffffffu;
    var g1 = 0u;
    for (var ri = 0u; ri < R; ri++) {
        var k0 = 0u;
        var k1 = 0u;
        if (ri < nr) {
            let len = rmeta[r0 + ri].x + 1u;
            let span = row_span(p.span, len, p.nkv);
            k0 = max(sp * span, p.first);
            k1 = min(len, sp * span + span);
        }
        if (k0 < k1) { g0 = min(g0, k0); g1 = max(g1, k1); }
        if (li == 0u) { rk0[ri] = k0; rk1[ri] = k1; }
    }
    let key = li / 8u;
    let sl = li % 8u;
    let half = li / 128u;
    let dl = (li % 128u) * 2u;
    ACC_DECL
    workgroupBarrier();
    for (var c0 = g0; c0 < g1; c0 += KC) {
        if (li < KC && c0 + li < g1) {
            let j = c0 + li;
            slots[li] = pages[mz + j / 128u] * 128u + j % 128u;
        }
        workgroupBarrier();
        {
            // (past the keys, slot 0: read but masked)
            var at = koff;
            if (c0 + key < g1) { at = slots[key] * kvd + koff; }
            DOT_DECL
            KLOOP
            DOT_REDUCE
            if (sl == 0u) {
                DOT_STORE
            }
        }
        workgroupBarrier();
        // (a 32-lane block per (row, head) `j`, a lane per key `k`)
        for (var b = 0u; b < NB; b++) {
            let e = b * 256u + li;
            let j = min(e / KC, GR - 1u);
            let k = e % KC;
            let ri = j / G;
            let inside = c0 + k >= rk0[ri] && c0 + k < rk1[ri];
            var sv = -3.0e38;
            if (inside) { sv = part[k * GR + j] * p.scale; }
            var mx = sv;
            mx = max(mx, subgroupShuffleXor(mx, 16u));
            mx = max(mx, subgroupShuffleXor(mx, 8u));
            mx = max(mx, subgroupShuffleXor(mx, 4u));
            mx = max(mx, subgroupShuffleXor(mx, 2u));
            mx = max(mx, subgroupShuffleXor(mx, 1u));
            let m0 = mst[j];
            let mn = max(m0, mx);
            var ev = 0.0;
            if (inside) { ev = exp(sv - mn); }
            var sum = ev;
            sum += subgroupShuffleXor(sum, 16u);
            sum += subgroupShuffleXor(sum, 8u);
            sum += subgroupShuffleXor(sum, 4u);
            sum += subgroupShuffleXor(sum, 2u);
            sum += subgroupShuffleXor(sum, 1u);
            if (e < KC * GR) {
                let pi = k * GR4 + j;
                pw[pi] = ev;
                if (k == 0u) {
                    let cr = exp(m0 - mn);
                    corr[j] = cr;
                    lst[j] = lst[j] * cr + sum;
                    mst[j] = mn;
                }
            }
        }
        workgroupBarrier();
        {
            // (a lane's 2 dimensions `dl, dl + 1` of the even keys, or of the odd: the halves
            // are summed at the end)
            ACC_SCALE
            let cnt = min(KC, g1 - c0);
            // (the lanes past a head size under 256 have no dimensions)
            if (dl < HD) {
                for (var k = half; k < cnt; k += 2u) {
                    let vi = slots[k] * kvd + koff + dl;
                    let vv = VREAD2;
                    ACC_ADD
                }
            }
        }
        workgroupBarrier();
    }
    // (the odd keys' sums to the even keys' lanes, through `qs`. A lane writes a whole vec4,
    // its neighbour's pair in the upper half: two lanes writing the halves of one vec4 lose each
    // other's on Apple's compiler, as with `pw`)
    HALF_NB
    if (half == 1u && dl < HD) {
        HALF_STORE
    }
    workgroupBarrier();
    if (half == 0u && dl < HD) {
        HALF_ADD
    }
    if (p.nsplit == 1u) {
        if (half == 0u && dl < HD) {
            OUT
        }
    } else {
        if (half == 0u && dl < HD) {
            PARTIAL
        }
        if (li < GR) {
            let ri = li / G;
            if (ri < nr) {
                let at = (((r0 + ri) * p.nkv + kvh) * p.nsplit + sp) * G + li % G;
                pml[at * 2u] = mst[li];
                pml[at * 2u + 1u] = lst[li];
            }
        }
    }
}
"#;

/// The workgroups [`ATTENTION_SG`] splits a decode row's keys over (about; [`ATTENTION`]: 256).
pub const SG_WGS: usize = 96;

/// Workgroup memory of [`attention`] for `g` heads, head size `hd` and groups of `r` rows
/// (`sg`: [`ATTENTION_SG`]).
pub fn attention_bytes(g: usize, hd: usize, r: usize, sg: bool) -> u32 {
    let gr = g * r;
    let part = if sg { gr * 32 } else { gr * 256 };
    // (the weights of a chunk's 32 keys: with subgroups, `GR` rounded up to a multiple of 4 each)
    let pw = if sg { gr.div_ceil(4) * 4 * 32 } else { gr * 32 };
    ((gr * hd + part + pw + 3 * gr + 2 * r + 32) * 4) as u32
}

/// The rows a group of [`attention`] takes (4, or fewer where the workgroup memory is less).
pub fn attention_rows(g: usize, hd: usize, sg: bool, max_workgroup_storage: u32) -> usize {
    [4, 2, 1].into_iter().find(|&r| attention_bytes(g, hd, r, sg) <= max_workgroup_storage).unwrap_or(1)
}

/// [`attention_with`] with the weights `pw` as scalars (what any device runs).
pub fn attention(g: usize, hd: usize, f16: bool, r: usize, sg: bool) -> String {
    attention_with(g, hd, f16, r, sg, true)
}

/// Whether a device's attention reads the weights `pw` as scalars (see [`attention_with`]):
/// Apple's compilers (`Vendor::Apple`, Metal through wgpu or directly) need them.
pub fn scalar_pw(caps: &crate::device::DeviceCaps) -> bool {
    caps.vendor == crate::device::Vendor::Apple
}

/// [`ATTENTION`] for `g` query heads per KV head, head size `hd` (a multiple of 8, at most
/// 256) and groups of up to `r` rows, the loops over the rows and heads written out, with the
/// KV arena in f32 or f16 pairs.
///
/// With `sg`, `scalar_pw` says how the weights of a chunk's keys are held in workgroup memory:
/// as `f32`s (read 4 at a time as scalars), or as `vec4`s that the lanes write a component of
/// each. Apple's compiler writes one component as a read-modify-write of the whole vector, so
/// two lanes writing components of one vec4 lose each other's: it needs the scalars. Elsewhere
/// the vec4s read faster (one 16-byte load in place of four: 0.2% against 1.7% slower than
/// that, on a Radeon 780M, HISTORY 8.85).
pub fn attention_with(g: usize, hd: usize, f16: bool, r: usize, sg: bool, scalar_pw: bool) -> String {
    assert!(hd <= 256 && hd.is_multiple_of(8) && r >= 1);
    // (the f16 subgroup kernel's K loop takes 32 dimensions a step)
    assert!(!(sg && f16) || hd.is_multiple_of(32), "head size {hd} with f16 KV and subgroups: a multiple of 32");
    let gr = g * r;
    let (decl, vread) =
        if f16 { ("array<u32>", "unpack2x16float(vc[vi / 2u])[vi & 1u]") } else { ("array<f32>", "vc[vi]") };
    // (`j` = row * G + head, in the order of `qs`, `part`, `pw` and the sums)
    let each = |f: &dyn Fn(usize) -> String, sep: &str| (0..gr).map(f).collect::<Vec<_>>().join(sep);
    // The dot products over a lane's SL dimensions of its key, which are interleaved with
    // those of the key's other 7 lanes: `sl + 8 i` (in f16 the pairs `2 sl + 16 i`, a u32 at a
    // time; `at` is even, the slot and the head are). (With a lane's dimensions side by side,
    // the 8 lanes of a key read the queries 128 bytes apart: 8-way bank conflicts.)
    let kloop = if f16 {
        format!(
            "for (var i = 0u; i < SL; i += 2u) {{\n                let d = 2u * sl + 8u * i;\n                let kp = unpack2x16float(kc[(at + d) / 2u]);\n                {}\n            }}",
            each(
                &|j| format!("d{j} += qs[{j}u * HD + d] * kp.x + qs[{j}u * HD + d + 1u] * kp.y;"),
                "\n                "
            )
        )
    } else {
        format!(
            "for (var i = 0u; i < SL; i++) {{\n                let d = sl + 8u * i;\n                let kv = kc[at + d];\n                {}\n            }}",
            each(&|j| format!("d{j} += qs[{j}u * HD + d] * kv;"), "\n                ")
        )
    };
    let sgv = |name: &str| -> Option<String> {
        if !sg {
            return None;
        }
        let e2 = |f: &dyn Fn(usize) -> String, sep: &str| (0..gr).map(f).collect::<Vec<_>>().join(sep);
        Some(match name {
            "ACC_DECL" => e2(&|j| format!("var acc{j} = vec2<f32>(0.0);"), "\n    "),
            "ACC_SCALE" => e2(&|j| format!("acc{j} = acc{j} * corr[{j}u];"), "\n            "),
            "HALF_NB" => e2(
                &|j| {
                    format!(
                        "let nb{j} = vec2<f32>(subgroupShuffleXor(acc{j}.x, 1u), subgroupShuffleXor(acc{j}.y, 1u));"
                    )
                },
                "\n    ",
            ),
            "HALF_STORE" => e2(
                &|j| {
                    format!(
                        "if ((li & 1u) == 0u) {{ qs[({j}u * HD + dl) / 4u] = vec4<f32>(acc{j}.x, acc{j}.y, nb{j}.x, nb{j}.y); }}"
                    )
                },
                "\n        ",
            ),
            "HALF_ADD" => e2(
                &|j| {
                    format!(
                        "acc{j} += vec2<f32>(qs[({j}u * HD + dl) / 4u][dl % 4u], qs[({j}u * HD + dl) / 4u][dl % 4u + 1u]);"
                    )
                },
                "\n        ",
            ),
            "PARTIAL" => e2(
                &|j| {
                    let (ri, h) = (j / g, j % g);
                    format!(
                        "if ({ri}u < nr) {{ let pa = ((((r0 + {ri}u) * p.nkv + kvh) * p.nsplit + sp) * G + {h}u) * HD + dl; \
                         po[pa] = acc{j}.x; po[pa + 1u] = acc{j}.y; }}"
                    )
                },
                "\n            ",
            ),
            "OUT" => e2(
                &|j| {
                    let (ri, h) = (j / g, j % g);
                    format!(
                        "if ({ri}u < nr) {{ let rr = r0 + {ri}u; let hh = h0 + {h}u; \
                         for (var t = 0u; t < 2u; t++) {{ var gate = 1.0; \
                         if (p.gated != 0u) {{ gate = 1.0 / (1.0 + exp(-qa[(rr * p.nh + hh) * 2u * HD + HD + dl + t])); }} \
                         o[(rr * p.nh + hh) * HD + dl + t] = acc{j}[t] / lst[{j}u] * gate; }} }}"
                    )
                },
                "\n            ",
            ),
            _ => unreachable!(),
        })
    };
    let (src, store) = if sg {
        (ATTENTION_SG, each(&|j| format!("part[key * GR + {j}u] = d{j};"), "\n                "))
    } else {
        (ATTENTION, each(&|j| format!("part[li * GR + {j}u] = d{j};"), "\n            "))
    };
    let gr4 = gr.div_ceil(4) * 4;
    // ([`ATTENTION_SG`]: the queries in pairs, the weights 4 at a time)
    let (kloop, acc_add) = if !sg {
        (kloop, each(&|j| format!("acc{j} += pw[{j}u * KC + k] * vv;"), "\n                "))
    } else {
        // (f16: a lane's 4 dimensions `32 i + 4 sl ..` at a time, 8 bytes: a key's 8 lanes
        // read 64 contiguous bytes, and the queries' 8 vec4 side by side)
        let kloop = if f16 {
            format!(
                "for (var i = 0u; i < HD / 32u; i++) {{\n                let d = 32u * i + 4u * sl;\n                let kq = kc[(at + d) / 4u];\n                let ka = unpack2x16float(kq.x); let kb = unpack2x16float(kq.y);\n                {}\n            }}",
                each(
                    &|j| format!(
                        "let q{j} = qs[({j}u * HD + d) / 4u]; d{j} += q{j}.x * ka.x + q{j}.y * ka.y + q{j}.z * kb.x + q{j}.w * kb.y;"
                    ),
                    "\n                "
                )
            )
        } else {
            format!(
                "for (var i = 0u; i < SL; i++) {{\n                let d = sl + 8u * i;\n                let kv = kc[at + d];\n                {}\n            }}",
                each(&|j| format!("d{j} += qs[({j}u * HD + d) / 4u][d % 4u] * kv;"), "\n                ")
            )
        };
        let mut add = vec![];
        for q4 in 0..gr4 / 4 {
            add.push(if scalar_pw {
                format!(
                    "let w{q4} = vec4<f32>(pw[k * GR4 + {a}u], pw[k * GR4 + {b}u], pw[k * GR4 + {c}u], pw[k * GR4 + {d}u]);",
                    a = q4 * 4,
                    b = q4 * 4 + 1,
                    c = q4 * 4 + 2,
                    d = q4 * 4 + 3
                )
            } else {
                format!("let w{q4} = pw[k * (GR4 / 4u) + {q4}u];")
            });
            // (vv: the key's 2 values, a vec2)
            for c in 0..4 {
                let j = q4 * 4 + c;
                if j < gr {
                    add.push(format!("acc{j} += w{q4}[{c}] * vv;"));
                }
            }
        }
        (kloop, add.join("\n                "))
    };
    let reduce = each(
        &|j| {
            format!(
                "d{j} += subgroupShuffleXor(d{j}, 1u); d{j} += subgroupShuffleXor(d{j}, 2u); \
                 d{j} += subgroupShuffleXor(d{j}, 4u);"
            )
        },
        "\n            ",
    );
    let kdecl = if sg && f16 { "array<vec2<u32>>" } else { decl };
    let vread2 = if f16 { "unpack2x16float(vc[vi / 2u])" } else { "vec2<f32>(vc[vi], vc[vi + 1u])" };
    let mut src = src.to_string();
    if sg && !scalar_pw {
        src = src
            .replace("var<workgroup> pw: array<f32, {PW}>;", "var<workgroup> pw: array<vec4<f32>, {PW4}>;")
            .replace("pw[pi] = ev;", "pw[pi / 4u][pi % 4u] = ev;");
    }
    for name in ["ACC_DECL", "ACC_SCALE", "HALF_NB", "HALF_STORE", "HALF_ADD", "PARTIAL", "OUT"] {
        if let Some(v) = sgv(name) {
            src = src.replace(name, &v);
        }
    }
    src.replace("VREAD2", vread2)
        .replace("var<storage, read> kc: array<f32>;", &format!("var<storage, read> kc: {kdecl};"))
        .replace("var<storage, read> vc: array<f32>;", &format!("var<storage, read> vc: {decl};"))
        .replace("VREAD", vread)
        .replace("{GRHD4}", &(gr * hd / 4).to_string())
        .replace("{GRHD}", &(gr * hd).to_string())
        .replace("{PW4}", &(32 * gr4 / 4).to_string())
        .replace("{PW}", &(32 * gr4).to_string())
        .replace("{GR4}", &gr4.to_string())
        .replace("{GR256}", &(gr * 256).to_string())
        .replace("{GRKC}", &(gr * 32).to_string())
        .replace("{GR}", &gr.to_string())
        .replace("{NB}", &(gr * 32).div_ceil(256).to_string())
        .replace("{SG_WGS}", &SG_WGS.to_string())
        .replace("{G}", &g.to_string())
        .replace("{R}", &r.to_string())
        .replace("{HD}", &hd.to_string())
        .replace("{SL}", &(hd / 8).to_string())
        .replace("ACC_DECL", &each(&|j| format!("var acc{j} = 0.0;"), "\n    "))
        .replace("DOT_DECL", &each(&|j| format!("var d{j} = 0.0;"), "\n            "))
        .replace("KLOOP", &kloop)
        .replace("DOT_REDUCE", &reduce)
        .replace("DOT_STORE", &store)
        .replace("ACC_SCALE", &each(&|j| format!("acc{j} = acc{j} * corr[{j}u];"), "\n            "))
        .replace("ACC_ADD", &acc_add)
        .replace(
            "PARTIAL",
            &each(
                &|j| {
                    let (ri, h) = (j / g, j % g);
                    format!(
                        "if ({ri}u < nr) {{ po[((((r0 + {ri}u) * p.nkv + kvh) * p.nsplit + sp) * G + {h}u) * HD + li] = acc{j}; }}"
                    )
                },
                "\n            ",
            ),
        )
        .replace(
            "OUT",
            &each(
                &|j| {
                    let (ri, h) = (j / g, j % g);
                    format!(
                        "if ({ri}u < nr) {{ let rr = r0 + {ri}u; let hh = h0 + {h}u; var gate = 1.0; \
                         if (p.gated != 0u) {{ gate = 1.0 / (1.0 + exp(-qa[(rr * p.nh + hh) * 2u * HD + HD + li])); }} \
                         o[(rr * p.nh + hh) * HD + li] = acc{j} / lst[{j}u] * gate; }}"
                    )
                },
                "\n        ",
            ),
        )
}

/// Workgroup memory of [`attn_coop`]: the scores (f32) of the tile's 32 rows and 32 keys, one
/// plane per subgroup (up to 4; also the output tiles at the end and when they are scaled),
/// their probabilities (f16), per row its sum, position and scale, and the flags.
pub const ATTN_COOP_BYTES: u32 = 4 * 32 * 32 * 4 + 32 * 32 * 2 + 3 * 32 * 4 + 3 * 4;

/// The prefill attention of [`ATTN_TILE`] (a tile of up to 32 rows of one sequence, one query
/// head, f16 KV of head size `hd`, 64 to 512) on 16x16x16 cooperative matrices (f16 operands, f32
/// accumulators): `S = Q Kᵀ` and `O += P V` over blocks of 32 keys (HISTORY 8.33).
///
/// - Q goes to `qh` in f16 (binding 8, 32 rows per tile) and is loaded from there as
///   matrices; K and V are loaded as matrices straight from the arena (16 keys of a block are
///   16 consecutive slots of one page: blocks start at multiples of 32, a page holds 128).
///   S and P go through workgroup memory.
/// - One pass over the keys with the rows' running maxima. The accumulators of `O` stay in the
///   subgroups' registers, which cannot be rescaled row by row: where a row's maximum grows by
///   more than e^8 in a block, all of the tile's go through workgroup memory and are scaled
///   there (in practice in the first blocks); otherwise `P = exp(S - max)` is taken against the
///   old maximum (at most e^8, within f16). (A first pass finding the maxima, `S` computed
///   twice, took a third of the time: HISTORY 8.47.)
/// - The loads of the operands, not the products, bound it (a wave64 operand is 32 bytes a
///   lane): each matrix loaded serves two products. The 4 tiles of `S` (2 strips of 16 rows
///   x 2 halves of the keys) are computed by every subgroup over its share of the dimensions
///   (`16 / nsub` chunks of 16, `num_subgroups`: 2 of 64 lanes or 4 of 32 in 128 lanes) into
///   a plane of its own, which the softmax sums; the tiles of `O` go by chunks of 16
///   dimensions, `sg + nsub i` to subgroup `sg`, for both strips.
///
/// Rows past the tile's are zero and not stored; keys before `first` (the MTP head's
/// position 0), past the row's position or past the tile's last row, and with `window` those
/// `window` or more positions before the row's, are masked (the arena's values there are read,
/// finite, and weighted 0). The output gate (`sigmoid` of the second half of a head's `qa`
/// rows) is applied with `gate` (Gemma 4 has none); the arena's slots are `kvd` values apart.
pub fn attn_coop(hd: usize) -> String {
    // (chunks of 16 dimensions; a subgroup's share of them with at least 2 subgroups)
    let (chunks, most) = (hd / 16, hd / 32);
    let mut s = String::from(
        r#"enable f16;
enable wgpu_cooperative_matrix;
struct P { nh: u32, nkv: u32, first: u32, scale: f32, window: u32, kvd: u32, gate: u32, _a: u32 }
var<immediate> p: P;
const HD: u32 = {HD}u;
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f16>;
@group(0) @binding(3) var<storage, read> vc: array<f16>;
@group(0) @binding(4) var<storage, read> qa: array<f32>;
@group(0) @binding(5) var<storage, read> rmeta: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> pages: array<u32>;
@group(0) @binding(7) var<storage, read> tiles: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read_write> qh: array<f16>;
var<workgroup> sb: array<f32, 4096>;  // [subgroup's share of the dimensions][32 rows][32 keys]
var<workgroup> pb: array<f16, 1024>;  // [32 rows][32 keys]
var<workgroup> lrow: array<f32, 32>;
var<workgroup> rpos: array<u32, 32>;
var<workgroup> nsub_s: u32;
var<workgroup> rcorr: array<f32, 32>;
var<workgroup> rflag: atomic<u32>;
var<workgroup> rflag_u: u32;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(subgroup_id) sg: u32, @builtin(num_subgroups) ns: u32,
        @builtin(subgroup_invocation_id) sl: u32, @builtin(subgroup_size) ssz: u32) {
    if (li == 0u) { nsub_s = ns; }
    let nsub = workgroupUniformLoad(&nsub_s);
    let tile = tiles[wg.y];
    let h = wg.x;
    let n = tile.y;
    let kvh = h / (p.nh / p.nkv);
    let kvd = p.kvd;
    let koff = kvh * HD;
    let pt = rmeta[tile.x].z;
    let len = rmeta[tile.x + n - 1u].x + 1u;
    // (with a window, from the first key the tile's first row sees)
    let pos0 = rmeta[tile.x].x;
    let wstart = select(0u, pos0 + 1u - min(p.window, pos0 + 1u), p.window > 0u);
    let start = (max(p.first, wstart) / 32u) * 32u;
    // (the tile's queries in f16 in its own 32 rows of `qh`, rows past the tile's zero)
    let qb = (wg.y * 32u * p.nh + h) * HD;
    let qstride = p.nh * HD;
    for (var i = li; i < 32u * HD; i += 128u) {
        let r = i / HD;
        var v = 0.0;
        if (r < n) { v = q[((tile.x + r) * p.nh + h) * HD + i % HD]; }
        qh[qb + r * qstride + i % HD] = f16(v);
    }
    if (li < 32u) { rpos[li] = select(0u, rmeta[tile.x + li].x, li < n); }
    storageBarrier();
    // (lanes 4 r .. 4 r + 4 take row r of the scores, 8 keys each)
    let row = li / 4u;
    let part = li % 4u;
    var m = -3.0e38;
    var l = 0.0;
    workgroupBarrier();
"#,
    )
    .replace("{HD}", &hd.to_string());
    // The scores of the block's keys into `sb`: tile `u` (strip u / 2, keys 16 (u % 2)) to
    // subgroup u % nsub.
    // The scores of the block: subgroup `sg` takes the dimensions `16 (sg dn ..)` (`dn = 16 /
    // nsub` chunks of 16) for all 4 tiles (2 strips x 2 halves of the keys), each matrix of Q
    // serving both halves and each of K both strips, into its own plane of `sb`.
    let mut scores = String::from(
        r#"
        let dn = {chunks}u / nsub;
        let ja = c0;
        let jb = c0 + 16u;
        let kba = (pages[pt + ja / 128u] * 128u + ja % 128u) * kvd + koff;
        let kbb = (pages[pt + jb / 128u] * 128u + jb % 128u) * kvd + koff;
        var s00 = coop_mat16x16<f32, C>();
        var s01 = coop_mat16x16<f32, C>();
        var s10 = coop_mat16x16<f32, C>();
        var s11 = coop_mat16x16<f32, C>();
        for (var dd = 0u; dd < dn; dd++) {
            let d = (sg * dn + dd) * 16u;
            let q0i = qb + d;
            let q1i = qb + 16u * qstride + d;
            let kai = kba + d;
            let kbi = kbb + d;
            let a0 = coopLoadT<coop_mat16x16<f16, A>>(&qh[q0i], qstride);
            let a1 = coopLoadT<coop_mat16x16<f16, A>>(&qh[q1i], qstride);
            let b0 = coopLoad<coop_mat16x16<f16, B>>(&kc[kai], kvd);
            let b1 = coopLoad<coop_mat16x16<f16, B>>(&kc[kbi], kvd);
            s00 = coopMultiplyAdd(a0, b0, s00);
            s01 = coopMultiplyAdd(a0, b1, s01);
            s10 = coopMultiplyAdd(a1, b0, s10);
            s11 = coopMultiplyAdd(a1, b1, s11);
        }
        let pl = sg * 1024u;"#,
    )
    .replace("{chunks}", &chunks.to_string());
    for (name, off) in [("s00", 0), ("s01", 16), ("s10", 512), ("s11", 528)] {
        scores.push_str(&format!(
            r#"
        {{
            let si = pl + {off}u;
            let cc = {name};
            coopStoreT(cc, &sb[si], 32u);
        }}"#
        ));
    }
    scores.push_str("\n        workgroupBarrier();");
    // Whether key `c0 + k` counts for `row`, and its scaled score.
    let score = r#"let k = part * 8u + e;
            let key = c0 + k;
            let ok = row < n && key >= p.first && key < len && key <= rpos[row] && (p.window == 0u || key + p.window > rpos[row]);
            var sv = 0.0;
            for (var pl = 0u; pl < nsub; pl++) {{ sv += sb[pl * 1024u + row * 32u + k]; }}
            sv *= p.scale;"#;
    // One pass over the keys: per block the rows' maxima; where a row's grows by more than
    // `TAU` the running maximum moves and the rows' sums and outputs are scaled (the outputs
    // through workgroup memory, all of them, when any row of the tile moves: about only in
    // the first blocks); otherwise P is taken against the old maximum (at most e^TAU, in
    // f16's range).
    for i in 0..most {
        s.push_str(&format!("    var o0_{i} = coop_mat16x16<f32, C>();\n    var o1_{i} = coop_mat16x16<f32, C>();\n"));
    }
    s.push_str("    for (var c0 = start; c0 < len; c0 += 32u) {");
    s.push_str(&scores);
    s.push_str(&format!(
        r#"
        var bm = -3.0e38;
        for (var e = 0u; e < 8u; e++) {{
            {score}
            if (ok) {{ bm = max(bm, sv); }}
        }}
        bm = max(bm, subgroupShuffleXor(bm, 1u));
        bm = max(bm, subgroupShuffleXor(bm, 2u));
        var corr = 1.0;
        if (bm > m + {TAU}) {{
            corr = exp(m - bm);
            if (part == 0u && m > -1.0e38) {{ atomicStore(&rflag, 1u); }}
            m = bm;
            l *= corr;
        }}
        if (part == 0u) {{ rcorr[row] = corr; }}
        for (var e = 0u; e < 8u; e++) {{
            {score}
            var pv = 0.0;
            if (ok) {{ pv = exp(sv - m); }}
            l += pv;
            pb[row * 32u + k] = f16(pv);
        }}
        workgroupBarrier();
        if (li == 0u) {{ rflag_u = atomicExchange(&rflag, 0u); }}
        let resc = workgroupUniformLoad(&rflag_u);
"#,
        TAU = "8.0"
    ));
    s.push_str("        if (resc != 0u) {\n");
    for i in 0..most {
        for st in 0..2 {
            s.push_str(&format!(
                r#"            if ({i}u < {chunks}u / nsub) {{
                coopStoreT(o{st}_{i}, &sb[sg * 256u], 16u);
            }}
            workgroupBarrier();
            if ({i}u < {chunks}u / nsub) {{
                for (var c = 0u; c < 8u; c++) {{
                    let e = sl + c * ssz;
                    if (e < 256u) {{ sb[sg * 256u + e] *= rcorr[{st}u * 16u + e / 16u]; }}
                }}
            }}
            workgroupBarrier();
            if ({i}u < {chunks}u / nsub) {{
                o{st}_{i} = coopLoadT<coop_mat16x16<f32, C>>(&sb[sg * 256u], 16u);
            }}
            workgroupBarrier();
"#
            ));
        }
    }
    s.push_str("        }\n");
    // O: the subgroup's chunks of 16 dimensions `dc = sg + nsub i`, for both strips (tiles
    // `o{strip}_{i}`), each matrix of V serving both; P's 4 matrices loaded once a block.
    s.push_str(
        r#"        let va = (pages[pt + ja / 128u] * 128u + ja % 128u) * kvd + koff;
        let vb = (pages[pt + jb / 128u] * 128u + jb % 128u) * kvd + koff;
        let p00i = 0u;
        let p01i = 16u;
        let p10i = 512u;
        let p11i = 528u;
        let p00 = coopLoadT<coop_mat16x16<f16, A>>(&pb[p00i], 32u);
        let p01 = coopLoadT<coop_mat16x16<f16, A>>(&pb[p01i], 32u);
        let p10 = coopLoadT<coop_mat16x16<f16, A>>(&pb[p10i], 32u);
        let p11 = coopLoadT<coop_mat16x16<f16, A>>(&pb[p11i], 32u);
"#,
    );
    for i in 0..most {
        s.push_str(&format!(
            r#"        if ({i}u < {chunks}u / nsub) {{
            let dc = (sg + nsub * {i}u) * 16u;
            let via = va + dc;
            let vib = vb + dc;
            let bva = coopLoadT<coop_mat16x16<f16, B>>(&vc[via], kvd);
            let bvb = coopLoadT<coop_mat16x16<f16, B>>(&vc[vib], kvd);
            o0_{i} = coopMultiplyAdd(p00, bva, o0_{i});
            o0_{i} = coopMultiplyAdd(p01, bvb, o0_{i});
            o1_{i} = coopMultiplyAdd(p10, bva, o1_{i});
            o1_{i} = coopMultiplyAdd(p11, bvb, o1_{i});
        }}
"#
        ));
    }
    s.push_str(
        r#"        workgroupBarrier();
    }
    l += subgroupShuffleXor(l, 1u);
    l += subgroupShuffleXor(l, 2u);
    if (part == 0u) { lrow[row] = l; }
    workgroupBarrier();
"#,
    );
    // The output: each subgroup's tiles through its 256 floats of `sb`, normalised and gated.
    for i in 0..most {
        for st in 0..2 {
            s.push_str(&format!(
                r#"    if ({i}u < {chunks}u / nsub) {{
        let oi = sg * 256u;
        let oc = o{st}_{i};
        coopStoreT(oc, &sb[oi], 16u);
    }}
    workgroupBarrier();
    if ({i}u < {chunks}u / nsub) {{
        let dc = (sg + nsub * {i}u) * 16u;
        // (subgroups of at least 32 lanes)
        for (var c = 0u; c < 8u; c++) {{
            let e = sl + c * ssz;
            let r = {st}u * 16u + e / 16u;
            let d = dc + e % 16u;
            if (e < 256u && r < n) {{
                let at = (tile.x + r) * p.nh + h;
                var gate = 1.0;
                if (p.gate == 1u) {{ gate = 1.0 / (1.0 + exp(-qa[at * 2u * HD + HD + d])); }}
                o[at * HD + d] = sb[sg * 256u + e] / lrow[r] * gate;
            }}
        }}
    }}
    workgroupBarrier();
"#
            ));
        }
    }
    s.push_str("}\n");
    s
}

/// Zeroes the V of a pass's sequences where [`attn_coop`] reads it without a key there: past
/// each sequence's last row up to a multiple of 32 positions, and the positions before
/// `first` (the MTP head's position 0, never written). Products by zero probabilities do not
/// give exactly zero on the 780M's matrix cores (HISTORY 8.33), so whatever such slots held
/// (another sequence's keys in a page used again, drafts rolled back) would reach the
/// result. The slots past a sequence's end are in its own page (the pass's writes made it so),
/// those before `first` are never a key. One workgroup per run (`MetaBuf::QwRuns`).
pub const V_TAIL: &str = r#"
struct P { kvd2: u32, first: u32, _a: u32, _b: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> vc: array<u32>;
@group(0) @binding(1) var<storage, read> rmeta: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> runs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> pages: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let run = runs[wg.x];
    let m = rmeta[run.x + run.y - 1u];
    let len = m.x + 1u;
    let tail = (len + 31u) / 32u * 32u - len;
    for (var i = li; i < (tail + p.first) * p.kvd2; i += 256u) {
        let s = i / p.kvd2;
        let j = select(len + s - p.first, s, s < p.first);
        vc[(pages[m.z + j / 128u] * 128u + j % 128u) * p.kvd2 + i % p.kvd2] = 0u;
    }
}
"#;

/// Gemma 4's [`QK_PREP`]: per (head, row) workgroup, a query head (`hh < nh`, no gate in its
/// rows) or a KV head: RMSNorm with the head's weight (`1 + w`), RoPE of `half` pairs from
/// the table `rope` (`[cos | sin][max_pos][half]`; the global layers' table leaves the pairs
/// past their rotated ones as they are), the keys to the arena at `slot * kvd + head * hd`,
/// and the values (`va`, or the keys' projection `ka` without `vsrc`) RMS-normalized without a
/// weight beside them. `hd <= 512`.
const GEMMA_PREP: &str = r#"
struct P { nh: u32, nkv: u32, hd: u32, eps: f32, half: u32, max_pos: u32, kvd: u32, vsrc: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> qo: array<f32>;
@group(0) @binding(1) var<storage, read_write> kc: array<f32>;
@group(0) @binding(2) var<storage, read_write> vc: array<f32>;
@group(0) @binding(3) var<storage, read> qa: array<f32>;
@group(0) @binding(4) var<storage, read> ka: array<f32>;
@group(0) @binding(5) var<storage, read> va: array<f32>;
@group(0) @binding(6) var<storage, read> qn: array<f32>;
@group(0) @binding(7) var<storage, read> kn: array<f32>;
@group(0) @binding(8) var<storage, read> rope: array<f32>;
@group(0) @binding(9) var<storage, read> rmeta: array<vec4<u32>>;
var<workgroup> red: array<f32, 256>;
var<workgroup> red2: array<f32, 256>;
var<workgroup> row: array<f32, 512>;
var<workgroup> vrow: array<f32, 512>;
var<workgroup> kout: array<f32, 512>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let hh = wg.x;
    let r = wg.y;
    let m = rmeta[r];
    let is_q = hh < p.nh;
    let kh = hh - select(p.nh, 0u, is_q);
    var src: u32;
    if (is_q) { src = (r * p.nh + hh) * p.hd; } else { src = (r * p.nkv + kh) * p.hd; }
    var s = 0.0;
    var sv = 0.0;
    for (var i = li; i < p.hd; i += 256u) {
        var v: f32;
        if (is_q) { v = qa[src + i]; } else { v = ka[src + i]; }
        row[i] = v;
        s += v * v;
        if (!is_q) {
            var w = ka[src + i];
            if (p.vsrc == 1u) { w = va[src + i]; }
            vrow[i] = w;
            sv += w * w;
        }
    }
    red[li] = s;
    red2[li] = sv;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
        if (li < st) {
            red[li] += red[li + st];
            red2[li] += red2[li + st];
        }
        workgroupBarrier();
    }
    let rr = 1.0 / sqrt(red[0] / f32(p.hd) + p.eps);
    let rv = 1.0 / sqrt(red2[0] / f32(p.hd) + p.eps);
    for (var i = li; i < p.hd; i += 256u) {
        var w: f32;
        if (is_q) { w = qn[i]; } else { w = kn[i]; }
        row[i] = row[i] * rr * (1.0 + w);
    }
    workgroupBarrier();
    let tab = m.x * p.half;
    let sin0 = p.max_pos * p.half;
    for (var i = li; i < p.hd; i += 256u) {
        var out = row[i];
        if (i < p.half) {
            out = row[i] * rope[tab + i] - row[i + p.half] * rope[sin0 + tab + i];
        } else if (i < 2u * p.half) {
            let k = i - p.half;
            out = row[i] * rope[tab + k] + row[k] * rope[sin0 + tab + k];
        }
        if (is_q) {
            qo[(r * p.nh + hh) * p.hd + i] = out;
        } else {
            kout[i] = out;
            vrow[i] = vrow[i] * rv;
        }
    }
    KV_WRITE
}
"#;

/// [`GEMMA_PREP`] with the KV arena in f32, or in f16 pairs per u32 (a lane a pair).
pub fn gemma_prep(f16: bool) -> String {
    if !f16 {
        return GEMMA_PREP.replace(
            "KV_WRITE",
            "workgroupBarrier();
    if (!is_q) {
        let base = m.y * p.kvd + kh * p.hd;
        for (var i = li; i < p.hd; i += 256u) {
            kc[base + i] = kout[i];
            vc[base + i] = vrow[i];
        }
    }",
        );
    }
    GEMMA_PREP
        .replace("var<storage, read_write> kc: array<f32>;", "var<storage, read_write> kc: array<u32>;")
        .replace("var<storage, read_write> vc: array<f32>;", "var<storage, read_write> vc: array<u32>;")
        .replace(
            "KV_WRITE",
            "workgroupBarrier();
    if (!is_q) {
        let base = (m.y * p.kvd + kh * p.hd) / 2u;
        for (var i = li; i < p.hd / 2u; i += 256u) {
            kc[base + i] = pack2x16float(vec2<f32>(kout[2u * i], kout[2u * i + 1u]));
            vc[base + i] = pack2x16float(vec2<f32>(vrow[2u * i], vrow[2u * i + 1u]));
        }
    }",
        )
}

/// Gemma 4's attention of each (KV head, row) for its `G` query heads, as [`ATTENTION`]
/// but without the output gate, over the last `window` positions only (0: all), with the
/// arena's slots `kvd` values apart and heads of up to 512 (`NV = HD / 256` output dimensions
/// a lane: `li`, `li + 256`). The keys may be split over `nsplit` workgroups of `span` keys
/// from the window's start; [`ATTN_COMBINE_PLAIN`] then merges them.
const ATTENTION_PLAIN: &str = r#"
struct P { nh: u32, nkv: u32, nsplit: u32, scale: f32, span: u32, first: u32, window: u32, kvd: u32 }
var<immediate> p: P;
const G: u32 = {G}u;
const HD: u32 = {HD}u;
const SL: u32 = {SL}u;
const KC: u32 = 32u;
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read> rmeta: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> pages: array<u32>;
@group(0) @binding(6) var<storage, read_write> po: array<f32>;
@group(0) @binding(7) var<storage, read_write> pml: array<f32>;
var<workgroup> qs: array<f32, {GHD}>;
var<workgroup> part: array<f32, {G256}>;
var<workgroup> pw: array<f32, {GKC}>;
var<workgroup> corr: array<f32, {G}>;
var<workgroup> mst: array<f32, {G}>;
var<workgroup> lst: array<f32, {G}>;
var<workgroup> slots: array<u32, 32>;

// Keys per split: `span`, or with 0 the row's own (its `keys` in about 256 / nkv splits of at
// least 256, as the host splits a pass of one row): the row's splits are then those it has
// alone, whatever the other rows of the pass (the extra splits are empty, weighted 0).
fn row_span(span: u32, keys: u32, nkv: u32) -> u32 {
    if (span > 0u) { return span; }
    let ns = max(1u, min((256u + nkv - 1u) / nkv, (keys + 255u) / 256u));
    return (((keys + ns - 1u) / ns + 31u) / 32u) * 32u;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let kvh = wg.x / p.nsplit;
    let sp = wg.x % p.nsplit;
    let r = wg.y;
    let m = rmeta[r];
    let kvd = p.kvd;
    let koff = kvh * HD;
    let h0 = kvh * G;
    for (var i = li; i < G * HD; i += 256u) { qs[i] = q[(r * p.nh + h0) * HD + i]; }
    if (li < G) { mst[li] = -3.0e38; lst[li] = 0.0; }
    let len = m.x + 1u;
    let base = select(0u, len - p.window, p.window > 0u && len > p.window);
    let span = row_span(p.span, len - base, p.nkv);
    let k0 = max(base + sp * span, p.first);
    let k1 = min(len, base + sp * span + span);
    let key = li / 8u;
    let sl = li % 8u;
    ACC_DECL
    workgroupBarrier();
    for (var c0 = k0; c0 < k1; c0 += KC) {
        if (li < KC && c0 + li < k1) {
            let j = c0 + li;
            slots[li] = pages[m.z + j / 128u] * 128u + j % 128u;
        }
        workgroupBarrier();
        if (c0 + key < k1) {
            let at = slots[key] * kvd + koff;
            DOT_DECL
            KLOOP
            DOT_STORE
        }
        workgroupBarrier();
        if (li < KC * G) {
            let k = li / G;
            let h = li % G;
            var sv = -3.0e38;
            if (c0 + k < k1) {
                var d = 0.0;
                for (var t = 0u; t < 8u; t++) { d += part[(k * 8u + t) * G + h]; }
                sv = d * p.scale;
            }
            pw[h * KC + k] = sv;
        }
        workgroupBarrier();
        if (li < G) {
            var mx = mst[li];
            for (var k = 0u; k < KC; k++) { mx = max(mx, pw[li * KC + k]); }
            var sum = 0.0;
            for (var k = 0u; k < KC; k++) {
                var e = 0.0;
                if (c0 + k < k1) { e = exp(pw[li * KC + k] - mx); }
                pw[li * KC + k] = e;
                sum += e;
            }
            let c = exp(mst[li] - mx);
            corr[li] = c;
            lst[li] = lst[li] * c + sum;
            mst[li] = mx;
        }
        workgroupBarrier();
        ACC_SCALE
        let cnt = min(KC, k1 - c0);
        for (var k = 0u; k < cnt; k++) {
            let vb = slots[k] * kvd + koff;
            ACC_ADD
        }
        workgroupBarrier();
    }
    if (p.nsplit == 1u) {
        OUT
    } else {
        let at = ((r * p.nkv + kvh) * p.nsplit + sp) * G;
        PARTIAL
        if (li < G) {
            pml[(at + li) * 2u] = mst[li];
            pml[(at + li) * 2u + 1u] = lst[li];
        }
    }
}
"#;

/// A decode attention kernel (`attention`, `attention_plain`) whose rows split their keys into
/// spans of at least `span` (`Tuning::attn_min_span`) in place of the 256 its source is written
/// with (`row_span`).
pub fn with_min_span(src: String, span: usize) -> String {
    const WRITTEN: &str = "(keys + 255u) / 256u";
    assert!(src.contains(WRITTEN) && span.is_multiple_of(32), "a decode attention's row_span, a span of whole blocks");
    src.replace(WRITTEN, &format!("(keys + {}u) / {span}u", span - 1))
}

/// [`ATTENTION_PLAIN`] for `g` query heads per KV head and head size `hd` (256 or 512), the
/// KV arena in f32 or f16 pairs.
pub fn attention_plain(g: usize, hd: usize, f16: bool) -> String {
    assert!(hd == 256 || hd == 512, "head size {hd}");
    let nv = hd / 256;
    let each = |f: &dyn Fn(usize) -> String, sep: &str| (0..g).map(f).collect::<Vec<_>>().join(sep);
    let all = |f: &dyn Fn(usize, usize) -> String, sep: &str| {
        (0..g).flat_map(|h| (0..nv).map(move |v| (h, v))).map(|(h, v)| f(h, v)).collect::<Vec<_>>().join(sep)
    };
    let (decl, vread) = if f16 {
        ("array<u32>", "unpack2x16float(vc[(vb + DIM) / 2u])[(vb + DIM) & 1u]")
    } else {
        ("array<f32>", "vc[vb + DIM]")
    };
    // (the dimensions of a key a lane scores: `sl + 8 i`, in f16 the pairs `2 sl + 16 i`)
    let kloop = if f16 {
        format!(
            "for (var i = 0u; i < SL; i += 2u) {{\n                let d = 2u * sl + 8u * i;\n                let kp = unpack2x16float(kc[(at + d) / 2u]);\n                {}\n            }}",
            each(
                &|h| format!("d{h} += qs[{h}u * HD + d] * kp.x + qs[{h}u * HD + d + 1u] * kp.y;"),
                "\n                "
            )
        )
    } else {
        format!(
            "for (var i = 0u; i < SL; i++) {{\n                let d = sl + 8u * i;\n                let kv = kc[at + d];\n                {}\n            }}",
            each(&|h| format!("d{h} += qs[{h}u * HD + d] * kv;"), "\n                ")
        )
    };
    let add: Vec<String> = (0..nv)
        .map(|v| {
            let vv = vread.replace("DIM", &format!("(li + {}u)", 256 * v));
            format!("{{ let vv = {vv}; {} }}", each(&|h| format!("acc{h}_{v} += pw[{h}u * KC + k] * vv;"), " "))
        })
        .collect();
    ATTENTION_PLAIN
        .replace("var<storage, read> kc: array<f32>;", &format!("var<storage, read> kc: {decl};"))
        .replace("var<storage, read> vc: array<f32>;", &format!("var<storage, read> vc: {decl};"))
        .replace("{GHD}", &(g * hd).to_string())
        .replace("{G256}", &(g * 256).to_string())
        .replace("{GKC}", &(g * 32).to_string())
        .replace("{G}", &g.to_string())
        .replace("{HD}", &hd.to_string())
        .replace("{SL}", &(hd / 8).to_string())
        .replace("ACC_DECL", &all(&|h, v| format!("var acc{h}_{v} = 0.0;"), "\n    "))
        .replace("DOT_DECL", &each(&|h| format!("var d{h} = 0.0;"), "\n            "))
        .replace("KLOOP", &kloop)
        .replace("DOT_STORE", &each(&|h| format!("part[li * G + {h}u] = d{h};"), "\n            "))
        .replace("ACC_SCALE", &all(&|h, v| format!("acc{h}_{v} = acc{h}_{v} * corr[{h}u];"), "\n        "))
        .replace("ACC_ADD", &add.join("\n            "))
        .replace(
            "OUT",
            &all(
                &|h, v| format!("o[(r * p.nh + h0 + {h}u) * HD + li + {}u] = acc{h}_{v} / lst[{h}u];", 256 * v),
                "\n        ",
            ),
        )
        .replace(
            "PARTIAL",
            &all(&|h, v| format!("po[(at + {h}u) * HD + li + {}u] = acc{h}_{v};", 256 * v), "\n        "),
        )
}

/// Merges the `nsplit` partial attentions of [`ATTENTION_PLAIN`] per (head, row).
pub const ATTN_COMBINE_PLAIN: &str = r#"
struct P { nh: u32, nkv: u32, nsplit: u32, hd: u32 }
var<immediate> p: P;
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read> po: array<f32>;
@group(0) @binding(2) var<storage, read> pml: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let r = wg.y;
    let g = p.nh / p.nkv;
    let kvh = h / g;
    let base = (r * p.nkv + kvh) * p.nsplit;
    var mx = -3.0e38;
    for (var s = 0u; s < p.nsplit; s++) { mx = max(mx, pml[((base + s) * g + h % g) * 2u]); }
    var l = 0.0;
    for (var s = 0u; s < p.nsplit; s++) {
        let at = (base + s) * g + h % g;
        l += pml[at * 2u + 1u] * exp(pml[at * 2u] - mx);
    }
    for (var d = li; d < p.hd; d += 256u) {
        var acc = 0.0;
        for (var s = 0u; s < p.nsplit; s++) {
            let at = (base + s) * g + h % g;
            acc += po[at * p.hd + d] * exp(pml[at * 2u] - mx);
        }
        o[(r * p.nh + h) * p.hd + d] = acc / l;
    }
}
"#;
