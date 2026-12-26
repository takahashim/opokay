//! The WGSL kernels of Gemma 4's layers beside those it shares with the others (`shaders`, whose
//! row metadata they read).

use super::key_split::{row_span, target_wgs};

/// Gemma 4's `shaders::QK_PREP`: per (head, row) workgroup, a query head (`hh < nh`, no gate in its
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

/// Gemma 4's attention of each (KV head, row) for its `G` query heads, as `shaders::ATTENTION`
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

{ROW_SPAN}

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

/// [`ATTENTION_PLAIN`] for `g` query heads per KV head and head size `hd` (256 or 512), the
/// KV arena in f32 or f16 pairs, a row's keys in spans of at least `min_span`.
pub fn attention_plain(g: usize, hd: usize, f16: bool, min_span: usize) -> String {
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
        .replace("{ROW_SPAN}", &row_span(target_wgs(false), min_span))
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
