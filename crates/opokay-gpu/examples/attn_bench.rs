//! Times the decode attention of Qwen3.8-27B's shapes (24 query heads, 4 KV heads of 256, f16
//! KV) alone: a pass of `rows` rows of one sequence over `keys` keys, as one layer, and as
//! the 16 full-attention layers of a step. The rows in groups of `r` (`shaders::attention`).
//!
//! `cargo run --release -p opokay-gpu --example attn_bench -- [KEYS,..] [ROWS,..]`

use opokay_gpu::GpuBackend;
use opokay_gpu::qwen_shaders::{attention_rows, attention_with, scalar_pw};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let list = |i: usize, d: &str| -> Vec<usize> {
        args.get(i).map_or(d, |s| s.as_str()).split(',').map(|x| x.parse().unwrap()).collect()
    };
    let (keys_list, rows_list) = (list(0, "16384,49152"), list(1, "1,2,4,8"));
    let (nh, nkv, hd) = (24usize, 4usize, 256usize);
    let gh = nh / nkv;
    let mut gpu = GpuBackend::new().unwrap();
    let sg = std::env::var("SG").map_or(gpu.caps().subgroups, |v| v == "1");
    let rmax = attention_rows(gh, hd, sg, gpu.caps().max_workgroup_storage);
    // (`CUT=v`: without the V loop, `k`: without the K loop, to see what each takes)
    let cut = std::env::var("CUT").unwrap_or_default();
    let edit = |s: String| {
        let before = s.clone();
        let mut s = s;
        if cut.contains('v') {
            // (the subgroup kernel's V loop takes every other key)
            s = s
                .replace("for (var k = 0u; k < cnt; k++) {", "for (var k = 0u; k < 0u; k++) {")
                .replace("for (var k = half; k < cnt; k += 2u) {", "for (var k = half; k < 0u; k += 2u) {");
        }
        if cut.contains('u') {
            s = s.replace("k + 4u <= cnt", "k + 4u <= 0u");
        }
        if cut.contains('V') {
            s = s.replace("for (; k < cnt; k++) {", "for (; k < 0u; k++) {").replace("k + 4u <= cnt", "k + 4u <= 0u");
        }
        if cut.contains('k') {
            s = s.replace("for (var i = 0u; i < HD / 32u; i++) {", "for (var i = 0u; i < 0u; i++) {");
        }
        if cut.contains('k') {
            s = s.replace("for (var i = 0u; i < SL; i += 2u) {", "for (var i = 0u; i < 0u; i += 2u) {");
        }
        // (`WGS=N`: about N workgroups' splits instead of 256)
        if let Ok(n) = std::env::var("WGS") {
            s = s
                .replace("min((256u + nkv - 1u) / nkv", &format!("min(({n}u + nkv - 1u) / nkv"))
                .replace("min((SG_WGS + nkv - 1u) / nkv", &format!("min(({n}u + nkv - 1u) / nkv"));
        }
        // (a knob that matched nothing would only look like a result)
        assert!(cut.is_empty() && std::env::var("WGS").is_err() || s != before, "CUT / WGS matched nothing");
        s
    };
    let wgs: usize =
        std::env::var("WGS").map_or(if sg { opokay_gpu::qwen_shaders::SG_WGS } else { 256 }, |v| v.parse().unwrap());
    let srcs: Vec<(usize, String)> =
        (1..=rmax).map(|r| (r, edit(attention_with(gh, hd, true, r, sg, scalar_pw(&gpu.caps()), 256)))).collect();
    let bytes = |v: &[u32]| bytemuck::cast_slice::<u32, u8>(v).to_vec();
    let fbytes = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();
    for &keys in &keys_list {
        // (the pages of the arena in a scattered order, as a long sequence's are)
        let npages = keys.div_ceil(128) + 1;
        let pages: Vec<u32> = (0..npages as u32).map(|i| (i * 7919) % npages as u32).collect();
        let kv: Vec<u32> = (0..npages * 128 * nkv * hd / 2).map(|i| 0x3c00_3c00 ^ (i as u32 % 977)).collect();
        for &rows in &rows_list {
            let rmeta: Vec<u32> =
                (0..rows).flat_map(|i| [(keys - rows + i) as u32, (keys - rows + i) as u32, 0, 0]).collect();
            let runs = vec![0u32, rows as u32, 0, 0];
            let q: Vec<f32> = (0..rows * nh * hd).map(|i| ((i % 101) as f32 - 50.0) * 1e-3).collect();
            let qa: Vec<f32> = vec![0.0; rows * nh * 2 * hd];
            let nsplit = wgs.div_ceil(nkv).min(keys.div_ceil(256)).max(1);
            let o = vec![0f32; rows * nh * hd];
            let po = vec![0f32; rows * nh * nsplit * hd];
            let pml = vec![0f32; rows * nh * nsplit * 2];
            let mut line = format!("keys {keys:>6}, rows {rows}:");
            // (each row alone, as before HISTORY 8.79, then in groups as even as they go)
            let grouped = rows.div_ceil(rows.div_ceil(rmax));
            for (r, src) in srcs.iter().filter(|(r, _)| *r == 1 || (rows > 1 && *r == grouped)) {
                let r = *r;
                let cpr = rows.div_ceil(r);
                let data = vec![
                    fbytes(&o),
                    fbytes(&q),
                    bytes(&kv),
                    bytes(&kv),
                    fbytes(&qa),
                    bytes(&rmeta),
                    bytes(&pages),
                    fbytes(&po),
                    fbytes(&pml),
                    bytes(&runs),
                ];
                let ro = [false, true, true, true, true, true, true, false, false, true];
                let imm = [nh as u32, nkv as u32, nsplit as u32, 0.0625f32.to_bits(), 0, 0, cpr as u32];
                let s = gpu.debug_time_wgsl_data(src, &ro, &data, &imm, ((nkv * nsplit) as u32, cpr as u32), 20);
                line += &format!("  r={r}: {:.3} ms ({:.1} ms per step)", s * 1e3, s * 16e3);
            }
            println!("{line}");
        }
    }
}
