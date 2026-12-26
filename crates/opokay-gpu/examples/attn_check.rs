//! The decode attention kernels (`ATTENTION` and `ATTENTION_SG`) against a CPU reference on
//! random data, alone: f32 KV, no output gate, one split. What a model-level test cannot say is
//! which stage went wrong, so this prints the worst error per (kernel, shape, rows, keys).
//!
//! `OPOKAY_DEVICE=metal cargo run --release -p opokay-gpu --example attn_check`

use opokay_gpu::GpuBackend;
use opokay_gpu::qwen_shaders::{attention_with, scalar_pw};

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
}

fn main() {
    let mut gpu = GpuBackend::new().unwrap();
    // (what the device runs; `SCALAR_PW=0` / `1` the other)
    let scalar = std::env::var("SCALAR_PW").map_or(scalar_pw(&gpu.caps()), |v| v == "1");
    println!("device: {}, subgroups {}", gpu.caps().name, gpu.caps().subgroups);
    let bytes = |v: &[u32]| bytemuck::cast_slice::<u32, u8>(v).to_vec();
    let fbytes = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();
    // (nh, nkv, hd): Qwen3.5-0.8B's and Qwen2.5-0.5B's
    for (nh, nkv, hd) in [(8usize, 2usize, 256usize), (14, 2, 64)] {
        let g = nh / nkv;
        for sg in [false, true] {
            for rows in [1usize, 4] {
                for keys in [5usize, 40, 200] {
                    let mut seed = 1u64;
                    let npages = keys.div_ceil(128) + 1;
                    let pages: Vec<u32> = (0..npages as u32).collect();
                    let kvd = nkv * hd;
                    let kc: Vec<f32> = (0..npages * 128 * kvd).map(|_| rnd(&mut seed)).collect();
                    let vc: Vec<f32> = (0..npages * 128 * kvd).map(|_| rnd(&mut seed)).collect();
                    let q: Vec<f32> = (0..rows * nh * hd).map(|_| rnd(&mut seed) * 4.0).collect();
                    let rmeta: Vec<u32> = (0..rows).flat_map(|i| [(keys - rows + i) as u32, 0, 0, 0]).collect();
                    let runs = vec![0u32, rows as u32, 0, 0];
                    let scale = 1.0 / (hd as f32).sqrt();
                    let r = rows;
                    let src = attention_with(g, hd, false, r, sg, scalar, 256);
                    let data = vec![
                        fbytes(&vec![f32::NAN; rows * nh * hd]),
                        fbytes(&q),
                        fbytes(&kc),
                        fbytes(&vc),
                        fbytes(&vec![0.0; rows * nh * 2 * hd]),
                        bytes(&rmeta),
                        bytes(&pages),
                        fbytes(&vec![0.0; rows * nh * hd]),
                        fbytes(&vec![0.0; rows * nh * 2]),
                        bytes(&runs),
                    ];
                    let ro = [false, true, true, true, true, true, true, false, false, true];
                    let imm = [nh as u32, nkv as u32, 1, scale.to_bits(), 0, 0, 1, 0];
                    let out = gpu.debug_run_wgsl_imm(&src, &ro, &data, &imm, (nkv as u32, 1));
                    let got: &[f32] = bytemuck::cast_slice(&out[0]);
                    // (the reference, in f64)
                    let mut worst = 0f64;
                    let mut nans = 0;
                    for i in 0..rows {
                        let len = keys - rows + i + 1;
                        for h in 0..nh {
                            let kvh = h / g;
                            let qh = &q[(i * nh + h) * hd..][..hd];
                            let s: Vec<f64> = (0..len)
                                .map(|j| {
                                    let k = &kc[j * kvd + kvh * hd..][..hd];
                                    (0..hd).map(|d| (qh[d] * k[d]) as f64).sum::<f64>() * scale as f64
                                })
                                .collect();
                            let m = s.iter().cloned().fold(f64::MIN, f64::max);
                            let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                            let l: f64 = e.iter().sum();
                            for d in 0..hd {
                                let want: f64 =
                                    (0..len).map(|j| e[j] * vc[j * kvd + kvh * hd + d] as f64).sum::<f64>() / l;
                                let x = got[(i * nh + h) * hd + d];
                                if x.is_nan() {
                                    nans += 1;
                                } else {
                                    worst = worst.max((x as f64 - want).abs());
                                }
                            }
                        }
                    }
                    println!(
                        "nh {nh} nkv {nkv} hd {hd} {} rows {rows} keys {keys:>3}: worst {worst:.2e}, NaN {nans}/{}",
                        if sg { "SG   " } else { "plain" },
                        rows * nh * hd
                    );
                }
            }
        }
    }
}
