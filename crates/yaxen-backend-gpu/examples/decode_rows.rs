//! Whether a decode row's logits are the same bits alone and in a pass with other sequences
//! (as `--parallel` runs them): `cargo run --release -p yaxen-backend-gpu --example decode_rows --
//! MODEL [--two-stage]`. Two sequences with other prompts share the pass; the first sequence's
//! logits are compared with those of a copy of it decoded alone, for a few steps.
use yaxen_backend_gpu::{GpuBackend, QwenGpu};
use yaxen_model::Quant;
use yaxen_qwen35::{Model, Options};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = std::path::PathBuf::from(&args[0]);
    let mut m = Model::load(
        &path,
        QwenGpu::new(GpuBackend::new()?, Quant::Auto),
        Options { kv_tokens: 16384, slots: 5, snapshots: 0 },
    )?;
    if args.iter().any(|a| a == "--two-stage") {
        m.enable_two_stage_head()?;
    }
    let prompt = |n: usize, s: u32| -> Vec<u32> { (0..n as u32).map(|i| 1000 + (i * 7 + s) % 5000).collect() };
    let lens: Vec<usize> = std::env::var("ROWS_LENS")
        .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![700, 1300, 300]);
    let (pa, pb, pc) = (prompt(lens[0], 0), prompt(lens[1], 3), prompt(lens[2], 11));
    let last = args.iter().any(|a| a == "--last");
    let (mut a1, mut a2, mut b, mut c) = (m.new_state()?, m.new_state()?, m.new_state()?, m.new_state()?);
    let interleave = args.iter().any(|a| a == "--prefill");
    let mut la = m.forward(&mut a1, &pa, false, false)?.logits;
    m.forward(&mut a2, &pa, false, false)?;
    m.forward(&mut b, &pb, false, false)?;
    m.forward(&mut c, &pc, false, false)?;
    let mut differ = 0;
    for step in 0..6 {
        let t = yaxen_qwen35::argmax(&la);
        let alone = m.forward(&mut a1, &[t], false, false)?.logits;
        if interleave {
            // (another sequence's prompt read between the steps, as the engine does)
            let mut d = m.new_state()?;
            m.forward(&mut d, &prompt(2000 + 37 * step as usize, 17 + step), false, false)?;
            m.free_state(d);
        }
        let tb = [1234 + step];
        let together = if last {
            let mut r = m.forward_batch(&mut [(&mut b, &tb[..]), (&mut c, &[777][..]), (&mut a2, &[t][..])])?;
            vec![r.remove(2)]
        } else {
            m.forward_batch(&mut [(&mut a2, &[t][..]), (&mut b, &tb[..]), (&mut c, &[777][..])])?
        };
        let same = alone.iter().zip(&together[0]).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
        let maxd = alone.iter().zip(&together[0]).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("step {step}: {same} of {} logits the same bits, largest difference {maxd:.3e}", alone.len());
        differ += alone.len() - same;
        la = alone;
    }
    println!("{}", if differ == 0 { "the same bits" } else { "rows depend on the pass" });
    Ok(())
}
