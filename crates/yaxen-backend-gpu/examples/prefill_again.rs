//! Whether a prompt's logits are the same bits read first and read again after other prompts
//! (in buffers and KV pages they left): `cargo run --release -p yaxen-backend-gpu --example
//! prefill_again -- MODEL`.
use yaxen_backend_gpu::{GpuBackend, QwenGpu};
use yaxen_model::Quant;
use yaxen_qwen35::{Model, Options};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = std::path::PathBuf::from(&args[0]);
    let mut m = Model::load(
        &path,
        QwenGpu::new(GpuBackend::new()?, Quant::Auto),
        Options { kv_tokens: 16384, slots: 4, snapshots: 0 },
    )?;
    m.enable_two_stage_head()?;
    let prompt = |n: usize, s: u32| -> Vec<u32> { (0..n as u32).map(|i| 1000 + (i * 7 + s) % 5000).collect() };
    let x = prompt(1162, 0);
    let first = {
        let mut st = m.new_state()?;
        let l = m.forward(&mut st, &x, false, false)?.logits;
        m.free_state(st);
        l
    };
    for (k, (n, s)) in [(2800usize, 5u32), (3100, 9), (2200, 13)].into_iter().enumerate() {
        let mut o = m.new_state()?;
        m.forward(&mut o, &prompt(n, s), false, false)?;
        // (one kept, the others freed: their pages go to the next)
        if k != 1 {
            m.free_state(o);
        }
        let mut st = m.new_state()?;
        let l = m.forward(&mut st, &x, false, false)?.logits;
        m.free_state(st);
        let same = first.iter().zip(&l).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        let maxd = first.iter().zip(&l).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("after prompt {k}: {same} of {} the same bits, largest difference {maxd:.3e}", l.len());
    }
    Ok(())
}
