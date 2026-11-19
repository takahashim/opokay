//! Times a prefill and a decode of the CPU reference: `cargo run --release -p opokay-model --example timing -- MODEL [TOKENS]`.

use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("model directory or GGUF file");
    let n: usize = args.next().map_or(256, |s| s.parse().unwrap());
    let mut model = opokay_model::Model::open(std::path::Path::new(&path)).unwrap();
    let ids: Vec<u32> = (0..n as u32).map(|i| 1000 + i * 7 % 5000).collect();
    let mut st = model.new_state().unwrap();
    let t = Instant::now();
    model.forward(&mut st, &ids, false, false).unwrap();
    let pre = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let steps = 8;
    for i in 0..steps {
        model.forward(&mut st, &[2000 + i], false, false).unwrap();
    }
    let dec = t.elapsed().as_secs_f64() / steps as f64;
    println!(
        "{} MB of matrices, prefill {n} tokens: {pre:.2} s ({:.1} tok/s), decode: {:.0} ms/token ({:.1} tok/s)",
        model.weight_bytes() / 1_000_000,
        n as f64 / pre,
        dec * 1e3,
        1.0 / dec
    );
}
