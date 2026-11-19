//! Prints a digest of the exact bits of the logits and hidden states for a few ways of
//! feeding a prompt, so that a refactoring can be checked to change nothing.
//! `cargo run --release -p opokay-model --example bits -- MODEL`

fn digest(v: &[f32]) -> u64 {
    // FNV-1a over the bits.
    v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
}

fn main() {
    let path = std::env::args().nth(1).expect("MODEL");
    let mut model = opokay_model::Model::open(std::path::Path::new(&path)).unwrap();
    let ids: Vec<u32> = (0..300).map(|i| (i * 7919 % 50000) as u32 + 100).collect();
    // The whole prompt with every row's logits and the hidden states.
    let mut st = model.new_state().unwrap();
    let f = model.forward(&mut st, &ids[..40], true, true).unwrap();
    model.free_state(st);
    println!("all-logits {:016x}", digest(&f.logits));
    for (i, h) in f.hidden.iter().enumerate() {
        println!("hidden {i} {:016x}", digest(h));
    }
    // In pieces (crossing a KV page at 128), then decoding.
    let mut st = model.new_state().unwrap();
    for (from, to) in [(0, 1), (1, 130), (130, 300)] {
        let f = model.forward(&mut st, &ids[from..to], false, false).unwrap();
        println!("piece {from}..{to} {:016x}", digest(&f.logits));
    }
    model.free_state(st);
    println!("greedy {:?}", model.generate(&ids[..20], 8).unwrap());
}
