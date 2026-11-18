//! What drafts from the context (`engine::context_drafts`) would have saved on a reply already
//! generated: `cargo run --release -p yaxen-qwen35 --example ctx_drafts_sim -- MODEL PROMPT.txt
//! REPLY.txt [ROW_COST ..]`. Walks the reply's tokens; at each round the drafts found are
//! checked against the reply (kept up to the first that differs). Prints the share of tokens
//! kept as drafts and the speed-up a round costing `1 + ROW_COST k` would give, for a fixed
//! `k` (all drafts found up to `k`), and the best `k` per round known in advance (a bound).
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let tok = yaxen_qwen35::repl::tokenizer(std::path::Path::new(&a[0]))?;
    let prompt = tok.encode(&std::fs::read_to_string(&a[1])?);
    let reply = tok.encode(&std::fs::read_to_string(&a[2])?);
    let costs: Vec<f64> =
        if a.len() > 3 { a[3..].iter().map(|c| c.parse().unwrap()).collect() } else { vec![0.045, 0.25, 0.35] };
    println!("prompt {} tokens, reply {} tokens", prompt.len(), reply.len());
    for &r in &costs {
        for kmax in [1usize, 2, 4, 7] {
            // (fixed: use all found drafts up to kmax; oracle: use exactly the ones that will be kept)
            let (mut i, mut time, mut kept) = (0usize, 0.0f64, 0usize);
            let (mut io, mut time_o) = (0usize, 0.0f64);
            while i < reply.len() {
                let ctx = yaxen_qwen35::engine::context_drafts(&prompt, &reply[..i], kmax);
                let m = ctx.iter().zip(&reply[i..]).take_while(|(x, y)| x == y).count();
                time += 1.0 + r * ctx.len() as f64;
                kept += m;
                i += m + 1;
            }
            while io < reply.len() {
                let ctx = yaxen_qwen35::engine::context_drafts(&prompt, &reply[..io], kmax);
                let m = ctx.iter().zip(&reply[io..]).take_while(|(x, y)| x == y).count();
                time_o += 1.0 + r * m as f64;
                io += m + 1;
            }
            println!(
                "row cost {r:.3}, k <= {kmax}: kept {:.1}% of tokens as drafts, speed-up {:.3} (all found) / {:.3} (bound)",
                100.0 * kept as f64 / reply.len() as f64,
                reply.len() as f64 / time,
                reply.len() as f64 / time_o
            );
        }
    }
    Ok(())
}
