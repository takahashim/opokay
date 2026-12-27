//! The engine on the CPU reference (Qwen3.5-0.8B from the HF cache, or `OPOKAY_QWEN35`):
//! requests running side by side give what each gives alone, a follow-up prompt reuses
//! the snapshot of the reply before it, and a kept beginning (`Request::keep`) is reused.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use opokay_model::engine::{Engine, Event, Finish, Request};
use opokay_model::{Cpu, Model, Options, SamplerConfig};

fn model() -> Option<Model<Cpu>> {
    let path = match std::env::var("OPOKAY_QWEN35") {
        Ok(p) => PathBuf::from(p),
        Err(_) => opokay_core::hub::snapshot("Qwen/Qwen3.5-0.8B").ok()?,
    };
    Some(Model::load(&path, Cpu::new(), Options { kv_tokens: 4096, slots: 3, snapshots: 2 }).unwrap())
}

type Log = Arc<Mutex<Vec<Event>>>;

fn submit(e: &mut Engine<Cpu>, prompt: Vec<u32>, max_new: usize) -> Log {
    let log: Log = Arc::default();
    let l = log.clone();
    let req = Request { prompt, sampler: SamplerConfig::greedy(), max_new, stop: vec![], keep: None };
    e.submit(
        req,
        Box::new(move |ev| {
            l.lock().unwrap().push(ev);
            true
        }),
    );
    log
}

fn tokens(log: &Log) -> Vec<u32> {
    log.lock().unwrap().iter().filter_map(|e| if let Event::Token(t) = e { Some(*t) } else { None }).collect()
}

fn done(log: &Log) -> (Finish, usize, usize) {
    match log.lock().unwrap().last() {
        Some(Event::Done { finish, reused, completion_tokens, .. }) => (*finish, *reused, *completion_tokens),
        other => panic!("not done: {other:?}"),
    }
}

#[test]
#[ignore]
fn side_by_side_matches_alone() {
    let Some(mut m) = model() else {
        eprintln!("no model; skipping");
        return;
    };
    m.chunk = 64; // (prompts in several pieces)
    let a: Vec<u32> = (0..150).map(|i| 100 + i * 37 % 9000).collect();
    let b: Vec<u32> = (0..90).map(|i| 200 + i * 53 % 9000).collect();
    let (ga, gb) = (m.generate(&a, 12).unwrap(), m.generate(&b, 12).unwrap());
    let mut e = Engine::new(m, 2);
    let (la, lb) = (submit(&mut e, a.clone(), 12), submit(&mut e, b, 12));
    while e.busy() {
        e.step().unwrap();
    }
    // (b's prompt went in a's passes)
    assert!(e.stats.mixed_passes > 0);
    assert_eq!(tokens(&la), ga);
    assert_eq!(tokens(&lb), gb);
    assert_eq!(done(&la), (Finish::Length, 0, 12));

    // A prompt that continues the first one starts from its snapshot (taken at the end of
    // the prompt: the reply ended by length, so the reply's end was not kept).
    let mut c = a.clone();
    c.extend([7, 8, 9]);
    let lc = submit(&mut e, c.clone(), 4);
    while e.busy() {
        e.step().unwrap();
    }
    let (_, reused, _) = done(&lc);
    assert_eq!(reused, a.len());
    e.model.drop_snapshots();
    assert_eq!(tokens(&lc), e.model.generate(&c, 4).unwrap());
}

#[test]
#[ignore]
fn a_kept_beginning_is_reused() {
    let Some(mut m) = model() else {
        eprintln!("no model; skipping");
        return;
    };
    m.chunk = 64; // (the kept beginning ends inside a piece)
    let head: Vec<u32> = (0..90).map(|i| 300 + i * 41 % 9000).collect();
    let with = |tail: u32| -> Vec<u32> { head.iter().copied().chain((0..20).map(|i| 500 + tail + i)).collect() };
    let (a, b) = (with(0), with(1000));
    let mut e = Engine::new(m, 2);
    let submit_kept = |e: &mut Engine<Cpu>, prompt: Vec<u32>| {
        let log: Log = Arc::default();
        let l = log.clone();
        let req = Request { prompt, sampler: SamplerConfig::greedy(), max_new: 6, stop: vec![], keep: Some(90) };
        e.submit(
            req,
            Box::new(move |ev| {
                l.lock().unwrap().push(ev);
                true
            }),
        );
        log
    };
    let la = submit_kept(&mut e, a.clone());
    while e.busy() {
        e.step().unwrap();
    }
    let lb = submit_kept(&mut e, b.clone());
    while e.busy() {
        e.step().unwrap();
    }
    // (b starts from the state after the shared 90 tokens, and gives what it gives alone)
    assert_eq!(done(&la).1, 0);
    assert_eq!(done(&lb).1, 90);
    e.model.drop_snapshots();
    assert_eq!(tokens(&la), e.model.generate(&a, 6).unwrap());
    assert_eq!(tokens(&lb), e.model.generate(&b, 6).unwrap());
}

#[test]
#[ignore]
fn drafts_from_the_context_keep_the_output() {
    let Some(m) = model() else {
        eprintln!("no model; skipping");
        return;
    };
    // (a prompt that repeats: the reply follows it, and the context has drafts for it)
    let line: Vec<u32> = (0..12).map(|i| 1000 + i * 97 % 5000).collect();
    let prompt: Vec<u32> = line.iter().cycle().take(12 * 6).copied().collect();
    let mut e = Engine::new(m, 1);
    let want = e.model.generate(&prompt, 40).unwrap();
    let log = submit(&mut e, prompt.clone(), 40);
    while e.busy() {
        e.step().unwrap();
    }
    eprintln!("{} rounds verified drafts, {} kept", e.stats.lookup_rounds, e.stats.lookup_kept);
    assert!(e.stats.lookup_rounds > 0 && e.stats.lookup_kept > 0);
    assert_eq!(tokens(&log), want);
    assert_eq!(done(&log), (Finish::Length, 0, 40));

    // A follow-up from the prompt's snapshot after the rounds' rollbacks
    let mut c = prompt.clone();
    c.extend(&want[..10]);
    let lc = submit(&mut e, c.clone(), 8);
    while e.busy() {
        e.step().unwrap();
    }
    assert_eq!(done(&lc).1, prompt.len());
    e.model.drop_snapshots();
    assert_eq!(tokens(&lc), e.model.generate(&c, 8).unwrap());
}

/// A draft head that writes past a page's end takes the page from a snapshot when the KV arena is
/// full, as the model's own passes do.
#[test]
#[ignore]
fn drafting_makes_room_in_a_full_arena() {
    use opokay_model::{Draft, Speculate, argmax};
    struct Greedy;
    impl Speculate for Greedy {
        fn draft(&mut self, logits: &[f32]) -> Draft {
            Draft::one_hot(argmax(logits))
        }
        fn choose(&mut self, logits: &[f32], draft: Option<&Draft>) -> (u32, bool) {
            let t = argmax(logits);
            (t, draft.is_some_and(|d| d.token == t))
        }
    }
    let Ok(path) = opokay_core::hub::snapshot("Qwen/Qwen3.5-0.8B") else {
        eprintln!("no model; skipping");
        return;
    };
    // (two pages of 128 tokens: one for the snapshot, one for the prompt)
    let mut m = Model::load(&path, Cpu::new(), Options { kv_tokens: 256, slots: 1, snapshots: 1 }).unwrap();
    m.load_mtp(&path).unwrap();
    let mut st = m.new_state().unwrap();
    m.forward(&mut st, &[5, 6, 7], false, false).unwrap();
    assert!(m.snapshot(&st).unwrap());
    m.free_state(st);
    let ids: Vec<u32> = (0..128).map(|i| 100 + i * 37 % 9000).collect();
    let mut st = m.new_state().unwrap();
    let (logits, pend) = m.prefill_mtp(&mut st, &ids).unwrap();
    let mut pend = pend.then(argmax(&logits));
    assert!(!m.spec_round(&mut st, &mut pend, 2, &[], &mut Greedy).unwrap().is_empty());
}
