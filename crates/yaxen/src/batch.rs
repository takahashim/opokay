//! Documents read side by side on one engine (`summarize` and `review` of many files).
//!
//! Each document's work runs on a thread of its own, as straight-line code that asks for
//! replies through an [`EngineClient`]; the engine stays on the calling thread, takes the
//! requests of every document as they come, and steps while any is in flight. A document
//! waiting for the summary of its whole thus overlaps with the parts of the others.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use anyhow::{Result, anyhow};
use yaxen_qwen35::QwenOps;
use yaxen_qwen35::engine::{Engine, Event, Request};

/// What a request gave: its tokens, and the seconds from its submission to its first token
/// and to its end.
pub struct Outcome {
    pub tokens: Vec<u32>,
    pub first_s: Option<f64>,
    pub total_s: f64,
}

type Asks = (Vec<Request>, Sender<Result<Vec<Outcome>, String>>);

/// A document's handle on the engine: requests go to the engine's thread, which answers when
/// all of a call's are done.
#[derive(Clone)]
pub struct EngineClient {
    tx: Sender<Asks>,
    /// The model's chat format (for the prompts and the replies' thinking).
    pub format: yaxen_qwen35::Format,
}

impl EngineClient {
    /// Submits `reqs` together and waits for all of them.
    pub fn call(&self, reqs: Vec<Request>) -> Result<Vec<Outcome>> {
        let (tx, rx) = channel();
        self.tx.send((reqs, tx)).map_err(|_| anyhow!("the engine has stopped"))?;
        rx.recv().map_err(|_| anyhow!("the engine has stopped"))?.map_err(|e| anyhow!("{e}"))
    }
}

/// A call in flight: its replies so far and where the answer goes.
struct Call {
    reply: Sender<Result<Vec<Outcome>, String>>,
    out: Vec<Outcome>,
    left: usize,
    start: Instant,
    error: Option<String>,
}

/// Runs `work` on each of `items`, `workers` at a time on threads of their own, with the
/// engine stepping on this thread for all of them. Returns the items' results in order.
pub fn run<B, T, R, F>(engine: &mut Engine<B>, items: Vec<T>, workers: usize, work: F) -> Result<Vec<R>>
where
    B: QwenOps,
    T: Send,
    R: Send,
    F: Fn(&EngineClient, T) -> R + Sync,
{
    let n = items.len();
    let queue: Mutex<Vec<(usize, T)>> = Mutex::new(items.into_iter().enumerate().rev().collect());
    let results: Mutex<Vec<Option<R>>> = Mutex::new((0..n).map(|_| None).collect());
    let format = yaxen_qwen35::Format::of(&engine.model.cfg);
    let (tx, rx) = channel::<Asks>();
    let client = EngineClient { tx, format };
    std::thread::scope(|scope| -> Result<()> {
        for _ in 0..workers.clamp(1, n.max(1)) {
            let client = client.clone();
            let (queue, results, work) = (&queue, &results, &work);
            scope.spawn(move || {
                loop {
                    let Some((i, item)) = queue.lock().unwrap().pop() else { break };
                    let r = work(&client, item);
                    results.lock().unwrap()[i] = Some(r);
                }
            });
        }
        // (the workers' clients are the only senders left: the loop ends when they are done)
        drop(client);
        drive(engine, rx)
    })?;
    Ok(results.into_inner().unwrap().into_iter().map(|r| r.expect("every item ran")).collect())
}

/// The engine's loop: takes the calls as they come, steps while any is in flight, and
/// answers each when its requests are done; ends when no client is left.
fn drive<B: QwenOps>(engine: &mut Engine<B>, rx: Receiver<Asks>) -> Result<()> {
    let (etx, erx) = channel::<(usize, usize, Event)>();
    let mut calls: HashMap<usize, Call> = HashMap::new();
    let mut next = 0usize;
    let mut open = true;
    loop {
        // The events of the last step (a call is answered when all its requests are done).
        for (id, i, ev) in erx.try_iter() {
            let Some(c) = calls.get_mut(&id) else { continue };
            let t = c.start.elapsed().as_secs_f64();
            match ev {
                Event::Token(tok) => {
                    c.out[i].first_s.get_or_insert(t);
                    c.out[i].tokens.push(tok);
                }
                Event::Done { .. } => {
                    c.out[i].total_s = t;
                    c.left -= 1;
                }
                Event::Error(e) => {
                    c.out[i].total_s = t;
                    c.error.get_or_insert(e);
                    c.left -= 1;
                }
            }
            if c.left == 0 {
                let c = calls.remove(&id).unwrap();
                let _ = c.reply.send(match c.error {
                    Some(e) => Err(e),
                    None => Ok(c.out),
                });
            }
        }
        // New calls: waiting for one only when nothing is in flight.
        while open {
            let idle = !engine.busy() && calls.is_empty();
            let got = if idle {
                rx.recv().ok()
            } else {
                match rx.try_recv() {
                    Ok(a) => Some(a),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => None,
                }
            };
            let Some((reqs, reply)) = got else {
                open = false;
                break;
            };
            let id = next;
            next += 1;
            let k = reqs.len();
            if k == 0 {
                let _ = reply.send(Ok(Vec::new()));
                continue;
            }
            let out = (0..k).map(|_| Outcome { tokens: Vec::new(), first_s: None, total_s: 0.0 }).collect();
            calls.insert(id, Call { reply, out, left: k, start: Instant::now(), error: None });
            for (i, req) in reqs.into_iter().enumerate() {
                let etx = etx.clone();
                engine.submit(req, Box::new(move |ev| etx.send((id, i, ev)).is_ok()));
            }
        }
        if !open && !engine.busy() && calls.is_empty() {
            return Ok(());
        }
        if engine.busy() {
            // (a failure of the model ends every call: their senders drop with `calls`)
            engine.step()?;
        }
    }
}

/// The documents to read and where each output goes: with one, `out` (or `out_dir`, or
/// stdout: `None`); with many, `out_dir/NAME.SUFFIX.md` (made if missing). With `skip`, the
/// documents whose output exists are left out.
pub fn outputs(
    files: &[std::path::PathBuf],
    out: Option<&std::path::Path>,
    out_dir: Option<&std::path::Path>,
    suffix: &str,
    skip: bool,
) -> Result<Vec<(std::path::PathBuf, Option<std::path::PathBuf>)>> {
    anyhow::ensure!(files.len() == 1 || out_dir.is_some(), "many files need --out-dir");
    if let Some(d) = out_dir {
        std::fs::create_dir_all(d).map_err(|e| anyhow!("making {}: {e}", d.display()))?;
    }
    // (named by the file's stem; by its whole name when another file has the same stem)
    let stem = |f: &std::path::Path| f.file_stem().map_or_else(|| "out".into(), |s| s.to_string_lossy().into_owned());
    let name = |f: &std::path::Path| f.file_name().map_or_else(|| "out".into(), |s| s.to_string_lossy().into_owned());
    let mut todo = Vec::new();
    for f in files {
        let dest = match (out, out_dir) {
            (Some(o), _) => Some(o.to_path_buf()),
            (None, Some(d)) => {
                let shared = files.iter().filter(|g| stem(g) == stem(f)).count() > 1;
                let base = if shared { name(f) } else { stem(f) };
                Some(d.join(format!("{base}.{suffix}.md")))
            }
            (None, None) => None,
        };
        if skip && dest.as_ref().is_some_and(|d| d.exists()) {
            eprintln!("[{}: skipped, {} exists]", f.display(), dest.as_ref().unwrap().display());
            continue;
        }
        todo.push((f.clone(), dest));
    }
    Ok(todo)
}

/// Writes a document's Markdown to `out` (or stdout).
pub fn write_out(g: &crate::summarize::Gen, out: Option<&std::path::Path>, md: &str) -> Result<()> {
    use std::io::Write;
    match out {
        Some(p) => {
            std::fs::write(p, md).map_err(|e| anyhow!("writing {}: {e}", p.display()))?;
            g.note(&format!("[written to {}]", p.display()));
        }
        None => {
            let mut o = std::io::stdout().lock();
            o.write_all(md.as_bytes())?;
            o.flush()?;
        }
    }
    Ok(())
}

/// The run's result from its documents': one's as it is; of many, an error naming how many
/// failed (each was noted as it did).
pub fn finish(mut results: Vec<Result<()>>) -> Result<()> {
    if results.len() == 1 {
        return results.remove(0);
    }
    let failed = results.iter().filter(|r| r.is_err()).count();
    anyhow::ensure!(failed == 0, "{failed} of {} documents failed", results.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_sharing_a_stem_keep_their_extensions() {
        let d = std::env::temp_dir().join(format!("yaxen-outputs-{}", std::process::id()));
        let files: Vec<std::path::PathBuf> = ["a/b.epub", "c/b.pdf", "d.txt"].iter().map(Into::into).collect();
        let todo = outputs(&files, None, Some(&d), "summary", false).unwrap();
        let names: Vec<_> = todo.iter().map(|(_, o)| o.as_ref().unwrap().file_name().unwrap().to_owned()).collect();
        assert_eq!(names, ["b.epub.summary.md", "b.pdf.summary.md", "d.summary.md"]);
        let _ = std::fs::remove_dir(&d);
    }
}
