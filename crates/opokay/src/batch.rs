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
use opokay_model::Backend;
use opokay_model::engine::{Engine, Event, Request};

/// What a request gave: its tokens, and the seconds from its submission to its first token
/// and to its end.
pub struct Outcome {
    pub tokens: Vec<u32>,
    pub first_s: Option<f64>,
    pub total_s: f64,
    /// Prompt tokens taken from a snapshot instead of read.
    pub reused: usize,
}

/// What the engine tells a call: a request done (by its index), or the call failed.
enum Msg {
    Done(usize, Outcome),
    Failed(String),
}

type Asks = (Vec<Request>, Sender<Msg>);

/// A document's handle on the engine: requests go to the engine's thread, which answers when
/// all of a call's are done.
#[derive(Clone)]
pub struct EngineClient {
    tx: Sender<Asks>,
    /// The model's chat format (for the prompts and the replies' thinking).
    pub format: opokay_model::Format,
}

impl EngineClient {
    /// Submits `reqs` together and waits for all of them, calling `on_done` with each
    /// request's index and outcome as it ends.
    pub fn call(&self, reqs: Vec<Request>, on_done: &mut dyn FnMut(usize, &Outcome)) -> Result<Vec<Outcome>> {
        let n = reqs.len();
        let (tx, rx) = channel();
        self.tx.send((reqs, tx)).map_err(|_| anyhow!("the engine has stopped"))?;
        let mut out: Vec<Option<Outcome>> = (0..n).map(|_| None).collect();
        for _ in 0..n {
            match rx.recv().map_err(|_| anyhow!("the engine has stopped"))? {
                Msg::Done(i, o) => {
                    on_done(i, &o);
                    out[i] = Some(o);
                }
                Msg::Failed(e) => return Err(anyhow!("{e}")),
            }
        }
        Ok(out.into_iter().map(|o| o.expect("every request ended")).collect())
    }
}

/// A call in flight: its replies so far and where the answer goes.
struct Call {
    reply: Sender<Msg>,
    out: Vec<Option<Outcome>>,
    left: usize,
    start: Instant,
    error: Option<String>,
}

/// Runs `work` on each of `items`, `workers` at a time on threads of their own, with the
/// engine stepping on this thread for all of them. Returns the items' results in order.
pub fn run<B, T, R, F>(engine: &mut Engine<B>, items: Vec<T>, workers: usize, work: F) -> Result<Vec<R>>
where
    B: Backend,
    T: Send,
    R: Send,
    F: Fn(&EngineClient, T) -> R + Sync,
{
    let n = items.len();
    let queue: Mutex<Vec<(usize, T)>> = Mutex::new(items.into_iter().enumerate().rev().collect());
    let results: Mutex<Vec<Option<R>>> = Mutex::new((0..n).map(|_| None).collect());
    let format = opokay_model::Format::of(&engine.model.cfg);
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
fn drive<B: Backend>(engine: &mut Engine<B>, rx: Receiver<Asks>) -> Result<()> {
    let (etx, erx) = channel::<(usize, usize, Event)>();
    let mut calls: HashMap<usize, Call> = HashMap::new();
    let mut next = 0usize;
    let mut open = true;
    // (while a reply is long in coming, a line every minute says how far the engine is)
    let mut last_news = Instant::now();
    loop {
        // The events of the last step (a call is answered when all its requests are done).
        for (id, i, ev) in erx.try_iter() {
            let Some(c) = calls.get_mut(&id) else { continue };
            let t = c.start.elapsed().as_secs_f64();
            let Some(o) = c.out[i].as_mut() else { continue };
            match ev {
                Event::Token(tok) => {
                    o.first_s.get_or_insert(t);
                    o.tokens.push(tok);
                }
                Event::Done { reused, .. } => {
                    o.total_s = t;
                    o.reused = reused;
                    c.left -= 1;
                    if c.error.is_none() {
                        let _ = c.reply.send(Msg::Done(i, c.out[i].take().unwrap()));
                    }
                    last_news = Instant::now();
                }
                Event::Error(e) => {
                    c.left -= 1;
                    if c.error.is_none() {
                        let _ = c.reply.send(Msg::Failed(e.clone()));
                    }
                    c.error.get_or_insert(e);
                }
            }
            if c.left == 0 {
                calls.remove(&id);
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
                // (a call of nothing: answered as it waits for no reply)
                drop(reply);
                continue;
            }
            let out =
                (0..k).map(|_| Some(Outcome { tokens: Vec::new(), first_s: None, total_s: 0.0, reused: 0 })).collect();
            calls.insert(id, Call { reply, out, left: k, start: Instant::now(), error: None });
            for (i, req) in reqs.into_iter().enumerate() {
                let etx = etx.clone();
                engine.submit(req, Box::new(move |ev| etx.send((id, i, ev)).is_ok()));
            }
        }
        if !open && !engine.busy() && calls.is_empty() {
            return Ok(());
        }
        if last_news.elapsed().as_secs() >= 60 && !calls.is_empty() {
            last_news = Instant::now();
            let outs = || calls.values().flat_map(|c| c.out.iter().flatten());
            let writing = outs().filter(|o| o.first_s.is_some()).count();
            let tokens: usize = outs().map(|o| o.tokens.len()).sum();
            let waiting = outs().count() - writing;
            eprintln!(
                "[working: {writing} replies being written ({tokens} tokens so far), {waiting} prompts waiting or being read]"
            );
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
/// The documents of `todo` opened with `open`, before loading. With many, one that fails (a
/// scanned PDF without text, say) is left out and told, its error kept for [`finish`].
pub fn open_all<D>(
    todo: Vec<(std::path::PathBuf, Option<std::path::PathBuf>)>,
    many: bool,
    mut open: impl FnMut(std::path::PathBuf, Option<std::path::PathBuf>) -> Result<D>,
) -> Result<(Vec<D>, Vec<Result<()>>)> {
    let (mut docs, mut unread) = (Vec::new(), Vec::new());
    for (file, out) in todo {
        let name = file.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
        match open(file, out) {
            Ok(d) => docs.push(d),
            Err(e) if many => {
                eprintln!("[{name}] failed: {e:#}");
                unread.push(Err(e));
            }
            Err(e) => return Err(e),
        }
    }
    Ok((docs, unread))
}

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
        let d = std::env::temp_dir().join(format!("opokay-outputs-{}", std::process::id()));
        let files: Vec<std::path::PathBuf> = ["a/b.epub", "c/b.pdf", "d.txt"].iter().map(Into::into).collect();
        let todo = outputs(&files, None, Some(&d), "summary", false).unwrap();
        let names: Vec<_> = todo.iter().map(|(_, o)| o.as_ref().unwrap().file_name().unwrap().to_owned()).collect();
        assert_eq!(names, ["b.epub.summary.md", "b.pdf.summary.md", "d.summary.md"]);
        let _ = std::fs::remove_dir(&d);
    }
}
