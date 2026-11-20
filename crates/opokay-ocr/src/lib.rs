//! OCR of scanned pages with NDL OCR-Lite's models (github.com/ndl-lab/ndlocr-lite, CC BY 4.0):
//! the layout detector (DEIM) and the line recognizers (PARSeq) run on tract, and the steps
//! around them are ported from its Python (`ocr.py`) so that a page reads as there.

mod grid_sample;
pub mod image;
pub mod layout;
pub mod model;
pub mod order;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, ensure};

use crate::image::Rgb;
use crate::layout::{Element, Tag};
use crate::model::{Detector, Recognizer};

/// NDL OCR-Lite's directory of models and settings: `$OPOKAY_NDLOCR`, else
/// `~/.cache/opokay/ocr/ndlocr-lite/src` (a checkout of the repository, its `src`).
pub fn default_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("OPOKAY_NDLOCR") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    home.join(".cache/opokay/ocr/ndlocr-lite/src")
}

/// The models: the detector and the recognizers of 30, 50 and 100 characters.
pub struct Ocr {
    detector: Detector,
    rec: [Recognizer; 3],
    threads: usize,
}

/// A recognized line: where it is and what it says.
#[derive(Clone, Debug)]
pub struct Line {
    pub x: i64,
    pub y: i64,
    pub w: i64,
    pub h: i64,
    pub kind: &'static str,
    pub text: String,
}

impl Ocr {
    /// The models in `dir` (see [`default_dir`]), `threads` for the detector and for the lines.
    pub fn new(dir: &Path, threads: usize) -> Result<Ocr> {
        let model = dir.join("model");
        let find = |prefix: &str| -> Result<PathBuf> {
            let mut names: Vec<PathBuf> = std::fs::read_dir(&model)
                .with_context(|| format!("reading {} (NDL OCR-Lite's models)", model.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with(prefix) && n.ends_with(".onnx"))
                })
                .collect();
            names.sort();
            names.pop().with_context(|| format!("no {prefix}*.onnx in {}", model.display()))
        };
        let charset_file = dir.join("config/NDLmoji.yaml");
        let yaml =
            std::fs::read_to_string(&charset_file).with_context(|| format!("reading {}", charset_file.display()))?;
        let charset = Arc::new(model::charset(&yaml)?);
        let threads = threads.max(1);
        let (p30, p50, p100, pdet) = (
            find("parseq-ndl-24x256-30-")?,
            find("parseq-ndl-24x384-50-")?,
            find("parseq-ndl-24x768-100-")?,
            find("deim-")?,
        );
        // (the four loaded side by side: the largest recognizer's optimization is most of it)
        std::thread::scope(|s| {
            let r100 = s.spawn(|| Recognizer::new(&p100, 768, charset.clone()));
            let r50 = s.spawn(|| Recognizer::new(&p50, 384, charset.clone()));
            let r30 = s.spawn(|| Recognizer::new(&p30, 256, charset.clone()));
            let det = Detector::new(&pdet, threads)?;
            let join = |h: std::thread::ScopedJoinHandle<'_, Result<Recognizer>>| {
                h.join().map_err(|_| anyhow::anyhow!("loading a recognizer panicked"))?
            };
            Ok(Ocr { detector: det, rec: [join(r30)?, join(r50)?, join(r100)?], threads })
        })
    }

    /// The page's lines in reading order (`_run_ocr_on_image_array`).
    pub fn page(&self, img: &Rgb) -> Result<Vec<Line>> {
        let timing = std::env::var_os("OPOKAY_OCR_TIMING").is_some();
        let t = std::time::Instant::now();
        let dets = self.detector.detect(img)?;
        if timing {
            eprintln!("[ocr] detect: {} in {:.2} s", dets.len(), t.elapsed().as_secs_f64());
        }
        let mut page = layout::page(img.width, img.height, &dets);
        order::reading_order(&mut page);
        if page.lines().is_empty() && !dets.is_empty() {
            // (no line in the layout: every detection as a line, as the Python falls back to)
            let mut id = 1_000_000;
            for d in &dets {
                let [x0, y0, x1, y1] = d.bbox.map(i64::from);
                if x1 - x0 <= 0 || y1 - y0 <= 0 {
                    continue;
                }
                id += 1;
                let mut l = Element::new(Tag::Line, id);
                l.kind = "本文";
                (l.x, l.y, l.w, l.h) = (x0, y0, x1 - x0, y1 - y0);
                l.chars = Some(format!("{:.3}", d.chars as f64).parse()?);
                page.children.push(l);
            }
        }
        let lines = page.lines();
        let crops: Vec<Rgb> = lines.iter().map(|l| img.crop(l.x, l.y, l.w, l.h)).collect();
        let chars: Vec<f64> = lines.iter().map(|l| l.chars.unwrap_or(100.0)).collect();
        let texts = self.cascade(&crops, &chars)?;
        Ok(lines
            .iter()
            .zip(texts)
            .map(|(l, text)| Line { x: l.x, y: l.y, w: l.w, h: l.h, kind: l.kind, text })
            .collect())
    }

    /// Each crop read by the recognizer of its predicted size, again by the next larger one when
    /// the text fills it (25 characters of 30, 45 of 50), and a full line of the largest (98 of
    /// 100) read again in halves when it is wide (`process_cascade`).
    fn cascade(&self, crops: &[Rgb], chars: &[f64]) -> Result<Vec<String>> {
        let mut tier: Vec<usize> = chars
            .iter()
            .map(|&c| {
                if c == 3.0 {
                    0
                } else if c == 2.0 {
                    1
                } else {
                    2
                }
            })
            .collect();
        let mut out: Vec<Option<String>> = vec![None; crops.len()];
        for t in 0..3 {
            let todo: Vec<usize> = (0..crops.len()).filter(|&i| out[i].is_none() && tier[i] == t).collect();
            let t0 = std::time::Instant::now();
            let read = self.read_all(t, todo.iter().map(|&i| &crops[i]).collect())?;
            if std::env::var_os("OPOKAY_OCR_TIMING").is_some() {
                eprintln!("[ocr] recognizer {t}: {} lines in {:.2} s", todo.len(), t0.elapsed().as_secs_f64());
            }
            for (&i, s) in todo.iter().zip(read) {
                let n = s.chars().count();
                match t {
                    0 if n >= 25 => tier[i] = 1,
                    1 if n >= 45 => tier[i] = 2,
                    _ => out[i] = Some(s),
                }
            }
        }
        // (the halves of the wide lines that filled the largest)
        let full: Vec<usize> = (0..crops.len())
            .filter(|&i| out[i].as_ref().unwrap().chars().count() >= 98 && crops[i].height < crops[i].width)
            .collect();
        let mut halves = Vec::new();
        for &i in &full {
            let c = &crops[i];
            let half = (c.width / 2) as i64;
            halves.push(c.crop(0, 0, half, c.height as i64));
            halves.push(c.crop(half, 0, c.width as i64 - half, c.height as i64));
        }
        let read = self.read_all(2, halves.iter().collect())?;
        for (k, &i) in full.iter().enumerate() {
            out[i] = Some(format!("{}{}", read[2 * k], read[2 * k + 1]));
        }
        Ok(out.into_iter().map(Option::unwrap).collect())
    }

    /// The crops read by recognizer `t`, `threads` at a time.
    fn read_all(&self, t: usize, crops: Vec<&Rgb>) -> Result<Vec<String>> {
        let next = AtomicUsize::new(0);
        let mut out: Vec<Option<Result<String>>> = (0..crops.len()).map(|_| None).collect();
        let slots: Vec<std::sync::Mutex<Option<Result<String>>>> =
            (0..crops.len()).map(|_| Default::default()).collect();
        std::thread::scope(|s| {
            for _ in 0..self.threads.min(crops.len()) {
                s.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= crops.len() {
                            break;
                        }
                        *slots[i].lock().unwrap() = Some(self.rec[t].read(crops[i]));
                    }
                });
            }
        });
        for (o, s) in out.iter_mut().zip(slots) {
            *o = s.into_inner().unwrap();
        }
        out.into_iter().map(|o| o.unwrap()).collect()
    }
}

/// A page's text: its lines in reading order, one to a line (`page_text` of `ocr.py`).
pub fn page_text(lines: &[Line]) -> String {
    lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n")
}

/// The number of pages of a PDF (`pdfinfo`).
pub fn pdf_pages(pdf: &Path) -> Result<usize> {
    let out = std::process::Command::new("pdfinfo").arg(pdf).output().context("running pdfinfo (poppler-utils)")?;
    ensure!(out.status.success(), "pdfinfo failed: {}", String::from_utf8_lossy(&out.stderr).trim());
    let info = String::from_utf8_lossy(&out.stdout);
    let n = info.lines().find_map(|l| l.strip_prefix("Pages:")).context("no page count from pdfinfo")?;
    Ok(n.trim().parse()?)
}

/// Page `n` (from 1) of a PDF at `dpi`, from `pdftoppm`.
pub fn pdf_page(pdf: &Path, n: usize, dpi: u32) -> Result<Rgb> {
    let out = std::process::Command::new("pdftoppm")
        .args(["-r", &dpi.to_string(), "-f", &n.to_string(), "-l", &n.to_string(), "-singlefile"])
        .arg(pdf)
        .output()
        .context("running pdftoppm (poppler-utils)")?;
    ensure!(out.status.success(), "pdftoppm failed: {}", String::from_utf8_lossy(&out.stderr).trim());
    Rgb::from_ppm(&out.stdout)
}
