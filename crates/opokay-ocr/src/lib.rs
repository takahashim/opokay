//! OCR of scanned pages with NDL OCR-Lite's models (github.com/ndl-lab/ndlocr-lite, CC BY 4.0):
//! the layout detector (DEIM) and the line recognizers (PARSeq) run on tract, and the steps
//! around them are ported from its Python (`ocr.py`) so that a page reads as there.

mod cascade;
mod grid_sample;
pub mod image;
pub mod layout;
pub mod model;
pub mod order;
mod pdf;
pub mod rect;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;

use crate::cascade::{Cascade, TIERS};
use crate::image::Rgb;
use crate::model::{Class, Detector, Recognizer};
use crate::rect::Rect;

pub use crate::pdf::{pdf_page, pdf_pages};

/// NDL OCR-Lite's directory of models and settings: `$OPOKAY_NDLOCR`, else
/// `~/.cache/opokay/ocr/ndlocr-lite/src` (a checkout of the repository, its `src`).
pub fn default_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("OPOKAY_NDLOCR") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    home.join(".cache/opokay/ocr/ndlocr-lite/src")
}

/// How the models are run.
#[derive(Clone, Debug)]
pub struct Options {
    /// Threads for the detector and for reading lines.
    pub threads: usize,
    /// Print to stderr how long loading the models, the detector and each recognizer took.
    pub timing: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { threads: 1, timing: false }
    }
}

/// The models: the detector and the recognizers of 30, 50 and 100 characters.
pub struct Ocr {
    detector: Detector,
    recognizers: Cascade,
    timing: bool,
}

/// A recognized line: where it is and what it says.
#[derive(Clone, Debug)]
pub struct Line {
    pub rect: Rect,
    pub kind: Class,
    pub text: String,
}

impl Ocr {
    /// The models in `dir` (see [`default_dir`]).
    pub fn new(dir: &Path, options: &Options) -> Result<Ocr> {
        let (threads, timing) = (options.threads.max(1), options.timing);
        let charset = Arc::new(model::load_charset(&dir.join("config/NDLmoji.yaml"))?);
        let models = dir.join("model");
        let detector_file = model::find_model(&models, "deim-")?;
        let recognizer_files =
            TIERS.iter().map(|t| model::find_model(&models, t.prefix)).collect::<Result<Vec<_>>>()?;
        // (the four loaded side by side, the largest recognizer first: its optimization is most
        // of it)
        std::thread::scope(|s| {
            let loading: Vec<_> = TIERS
                .iter()
                .zip(&recognizer_files)
                .rev()
                .map(|(tier, file)| s.spawn(|| Recognizer::new(file, tier.width, charset.clone(), timing)))
                .collect();
            let detector = Detector::new(&detector_file, threads, timing)?;
            let mut recognizers = Vec::new();
            for h in loading.into_iter().rev() {
                recognizers.push(h.join().map_err(|_| anyhow::anyhow!("loading a recognizer panicked"))??);
            }
            Ok(Ocr { detector, recognizers: Cascade::new(recognizers, threads, timing)?, timing })
        })
    }

    /// The page's lines in reading order (`_run_ocr_on_image_array`).
    pub fn page(&self, img: &Rgb) -> Result<Vec<Line>> {
        let t = std::time::Instant::now();
        let dets = self.detector.detect(img)?;
        if self.timing {
            eprintln!("[ocr] detect: {} in {:.2} s", dets.len(), t.elapsed().as_secs_f64());
        }
        let mut page = layout::page(img.width, img.height, &dets);
        order::reading_order(&mut page);
        layout::add_fallback_lines(&mut page, &dets);
        let lines = page.lines();
        let crops: Vec<Rgb> = lines.iter().map(|l| img.crop(l.rect.x, l.rect.y, l.rect.w, l.rect.h)).collect();
        let predicted: Vec<f64> = lines.iter().map(|l| l.chars.unwrap_or(100.0)).collect();
        let texts = self.recognizers.read(&crops, &predicted)?;
        Ok(lines
            .iter()
            .zip(texts)
            .map(|(l, text)| Line { rect: l.rect, kind: l.kind.expect("a line has a class"), text })
            .collect())
    }
}

/// A page's text: its lines in reading order, one to a line (`page_text` of `ocr.py`).
pub fn page_text(lines: &[Line]) -> String {
    lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n")
}
