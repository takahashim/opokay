//! `opokay ocr PDF...`: the text of scanned PDFs (opokay-ocr: NDL OCR-Lite's models on the
//! CPU), page by page into `ocr/STEM.txt` beside each (`doc::ocr_path`), where the documents'
//! commands read it in place of the PDF. A PDF without text and without that file is read so
//! when it is opened (`doc::open`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Args;

#[derive(Args, Clone)]
pub struct OcrArgs {
    /// The PDF files (scans).
    #[arg(required = true)]
    pub files: Vec<PathBuf>,
    /// The text here (one file) instead of ocr/STEM.txt beside it.
    #[arg(short, long)]
    pub out: Option<PathBuf>,
    /// Pages rendered at this resolution (`pdftoppm -r`).
    #[arg(long, default_value_t = 300)]
    pub dpi: u32,
    /// Threads for the detector and the lines (by default the CPUs, at most 8).
    #[arg(long)]
    pub threads: Option<usize>,
    /// Read again a PDF whose ocr/STEM.txt exists.
    #[arg(long)]
    pub force: bool,
}

pub fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)
}

/// The NDL OCR-Lite models (`OPOKAY_NDLOCR`, by default `~/.cache/opokay/ocr/ndlocr-lite/src`).
pub fn models(threads: usize) -> Result<opokay_ocr::Ocr> {
    let dir = opokay_ocr::default_dir();
    let t = Instant::now();
    let options = opokay_ocr::Options { threads, timing: std::env::var_os("OPOKAY_OCR_TIMING").is_some() };
    let ocr = opokay_ocr::Ocr::new(&dir, &options).with_context(|| {
        format!(
            "loading NDL OCR-Lite's models from {} (git clone https://github.com/ndl-lab/ndlocr-lite \
             ~/.cache/opokay/ocr/ndlocr-lite, or set OPOKAY_NDLOCR to its src)",
            dir.display()
        )
    })?;
    eprintln!("[ocr: the models loaded in {:.1} s]", t.elapsed().as_secs_f64());
    Ok(ocr)
}

/// A PDF's text: its pages in order, each ending with a newline and a form feed (as
/// `pdftotext`'s pages end).
pub fn pdf_text(ocr: &opokay_ocr::Ocr, pdf: &Path, dpi: u32) -> Result<String> {
    let pages = opokay_ocr::pdf_pages(pdf)?;
    let name = pdf.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let t = Instant::now();
    let mut text = String::new();
    for n in 1..=pages {
        let img = opokay_ocr::pdf_page(pdf, n, dpi)?;
        let lines = ocr.page(&img).with_context(|| format!("page {n} of {}", pdf.display()))?;
        text.push_str(&opokay_ocr::page_text(&lines));
        text.push_str("\n\u{c}");
        eprint!("\r[ocr {name}: {n}/{pages} pages]");
    }
    eprintln!(
        "\r[ocr {name}: {pages} pages, {} characters in {:.1} s]",
        text.chars().count(),
        t.elapsed().as_secs_f64()
    );
    Ok(text)
}

/// Writes `text` to `dest` whole (a reader at the same time sees the old file or the new).
pub fn write(dest: &Path, text: &str) -> Result<()> {
    if let Some(d) = dest.parent() {
        std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
    }
    let tmp = dest.with_extension(format!("part{}", std::process::id()));
    std::fs::write(&tmp, text).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, dest).with_context(|| format!("writing {}", dest.display()))?;
    Ok(())
}

pub fn run(args: &OcrArgs) -> Result<()> {
    anyhow::ensure!(args.out.is_none() || args.files.len() == 1, "-o is for one file");
    let todo: Vec<(&PathBuf, PathBuf)> = args
        .files
        .iter()
        .map(|f| {
            let stem = f.file_stem().and_then(|s| s.to_str()).unwrap_or("document");
            (f, args.out.clone().unwrap_or_else(|| crate::doc::ocr_path(f, stem)))
        })
        .filter(|(f, dest)| {
            let keep = args.force || args.out.is_some() || !dest.exists();
            if !keep {
                eprintln!("[{}: skipped, {} exists]", f.display(), dest.display());
            }
            keep
        })
        .collect();
    if todo.is_empty() {
        return Ok(());
    }
    let ocr = models(args.threads.unwrap_or_else(threads))?;
    for (f, dest) in todo {
        let text = pdf_text(&ocr, f, args.dpi)?;
        write(&dest, &text)?;
        eprintln!("[written to {}]", dest.display());
    }
    Ok(())
}
