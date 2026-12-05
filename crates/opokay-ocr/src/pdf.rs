//! A scanned PDF's pages as images, from poppler's tools (`pdfinfo`, `pdftoppm`).

use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::image::Rgb;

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
