//! OCR of PPM images or PDF pages for comparing with NDL OCR-Lite's Python:
//! ocr_check OUT_DIR FILE.ppm... (each page's lines to OUT_DIR/NAME.rs.json, with the seconds)
use std::time::Instant;

fn esc(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let threads = std::env::var("THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let t = Instant::now();
    let ocr = opokay_ocr::Ocr::new(
        &opokay_ocr::default_dir(),
        &opokay_ocr::Options { threads, timing: std::env::var_os("OPOKAY_OCR_TIMING").is_some() },
    )?;
    eprintln!("models loaded in {:.1} s", t.elapsed().as_secs_f64());
    for f in &a[2..] {
        let img = opokay_ocr::image::Rgb::from_ppm(&std::fs::read(f)?)?;
        let t = Instant::now();
        let lines = ocr.page(&img)?;
        let secs = t.elapsed().as_secs_f64();
        let name = std::path::Path::new(f).file_stem().unwrap().to_string_lossy().into_owned();
        let body: Vec<String> = lines
            .iter()
            .map(|l| format!("[{},{},{},{},{}]", l.rect.x, l.rect.y, l.rect.w, l.rect.h, esc(&l.text)))
            .collect();
        std::fs::write(format!("{}/{name}.rs.json", a[1]), format!("[{}]\n", body.join(",")))?;
        eprintln!("{name}: {} lines in {secs:.2} s", lines.len());
    }
    Ok(())
}
