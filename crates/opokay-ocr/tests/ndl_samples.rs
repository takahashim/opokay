//! The PNG sample pages of NDL OCR-Lite (its `resource/`) read as its Python reads them: the same
//! lines, boxes and text, compared by digest (`ndl_samples.txt`). Needs the models (a clone of
//! ndl-lab/ndlocr-lite, see `opokay_ocr::default_dir`); skipped without them.
//!
//! cargo test --release -p opokay-ocr --test ndl_samples -- --ignored --nocapture

use opokay_ocr::image::Rgb;

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// A PNG as PIL's `convert("RGB")` makes it (8-bit RGB or RGBA, the alpha dropped).
fn read_png(path: &std::path::Path) -> Rgb {
    let mut dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).unwrap()));
    dec.set_transformations(png::Transformations::EXPAND);
    let mut r = dec.read_info().unwrap();
    let mut buf = vec![0; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    let ch = info.color_type.samples();
    let mut img = Rgb::new(info.width as usize, info.height as usize);
    for p in 0..img.width * img.height {
        for c in 0..3 {
            img.data[p * 3 + c] = buf[p * ch + if ch >= 3 { c } else { 0 }];
        }
    }
    img
}

#[test]
#[ignore]
fn ndl_samples_read_as_the_python() {
    let dir = opokay_ocr::default_dir();
    let resource = dir.parent().unwrap().join("resource");
    if !dir.join("model").exists() {
        eprintln!("skipped: no models in {}", dir.display());
        return;
    }
    let ocr = opokay_ocr::Ocr::new(&dir, &opokay_ocr::Options { threads: 8, timing: false }).unwrap();
    let golden = include_str!("ndl_samples.txt");
    for l in golden.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = l.split(' ').collect();
        let img = read_png(&resource.join(f[0]));
        let lines = ocr.page(&img).unwrap();
        let s: String =
            lines.iter().map(|l| format!("{},{},{},{},{}\n", l.rect.x, l.rect.y, l.rect.w, l.rect.h, l.text)).collect();
        assert_eq!(lines.len(), f[1].parse::<usize>().unwrap(), "{}", f[0]);
        assert_eq!(format!("{:016x}", fnv(&s)), f[2], "{}", f[0]);
        eprintln!("{}: {} lines, the same", f[0], lines.len());
    }
}
