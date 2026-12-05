//! The layout and the reading order of made-up detections, pinned by a digest of the whole tree
//! (ids, tags, kinds, boxes, confidences, ranks), taken from the code as it was ported from
//! NDL OCR-Lite's Python. The sample pages cover few of the branches (割注 lines, text blocks
//! inside text blocks, detections near the thresholds); these pages cover the rest, so that a
//! change to how the code is arranged shows if it changes a result.

use opokay_ocr::layout::{self, Element};
use opokay_ocr::model::{Class, Detection};
use opokay_ocr::order;
use opokay_ocr::rect::Rect;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn fnv(h: &mut u64, s: &str) {
    for b in s.bytes() {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
}

fn dump(e: &Element, out: &mut String) {
    out.push_str(&format!(
        "{:?}#{} {} {},{},{},{} {:?} {:?} {:?}[",
        e.tag,
        e.id,
        e.kind.map_or("", Class::label),
        e.rect.x,
        e.rect.y,
        e.rect.w,
        e.rect.h,
        e.conf,
        e.chars,
        e.order
    ));
    for c in &e.children {
        dump(c, out);
    }
    out.push_str("]\n");
}

/// One made-up page: text blocks with lines of every kind in and around them, tables,
/// advertisements and the other blocks, a few of them tiny, overlapping or of a low score.
fn page(rng: &mut Lcg) -> (usize, usize, Vec<Detection>) {
    let (w, h) = (400 + rng.below(1200) as usize, 400 + rng.below(1600) as usize);
    let mut dets = Vec::new();
    let mut add = |rng: &mut Lcg, class: usize, x: i32, y: i32, bw: i32, bh: i32| {
        let score = [0.05f32, 0.09, 0.1, 0.3, 0.6, 0.95][rng.below(6) as usize];
        let chars = [1.0f32, 2.0, 3.0, 2.4][rng.below(4) as usize];
        // (a detection under the detector's own threshold never gets here)
        if score > 0.25 || rng.below(5) == 0 {
            dets.push(Detection {
                class: Class::ALL[class],
                bbox: Rect::from_xyxy(x as i64, y as i64, (x + bw) as i64, (y + bh) as i64),
                score,
                chars,
            });
        }
    };
    for _ in 0..rng.below(4) {
        let (x, y) = (rng.below(w as u64 / 2) as i32, rng.below(h as u64 / 2) as i32);
        let (bw, bh) = (20 + rng.below(w as u64 / 2) as i32, 20 + rng.below(h as u64 / 2) as i32);
        add(rng, 0, x, y, bw, bh);
        if rng.below(3) == 0 {
            // a text block inside it
            add(rng, 0, x + 5, y + 5, bw / 2, bh / 2);
        }
        let vertical = rng.below(2) == 0;
        for k in 0..rng.below(14) as i32 {
            let class = [1, 1, 1, 2, 3, 4, 4, 5, 16][rng.below(9) as usize];
            let (lw, lh) =
                if vertical { (14 + rng.below(8) as i32, bh / 2) } else { (bw / 2, 14 + rng.below(8) as i32) };
            let (lx, ly) = if vertical {
                (x + bw - 20 * (k + 1), y + rng.below(6) as i32)
            } else {
                (x + rng.below(6) as i32, y + 18 * k)
            };
            add(rng, class, lx, ly, lw, lh);
        }
    }
    for class in [6, 7, 8, 9, 10, 11, 12, 13, 14] {
        if rng.below(3) == 0 {
            let (x, y) = (rng.below(w as u64 / 2) as i32, rng.below(h as u64 / 2) as i32);
            add(rng, class, x, y, 30, 40);
        }
    }
    for class in [7, 15] {
        if rng.below(2) == 0 {
            let (x, y) = (rng.below(w as u64 / 2) as i32, rng.below(h as u64 / 2) as i32);
            add(rng, class, x, y, 200, 200);
            add(rng, 1, x + 20, y + 20, 100, 16);
        }
    }
    for _ in 0..rng.below(5) {
        let class = [1, 2, 4, 16][rng.below(4) as usize];
        let (x, y) = (rng.below(w as u64) as i32, rng.below(h as u64) as i32);
        let (bw, bh) = (1 + rng.below(80) as i32, 1 + rng.below(40) as i32);
        add(rng, class, x, y, bw, bh);
    }
    (w, h, dets)
}

#[test]
fn layout_and_reading_order_of_made_up_pages_are_as_ported() {
    let mut rng = Lcg(20261205);
    let mut digest = 0xcbf29ce484222325u64;
    let mut lines = 0;
    for _ in 0..400 {
        let (w, h, dets) = page(&mut rng);
        let mut p = layout::page(w, h, &dets);
        order::reading_order(&mut p);
        let mut s = String::new();
        dump(&p, &mut s);
        lines += p.lines().len();
        fnv(&mut digest, &s);
    }
    assert_eq!((lines, format!("{digest:016x}")), (LINES, DIGEST.to_string()));
}

const LINES: usize = 2691;
const DIGEST: &str = "ba7983828a1cb310";
