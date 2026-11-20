//! The page's layout as NDL OCR-Lite's XML (`ndl_parser.convert_to_xml_string3`): text blocks with
//! their lines, tables and advertisements with theirs, the lines in no block, in that order. The
//! XML is a small tree here; the attributes keep what their strings would hold.

use crate::model::{CLASSES, Detection};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tag {
    Page,
    TextBlock,
    Block,
    Line,
    /// (割注 lines grouped while the reading order is sorted, `warichu_block.py`)
    Warichu,
}

#[derive(Clone, Debug)]
pub struct Element {
    pub tag: Tag,
    /// Unique in a page (for finding an element again after the tree moves).
    pub id: usize,
    /// (the TYPE attribute)
    pub kind: &'static str,
    pub x: i64,
    pub y: i64,
    pub w: i64,
    pub h: i64,
    /// CONF and PRED_CHAR_CNT as the XML's "%0.3f" strings read back; None when absent.
    pub conf: Option<f64>,
    pub chars: Option<f64>,
    pub order: Option<f64>,
    pub children: Vec<Element>,
}

impl Element {
    pub fn new(tag: Tag, id: usize) -> Element {
        Element {
            tag,
            id,
            kind: "",
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            conf: None,
            chars: None,
            order: None,
            children: Vec::new(),
        }
    }

    /// The LINE elements under this one in document order (`.//LINE`).
    pub fn lines(&self) -> Vec<&Element> {
        let mut out = Vec::new();
        fn walk<'a>(e: &'a Element, out: &mut Vec<&'a Element>) {
            for c in &e.children {
                if c.tag == Tag::Line {
                    out.push(c);
                }
                walk(c, out);
            }
        }
        walk(self, &mut out);
        out
    }

    pub fn lines_mut(&mut self) -> Vec<&mut Element> {
        let mut out = Vec::new();
        fn walk<'a>(e: &'a mut Element, out: &mut Vec<&'a mut Element>) {
            for c in e.children.iter_mut() {
                if c.tag == Tag::Line {
                    // (a LINE has no LINE under it)
                    out.push(c);
                } else {
                    walk(c, out);
                }
            }
        }
        walk(self, &mut out);
        out
    }
}

/// "%0.3f" read back as a float.
fn f3(v: f64) -> f64 {
    format!("{v:.3}").parse().unwrap()
}

fn class(name: &str) -> usize {
    CLASSES.iter().position(|(n, _)| *n == name).unwrap()
}

/// A detection as the lists of `resultobj[1]`: [xmin, ymin, xmax, ymax, conf, pred_char_count].
#[derive(Clone, Copy, Debug)]
struct Det {
    b: [i64; 4],
    conf: f32,
    chars: f32,
}

/// `ndl_parser.point_in_polygon`: 1 inside, -1 outside, 0 on an edge; with `dist`, the distance
/// to the nearest edge, negative outside.
fn point_in_polygon(pt: (i64, i64), poly: &[(i64, i64)], dist: bool) -> f64 {
    let (x, y) = pt;
    let n = poly.len();
    let mut inside = false;
    let mut min_dist = f64::INFINITY;
    let (mut px, mut py) = poly[0];
    let seg = |px: i64, py: i64, x1: i64, y1: i64, x2: i64, y2: i64| -> f64 {
        let len2 = (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1);
        if len2 == 0 {
            return ((px - x1) as f64).hypot((py - y1) as f64);
        }
        let t = (((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) as f64 / len2 as f64).clamp(0.0, 1.0);
        let qx = x1 as f64 + t * (x2 - x1) as f64;
        let qy = y1 as f64 + t * (y2 - y1) as f64;
        (px as f64 - qx).hypot(py as f64 - qy)
    };
    let mut xinters = f64::NAN;
    for i in 1..=n {
        let (sx, sy) = poly[i % n];
        if py.min(sy) < y && y <= py.max(sy) && x <= px.max(sx) {
            if py != sy {
                xinters = (y - py) as f64 * (sx - px) as f64 / (sy - py) as f64 + px as f64;
            }
            if px == sx || x as f64 <= xinters {
                inside = !inside;
            }
        }
        if dist {
            min_dist = min_dist.min(seg(x, y, px, py, sx, sy));
        }
        (px, py) = (sx, sy);
    }
    for i in 0..n {
        let (sx, sy) = poly[i];
        let (ex, ey) = poly[(i + 1) % n];
        if (sy == ey && sy == y && sx.min(ex) <= x && x <= sx.max(ex))
            || (sx == ex && sx == x && sy.min(ey) <= y && y <= sy.max(ey))
        {
            return 0.0;
        }
    }
    match (dist, inside) {
        (true, true) => min_dist,
        (true, false) => -min_dist,
        (false, true) => 1.0,
        (false, false) => -1.0,
    }
}

/// `is_in_block_ad` for a box: whether its center is in the block.
fn center_in(block: &[i64; 4], b: &[i64; 4]) -> bool {
    let (cx, cy) = ((b[0] + b[2]).div_euclid(2), (b[1] + b[3]).div_euclid(2));
    block[0] <= cx && cx <= block[2] && block[1] <= cy && cy <= block[3]
}

const SCORE_THR: f32 = 0.1;
const MIN_BBOX: i64 = 5;

/// The page of `width` x `height` from the detections (`_run_ocr_on_image_array` up to the XML,
/// then `convert_to_xml_string3`).
pub fn page(width: usize, height: usize, dets: &[Detection]) -> Element {
    let mut next = 0;
    let mut new = |tag: Tag| {
        next += 1;
        Element::new(tag, next)
    };
    let mut page = Element::new(Tag::Page, 0);
    (page.w, page.h) = (width as i64, height as i64);
    let tb = class("text_block");
    let ad = class("block_ad");
    let table = class("block_table");
    // (resultobj: the text blocks' boxes, and every class's detections)
    let mut res: Vec<Vec<Det>> = vec![Vec::new(); CLASSES.len()];
    let mut tb_boxes = Vec::new();
    for d in dets {
        let b = d.bbox.map(i64::from);
        if d.class == tb {
            tb_boxes.push(b);
        }
        res[d.class].push(Det { b, conf: d.score, chars: d.chars });
    }
    // (textblock_to_rect: the text blocks as rectangles, the tiny ones left out)
    let polys: Vec<Vec<(i64, i64)>> = tb_boxes
        .iter()
        .filter(|b| !(b[2] - b[0] < MIN_BBOX && b[3] - b[1] < MIN_BBOX))
        .map(|b| vec![(b[0], b[1]), (b[0], b[3]), (b[2], b[3]), (b[2], b[1])])
        .collect();
    // (get_relationship_rect: each line into the first text block, advertisement or table holding
    // its center)
    let mut tb_info: Vec<Option<Vec<(usize, usize)>>> = vec![Some(Vec::new()); polys.len()];
    let mut ad_info: Vec<Vec<(usize, usize)>> = vec![Vec::new(); res[ad].len()];
    let mut table_info: Vec<Vec<(usize, usize)>> = vec![Vec::new(); res[table].len()];
    let mut independent = Vec::new();
    for (c, (name, _)) in CLASSES.iter().enumerate() {
        if !name.starts_with("line_") {
            continue;
        }
        for (j, line) in res[c].iter().enumerate() {
            if line.conf < SCORE_THR {
                continue;
            }
            let cx = (line.b[0] + line.b[2]).div_euclid(2);
            let cy = (line.b[1] + line.b[3]).div_euclid(2);
            if let Some(i) = polys.iter().position(|p| point_in_polygon((cx, cy), p, false) >= 0.0) {
                tb_info[i].as_mut().unwrap().push((c, j));
            } else if let Some(i) = res[ad].iter().position(|a| center_in(&a.b, &line.b)) {
                ad_info[i].push((c, j));
            } else if let Some(i) = res[table].iter().position(|t| center_in(&t.b, &line.b)) {
                table_info[i].push((c, j));
            } else {
                independent.push((c, j));
            }
        }
    }
    // (refine_tb_relationship: a text block inside another goes into it)
    for ci in 0..polys.len() {
        if tb_info[ci].is_none() {
            continue;
        }
        for pi in 0..polys.len() {
            if ci == pi || tb_info[pi].is_none() {
                continue;
            }
            let inside = polys[ci].iter().all(|&p| point_in_polygon(p, &polys[pi], true) >= -50.0);
            if inside {
                let child = tb_info[ci].take().unwrap();
                let parent = tb_info[pi].as_mut().unwrap();
                if child.is_empty() {
                    parent.push((tb, ci));
                } else {
                    parent.extend(child);
                }
                break;
            }
        }
    }
    for info in tb_info.iter_mut().flatten() {
        if info.iter().all(|&(c, _)| c == tb) {
            info.clear();
        }
    }
    let poly_box = |p: &[(i64, i64)]| {
        let (mut x1, mut y1, mut x2, mut y2) = (p[0].0, p[0].1, p[0].0, p[0].1);
        for &(x, y) in &p[1..] {
            (x1, y1, x2, y2) = (x1.min(x), y1.min(y), x2.max(x), y2.max(y));
        }
        (x1, y1, x2 - x1, y2 - y1)
    };
    let line_of = |new: &mut dyn FnMut(Tag) -> Element, c: usize, d: &Det| {
        let mut l = new(Tag::Line);
        l.kind = CLASSES[c].1;
        (l.x, l.y, l.w, l.h) = (d.b[0], d.b[1], d.b[2] - d.b[0], d.b[3] - d.b[1]);
        l.conf = Some(f3(d.conf as f64));
        l.chars = Some(f3(d.chars as f64));
        l
    };
    let block_of = |new: &mut dyn FnMut(Tag) -> Element, kind: &'static str, d: &Det| {
        let mut b = new(Tag::Block);
        b.kind = kind;
        (b.x, b.y, b.w, b.h) = (d.b[0], d.b[1], d.b[2] - d.b[0], d.b[3] - d.b[1]);
        b.conf = Some(f3(d.conf as f64));
        b
    };
    for (i, t) in res[table].iter().enumerate() {
        let mut b = block_of(&mut new, "表組", t);
        for &(c, j) in &table_info[i] {
            let l = &res[c][j];
            if l.conf >= SCORE_THR {
                b.children.push(line_of(&mut new, c, l));
            }
        }
        page.children.push(b);
    }
    for (i, a) in res[ad].iter().enumerate() {
        let mut b = block_of(&mut new, "広告", a);
        for &(c, j) in &ad_info[i] {
            let l = &res[c][j];
            if l.conf >= SCORE_THR {
                b.children.push(line_of(&mut new, c, l));
            }
        }
        page.children.push(b);
    }
    for (j, info) in tb_info.iter().enumerate() {
        let Some(info) = info else { continue };
        let mut t = new(Tag::TextBlock);
        // (the conf of the j-th text block detection, as the Python indexes it)
        t.conf = Some(f3(res[tb][j].conf as f64));
        if info.is_empty() {
            let (x, y, w, h) = poly_box(&polys[j]);
            if w >= MIN_BBOX && h >= MIN_BBOX {
                let mut l = new(Tag::Line);
                l.kind = CLASSES[1].1;
                (l.x, l.y, l.w, l.h) = (x, y, w, h);
                t.children.push(l);
            }
        } else {
            for &(c, i) in info {
                let d = &res[c][i];
                if d.conf < SCORE_THR {
                    continue;
                }
                if c == tb {
                    let (x, y, w, h) = poly_box(&polys[i]);
                    if w >= MIN_BBOX && h >= MIN_BBOX {
                        let mut l = line_of(&mut new, 1, d);
                        (l.x, l.y, l.w, l.h) = (x, y, w, h);
                        t.children.push(l);
                    }
                } else {
                    t.children.push(line_of(&mut new, c, d));
                }
            }
        }
        page.children.push(t);
    }
    for &(c, j) in &independent {
        let d = &res[c][j];
        if d.conf >= SCORE_THR {
            page.children.push(line_of(&mut new, c, d));
        }
    }
    // (the other blocks hold no lines and change no order: left out)
    page
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_and_polygons() {
        let sq = [(0, 0), (0, 10), (10, 10), (10, 0)];
        assert_eq!(point_in_polygon((5, 5), &sq, false), 1.0);
        assert_eq!(point_in_polygon((15, 5), &sq, false), -1.0);
        assert_eq!(point_in_polygon((0, 5), &sq, false), 0.0);
        assert_eq!(point_in_polygon((5, 3), &sq, true), 3.0);
        assert_eq!(point_in_polygon((13, 5), &sq, true), -3.0);
    }
}
