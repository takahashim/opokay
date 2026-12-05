//! The page's layout as NDL OCR-Lite's XML (`ndl_parser.convert_to_xml_string3`): text blocks with
//! their lines, tables and advertisements with theirs, the lines in no block, in that order. The
//! XML is a small tree here; the attributes keep what their strings would hold.
//!
//! [`page`] is the Python's steps one after another: the detections by class, the text blocks as
//! rectangles, each line to the block that holds it (`get_relationship_rect`), text blocks inside
//! text blocks merged (`refine_tb_relationship`), then the tree.

use crate::model::{Class, Detection};
use crate::rect::Rect;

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
    /// (the TYPE attribute): the class of a line, "表組" or "広告" of a block, none of a text
    /// block or the page.
    pub kind: Option<Class>,
    pub rect: Rect,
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
            kind: None,
            rect: Rect::default(),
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

/// Detections under this score hold no line (`get_relationship_rect`'s `score_thr`). The
/// detector's own threshold (`Detector::conf_threshold`) is higher, so it acts only if that is
/// lowered.
const SCORE_THR: f32 = 0.1;
const MIN_BBOX: i64 = 5;
/// Ids of the lines `add_fallback_lines` makes (a page has fewer elements than this).
const FALLBACK_ID_BASE: usize = 1_000_000;

/// A detection as the lists of `resultobj[1]`: its box, conf and pred_char_count.
#[derive(Clone, Copy, Debug)]
struct Det {
    rect: Rect,
    conf: f32,
    chars: f32,
}

/// A detection by its class and its position among that class's. A text block's position is
/// among the blocks kept (see [`TextBlock`]), as the Python indexes them.
#[derive(Clone, Copy, Debug)]
struct DetRef {
    class: Class,
    index: usize,
}

/// The detections of each class, in the model's order (`resultobj`).
struct Detections {
    by_class: Vec<Vec<Det>>,
}

impl Detections {
    fn new(dets: &[Detection]) -> Detections {
        let mut by_class = vec![Vec::new(); Class::ALL.len()];
        for d in dets {
            by_class[d.class as usize].push(Det { rect: d.bbox, conf: d.score, chars: d.chars });
        }
        Detections { by_class }
    }

    fn of(&self, class: Class) -> &[Det] {
        &self.by_class[class as usize]
    }

    fn get(&self, r: DetRef) -> &Det {
        &self.of(r.class)[r.index]
    }
}

/// What a text block holds once the lines are assigned.
enum Lines {
    Own(Vec<DetRef>),
    /// It lay inside another text block, which holds its lines now.
    Merged,
}

/// A text block as a rectangle (`textblock_to_rect`: the tiny ones are left out, so a block's
/// position is not its detection's; the Python reads the detections by it all the same).
struct TextBlock {
    poly: Vec<(i64, i64)>,
    lines: Lines,
}

/// Which block holds each line (`get_relationship_rect`).
struct Assignment {
    text_blocks: Vec<TextBlock>,
    ads: Vec<Vec<DetRef>>,
    tables: Vec<Vec<DetRef>>,
    /// The lines in no block.
    independent: Vec<DetRef>,
}

fn rect_polygon(b: &Rect) -> Vec<(i64, i64)> {
    let [x0, y0, x1, y1] = b.xyxy();
    vec![(x0, y0), (x0, y1), (x1, y1), (x1, y0)]
}

/// The bounding box of a polygon.
fn poly_box(p: &[(i64, i64)]) -> Rect {
    let (mut x1, mut y1, mut x2, mut y2) = (p[0].0, p[0].1, p[0].0, p[0].1);
    for &(x, y) in &p[1..] {
        (x1, y1, x2, y2) = (x1.min(x), y1.min(y), x2.max(x), y2.max(y));
    }
    Rect { x: x1, y: y1, w: x2 - x1, h: y2 - y1 }
}

/// Each line (of the score to count) into the first text block, advertisement or table holding
/// its center.
fn assign_lines(res: &Detections) -> Assignment {
    let text_blocks: Vec<TextBlock> = res
        .of(Class::TextBlock)
        .iter()
        .filter(|d| !(d.rect.w < MIN_BBOX && d.rect.h < MIN_BBOX))
        .map(|d| TextBlock { poly: rect_polygon(&d.rect), lines: Lines::Own(Vec::new()) })
        .collect();
    let mut a = Assignment {
        text_blocks,
        ads: vec![Vec::new(); res.of(Class::BlockAd).len()],
        tables: vec![Vec::new(); res.of(Class::BlockTable).len()],
        independent: Vec::new(),
    };
    for class in Class::ALL.into_iter().filter(|c| c.is_line()) {
        for (index, line) in res.of(class).iter().enumerate() {
            if line.conf < SCORE_THR {
                continue;
            }
            let r = DetRef { class, index };
            let center = line.rect.center();
            if let Some(i) = a.text_blocks.iter().position(|b| point_in_polygon(center, &b.poly, false) >= 0.0) {
                match &mut a.text_blocks[i].lines {
                    Lines::Own(v) => v.push(r),
                    Lines::Merged => unreachable!("nothing is merged yet"),
                }
            } else if let Some(i) = res.of(Class::BlockAd).iter().position(|b| b.rect.contains(center)) {
                a.ads[i].push(r);
            } else if let Some(i) = res.of(Class::BlockTable).iter().position(|b| b.rect.contains(center)) {
                a.tables[i].push(r);
            } else {
                a.independent.push(r);
            }
        }
    }
    a
}

/// A text block inside another goes into it, with its lines (or, without any, as a line of its
/// own); a block of nothing but blocks holds none.
fn nest_text_blocks(blocks: &mut [TextBlock]) {
    for ci in 0..blocks.len() {
        if matches!(blocks[ci].lines, Lines::Merged) {
            continue;
        }
        for pi in 0..blocks.len() {
            if ci == pi || matches!(blocks[pi].lines, Lines::Merged) {
                continue;
            }
            let inside = blocks[ci].poly.iter().all(|&p| point_in_polygon(p, &blocks[pi].poly, true) >= -50.0);
            if inside {
                let Lines::Own(child) = std::mem::replace(&mut blocks[ci].lines, Lines::Merged) else {
                    unreachable!("checked above")
                };
                let Lines::Own(parent) = &mut blocks[pi].lines else { unreachable!("checked above") };
                if child.is_empty() {
                    parent.push(DetRef { class: Class::TextBlock, index: ci });
                } else {
                    parent.extend(child);
                }
                break;
            }
        }
    }
    for b in blocks {
        if let Lines::Own(v) = &mut b.lines
            && v.iter().all(|r| r.class == Class::TextBlock)
        {
            v.clear();
        }
    }
}

/// The tree's elements, numbered in the order they are made.
struct Builder<'a> {
    next: usize,
    res: &'a Detections,
}

impl Builder<'_> {
    fn element(&mut self, tag: Tag) -> Element {
        self.next += 1;
        Element::new(tag, self.next)
    }

    fn line(&mut self, class: Class, d: &Det) -> Element {
        let mut l = self.element(Tag::Line);
        l.kind = Some(class);
        l.rect = d.rect;
        l.conf = Some(f3(d.conf as f64));
        l.chars = Some(f3(d.chars as f64));
        l
    }

    fn block(&mut self, kind: Class, d: &Det) -> Element {
        let mut b = self.element(Tag::Block);
        b.kind = Some(kind);
        b.rect = d.rect;
        b.conf = Some(f3(d.conf as f64));
        b
    }

    /// A table or advertisement with the lines assigned to it.
    fn block_of_lines(&mut self, kind: Class, d: &Det, lines: &[DetRef]) -> Element {
        let mut b = self.block(kind, d);
        for &r in lines {
            let l = self.res.get(r);
            if l.conf >= SCORE_THR {
                b.children.push(self.line(r.class, l));
            }
        }
        b
    }

    fn text_block(&mut self, j: usize, blocks: &[TextBlock], lines: &[DetRef]) -> Element {
        let mut t = self.element(Tag::TextBlock);
        // (the conf of the j-th text block detection, as the Python indexes it)
        t.conf = Some(f3(self.res.of(Class::TextBlock)[j].conf as f64));
        if lines.is_empty() {
            let rect = poly_box(&blocks[j].poly);
            if rect.w >= MIN_BBOX && rect.h >= MIN_BBOX {
                let mut l = self.element(Tag::Line);
                l.kind = Some(Class::LineMain);
                l.rect = rect;
                t.children.push(l);
            }
            return t;
        }
        for &r in lines {
            let d = self.res.get(r);
            if d.conf < SCORE_THR {
                continue;
            }
            if r.class == Class::TextBlock {
                let rect = poly_box(&blocks[r.index].poly);
                if rect.w >= MIN_BBOX && rect.h >= MIN_BBOX {
                    let mut l = self.line(Class::LineMain, d);
                    l.rect = rect;
                    t.children.push(l);
                }
            } else {
                t.children.push(self.line(r.class, d));
            }
        }
        t
    }
}

/// The page of `width` x `height` from the detections (`_run_ocr_on_image_array` up to the XML,
/// then `convert_to_xml_string3`).
pub fn page(width: usize, height: usize, dets: &[Detection]) -> Element {
    let res = Detections::new(dets);
    let mut a = assign_lines(&res);
    nest_text_blocks(&mut a.text_blocks);
    let mut page = Element::new(Tag::Page, 0);
    page.rect = Rect { x: 0, y: 0, w: width as i64, h: height as i64 };
    let mut b = Builder { next: 0, res: &res };
    for (d, lines) in res.of(Class::BlockTable).iter().zip(&a.tables) {
        page.children.push(b.block_of_lines(Class::BlockTable, d, lines));
    }
    for (d, lines) in res.of(Class::BlockAd).iter().zip(&a.ads) {
        page.children.push(b.block_of_lines(Class::BlockAd, d, lines));
    }
    for (j, block) in a.text_blocks.iter().enumerate() {
        if let Lines::Own(lines) = &block.lines {
            page.children.push(b.text_block(j, &a.text_blocks, lines));
        }
    }
    for &r in &a.independent {
        let d = res.get(r);
        if d.conf >= SCORE_THR {
            page.children.push(b.line(r.class, d));
        }
    }
    // (the other blocks hold no lines and change no order: left out)
    page
}

/// A page the layout gave no line, though the detector found something: every detection as a
/// line, as the Python falls back to. They come after the others, unordered.
pub fn add_fallback_lines(page: &mut Element, dets: &[Detection]) {
    if !page.lines().is_empty() {
        return;
    }
    let mut id = FALLBACK_ID_BASE;
    for d in dets {
        if d.bbox.w <= 0 || d.bbox.h <= 0 {
            continue;
        }
        id += 1;
        let mut l = Element::new(Tag::Line, id);
        l.kind = Some(Class::LineMain);
        l.rect = d.bbox;
        l.chars = Some(f3(d.chars as f64));
        page.children.push(l);
    }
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

    #[test]
    fn a_page_without_lines_takes_every_detection_as_one() {
        let det = |class, rect: Rect, chars| Detection { class, bbox: rect, score: 0.9, chars };
        let dets = [
            det(Class::BlockFig, Rect::from_xyxy(10, 10, 110, 60), 2.0004),
            // (an empty box is skipped, and takes no id)
            det(Class::BlockFig, Rect::from_xyxy(5, 5, 5, 40), 1.0),
            det(Class::BlockFolio, Rect::from_xyxy(0, 70, 30, 80), 3.0),
        ];
        let mut p = page(200, 100, &dets);
        assert!(p.lines().is_empty());
        add_fallback_lines(&mut p, &dets);
        let lines = p.lines();
        assert_eq!(lines.iter().map(|l| l.id).collect::<Vec<_>>(), [1_000_001, 1_000_002]);
        assert_eq!(lines[0].rect, Rect { x: 10, y: 10, w: 100, h: 50 });
        assert_eq!((lines[0].kind, lines[0].chars, lines[0].conf), (Some(Class::LineMain), Some(2.0), None));
        // a page that has lines is left as it is
        let with_line = [det(Class::LineMain, Rect::from_xyxy(0, 0, 100, 20), 2.0), dets[0].clone()];
        let mut p = page(200, 100, &with_line);
        add_fallback_lines(&mut p, &with_line);
        assert_eq!(p.lines().len(), 1);
    }
}
