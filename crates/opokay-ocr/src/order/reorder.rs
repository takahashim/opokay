//! `order/reorder.py`: the lines sorted in their blocks and the blocks by their median rank.

use super::pysem::{median, py_sort};
use crate::layout::{Element, Tag};

fn is_line(e: &Element) -> bool {
    matches!(e.tag, Tag::Line | Tag::Warichu)
}

/// `check_iou`: whether the smaller box is more than 80% inside the other.
fn overlaps(a: [f64; 4], b: [f64; 4]) -> bool {
    let aa = (a[2] - a[0]) * (a[3] - a[1]);
    let ba = (b[2] - b[0]) * (b[3] - b[1]);
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let min = aa.min(ba);
    min > 0.0 && inter / min > 0.8
}

fn fbox(e: &Element) -> ([f64; 4], f64) {
    let r = e.rect;
    let (x, y, w, h) = (r.x as f64, r.y as f64, r.w as f64, r.h as f64);
    ([x, y, x + w, y + h], e.conf.unwrap_or(-1.0))
}

/// `remove_dup`: of two lines in a row that overlap, the one of the lower conf goes.
fn remove_dup(list: Vec<Element>) -> Vec<Element> {
    let mut out: Vec<Element> = Vec::new();
    let mut comp: Vec<([f64; 4], f64)> = Vec::new();
    for e in list {
        if !is_line(&e) {
            out.push(e);
            continue;
        }
        let cur = fbox(&e);
        let dup = match (out.last(), comp.last()) {
            (Some(last), Some(prev)) if is_line(last) && overlaps(prev.0, cur.0) => {
                if prev.1 >= cur.1 {
                    1
                } else {
                    2
                }
            }
            _ => 0,
        };
        match dup {
            1 => continue,
            2 => {
                out.pop();
                comp.pop();
            }
            _ => {}
        }
        out.push(e);
        comp.push(cur);
    }
    out
}

/// `sort_lines_local`: the lines right under `el` sorted by where they are (in columns from the
/// right when vertical, else in rows from the top, with a margin of 30% of the median span);
/// the median of their ranks, -1 without lines.
fn sort_local(el: &mut Element) -> f64 {
    let (mut lines, mut others) = (Vec::new(), Vec::new());
    let (mut widths, mut heights) = (Vec::new(), Vec::new());
    let mut vertical = 0;
    for e in std::mem::take(&mut el.children) {
        if is_line(&e) {
            let (w, h) = (e.rect.w as f64, e.rect.h as f64);
            vertical += usize::from(w < h);
            widths.push(w);
            heights.push(h);
            let (cx, cy) = (e.rect.x as f64 + w / 2.0, e.rect.y as f64 + h / 2.0);
            lines.push((cx, cy, e.order.unwrap_or(f64::NAN), e));
        } else {
            others.push(e);
        }
    }
    if widths.is_empty() {
        el.children = others;
        return -1.0;
    }
    let is_vertical = lines.len() < vertical * 2;
    let margin = median(if is_vertical { &widths } else { &heights }) * 0.3;
    let cmp = |a: &(f64, f64, f64, Element), b: &(f64, f64, f64, Element)| -> f64 {
        let (x0, y0, x1, y1) = (a.0, a.1, b.0, b.1);
        if is_vertical {
            if margin < x1 - x0 {
                1.0
            } else if margin < x0 - x1 {
                -1.0
            } else {
                y0 - y1
            }
        } else if margin < y0 - y1 {
            1.0
        } else if margin < y1 - y0 {
            -1.0
        } else {
            x0 - x1
        }
    };
    py_sort(&mut lines, |a, b| cmp(a, b) < 0.0);
    let mut valid: Vec<f64> = lines.iter().map(|l| l.2).filter(|o| !o.is_nan()).collect();
    valid.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = if valid.is_empty() { f64::NAN } else { valid[valid.len() / 2] };
    let sorted = remove_dup(lines.into_iter().map(|l| l.3).collect());
    el.children = sorted;
    el.children.extend(others);
    med
}

pub(super) fn traverse_sort(children: &mut Vec<Element>) {
    let mut keyed = Vec::new();
    let mut unsorted = Vec::new();
    for mut e in std::mem::take(children) {
        match e.tag {
            Tag::TextBlock => {
                for w in e.children.iter_mut().filter(|c| c.tag == Tag::Warichu) {
                    sort_local(w);
                }
                let m = sort_local(&mut e);
                keyed.push((m, e));
            }
            Tag::Line => keyed.push((e.order.unwrap_or(f64::NAN), e)),
            Tag::Warichu => {
                let m = sort_local(&mut e);
                keyed.push((m, e));
            }
            Tag::Block | Tag::Page => {
                traverse_sort(&mut e.children);
                unsorted.push(e);
            }
        }
    }
    py_sort(&mut keyed, |a, b| a.0 < b.0);
    *children = remove_dup(keyed.into_iter().map(|(_, e)| e).collect());
    children.extend(unsorted);
}
