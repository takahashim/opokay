//! `order/warichu_block.py`: 割注 lines that touch, grouped while the order is sorted.

use super::pysem::median;
use crate::layout::{Element, Tag};
use crate::model::Class;
use crate::rect::Rect;

fn find_parent(root: &Element, id: usize) -> Option<usize> {
    if root.children.iter().any(|c| c.id == id) {
        return Some(root.id);
    }
    root.children.iter().find_map(|c| find_parent(c, id))
}

fn find_mut(root: &mut Element, id: usize) -> Option<&mut Element> {
    if root.id == id {
        return Some(root);
    }
    root.children.iter_mut().find_map(|c| find_mut(c, id))
}

fn find(root: &Element, id: usize) -> Option<&Element> {
    if root.id == id {
        return Some(root);
    }
    root.children.iter().find_map(|c| find(c, id))
}

/// `group_warichu`: the 割注 lines that touch (dilated by 10% of their width) in a
/// WARICHUBLOCK, put where the first of them (in a text block if one is) was.
pub(super) fn group_warichu(page: &mut Element, next_id: &mut usize) {
    struct W {
        bbox: [f64; 4],
        orig: [i64; 4],
        id: usize,
        order: f64,
        parent: usize,
    }
    let mut list: Vec<W> = page
        .lines()
        .into_iter()
        .filter(|l| l.kind == Some(Class::LineNote))
        .map(|l| {
            let [x0, y0, x1, y1] = l.rect.xyxy();
            let (w, h) = ((x1 - x0) as f64, (y1 - y0) as f64);
            let bbox = if w < h {
                let s = w * 0.1;
                [x0 as f64 - s / 2.0, y0 as f64, x1 as f64 + s / 2.0, y1 as f64]
            } else {
                let s = h * 0.1;
                [x0 as f64, y0 as f64 - s / 2.0, x1 as f64, y1 as f64 + s / 2.0]
            };
            W { bbox, orig: [x0, y0, x1, y1], id: l.id, order: l.order.unwrap_or(f64::NAN), parent: 0 }
        })
        .collect();
    if list.is_empty() {
        return;
    }
    for w in list.iter_mut() {
        w.parent = find_parent(page, w.id).unwrap();
    }
    let i1d = |a: (f64, f64), b: (f64, f64)| -> f64 {
        let ((x0, x1), (y0, y1)) = (a, b);
        if y1 < x0 {
            0.0
        } else if y0 < x0 {
            y1 - x0
        } else if y1 < x1 {
            y1 - y0
        } else if y0 < x1 {
            x1 - y0
        } else {
            0.0
        }
    };
    let touch = |a: &[f64; 4], b: &[f64; 4]| i1d((a[0], a[2]), (b[0], b[2])) * i1d((a[1], a[3]), (b[1], b[3])) > 0.0;
    let mut grouped = vec![false; list.len()];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in 0..list.len() {
        if grouped[i] {
            continue;
        }
        groups.push(vec![i]);
        grouped[i] = true;
        for j in 0..list.len() {
            if !grouped[j] && touch(&list[i].bbox, &list[j].bbox) {
                groups.last_mut().unwrap().push(j);
                grouped[j] = true;
            }
        }
    }
    for g in groups {
        let x0 = g.iter().map(|&i| list[i].orig[0]).min().unwrap();
        let y0 = g.iter().map(|&i| list[i].orig[1]).min().unwrap();
        let x1 = g.iter().map(|&i| list[i].orig[2]).max().unwrap();
        let y1 = g.iter().map(|&i| list[i].orig[3]).max().unwrap();
        *next_id += 1;
        let mut block = Element::new(Tag::Warichu, *next_id);
        block.rect = Rect::from_xyxy(x0, y0, x1, y1);
        block.order = Some(median(&g.iter().map(|&i| list[i].order).collect::<Vec<_>>()));
        for &i in &g {
            block.children.push(find(page, list[i].id).unwrap().clone());
        }
        // (detect_parent: the first in a text block, else the first)
        let anchor = g
            .iter()
            .find(|&&i| find(page, list[i].parent).is_some_and(|p| p.tag == Tag::TextBlock))
            .copied()
            .unwrap_or(g[0]);
        let parent = find_mut(page, list[anchor].parent).unwrap();
        let at = parent.children.iter().position(|c| c.id == list[anchor].id).unwrap();
        parent.children.insert(at, block);
        for &i in &g {
            let p = find_mut(page, list[i].parent).unwrap();
            if let Some(k) = p.children.iter().position(|c| c.id == list[i].id && c.tag == Tag::Line) {
                p.children.remove(k);
            }
        }
    }
}

pub(super) fn ungroup_warichu(el: &mut Element) {
    let mut out = Vec::new();
    for mut c in std::mem::take(&mut el.children) {
        ungroup_warichu(&mut c);
        if c.tag == Tag::Warichu {
            out.extend(c.children);
        } else {
            out.push(c);
        }
    }
    el.children = out;
}
