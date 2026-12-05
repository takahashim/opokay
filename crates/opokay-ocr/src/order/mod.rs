//! The reading order of a page's lines, ported from NDL OCR-Lite's `reading_order`: each line's
//! rank from a block XY-cut (`xy_cut`), then the lines sorted in their blocks and the blocks by
//! their median rank (`reorder`, with 割注 grouped, `warichu`), then smoothed along the shortest
//! path (`smooth`). `pysem` holds the Python and numpy behaviours the port depends on.

mod pysem;
mod reorder;
mod smooth;
mod warichu;
mod xy_cut;

pub use xy_cut::solve;

use crate::layout::Element;
use reorder::traverse_sort;
use smooth::smooth;
use warichu::{group_warichu, ungroup_warichu};

/// `eval_xml` of one page: the ranks set on the lines, then sorted and smoothed.
pub fn reading_order(page: &mut Element) {
    let boxes: Vec<[i64; 4]> = page.lines().iter().map(|l| l.rect.xyxy()).collect();
    let ranks = solve(&boxes);
    for (l, r) in page.lines_mut().into_iter().zip(ranks) {
        l.order = Some(r as f64);
    }
    let mut next_id = max_id(page);
    group_warichu(page, &mut next_id);
    traverse_sort(&mut page.children);
    ungroup_warichu(page);
    let diam = ((page.rect.w * page.rect.w + page.rect.h * page.rect.h) as f64).sqrt();
    smooth(&mut page.children, diam);
}

fn max_id(e: &Element) -> usize {
    e.children.iter().map(max_id).max().unwrap_or(0).max(e.id)
}
