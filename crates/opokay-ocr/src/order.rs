//! The reading order of a page's lines, ported from NDL OCR-Lite's `reading_order`: each line's
//! rank from a block XY-cut (`xy_cut/block_xy_cut.py`), then the lines sorted in their blocks
//! and the blocks by their median rank (`order/reorder.py`, with 割注 grouped,
//! `order/warichu_block.py`), then smoothed along the shortest path (`order/smooth_order.py`).

use crate::layout::{Element, Tag};

// ---- Python's semantics where the port depends on them ----

/// Python's `a // b` of floats (as numpy's `floor_divide`).
fn floordiv(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        return a / b;
    }
    let m = a % b;
    let mut div = (a - m) / b;
    if m != 0.0 && (b < 0.0) != (m < 0.0) {
        div -= 1.0;
    }
    if div != 0.0 {
        let mut f = div.floor();
        if div - f > 0.5 {
            f += 1.0;
        }
        f
    } else {
        (0.0f64).copysign(a / b)
    }
}

/// numpy's median.
fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 }
}

/// `list.sort` of CPython 3.12 with `lt` as `<`: below 64 items its first run and a binary
/// insertion sort, which an inconsistent order (the sorts with a margin here) depends on; at 64
/// and more a stable merge sort, the same for a consistent order.
pub fn py_sort<T>(v: &mut Vec<T>, lt: impl Fn(&T, &T) -> bool) {
    let n = v.len();
    if n < 2 {
        return;
    }
    if n >= 64 {
        v.sort_by(|a, b| {
            if lt(a, b) {
                std::cmp::Ordering::Less
            } else if lt(b, a) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
        return;
    }
    // (count_run)
    let mut run = 2;
    if lt(&v[1], &v[0]) {
        while run < n && lt(&v[run], &v[run - 1]) {
            run += 1;
        }
        v[..run].reverse();
    } else {
        while run < n && !lt(&v[run], &v[run - 1]) {
            run += 1;
        }
    }
    // (binarysort)
    for start in run..n {
        let (mut l, mut r) = (0, start);
        loop {
            let p = l + ((r - l) >> 1);
            if lt(&v[start], &v[p]) {
                r = p;
            } else {
                l = p + 1;
            }
            if l >= r {
                break;
            }
        }
        let x = v.remove(start);
        v.insert(l, x);
    }
}

// ---- block_xy_cut.py ----

struct Node {
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
    children: Vec<Node>,
    lines: Vec<usize>,
    num_lines: usize,
    num_vertical: usize,
}

impl Node {
    fn new(x0: i64, y0: i64, x1: i64, y1: i64) -> Node {
        Node { x0, y0, x1, y1, children: Vec::new(), lines: Vec::new(), num_lines: 0, num_vertical: 0 }
    }
    fn is_vertical(&self) -> bool {
        self.num_lines < self.num_vertical * 2
    }
    fn is_x_split(&self) -> bool {
        self.children.iter().all(|c| (c.y0, c.y1) == (self.y0, self.y1))
    }
}

struct Table {
    w: usize,
    cells: Vec<i32>,
}

/// (start, end, value) of the longest run of the histogram's minimum (`calc_min_span`).
fn min_span(hist: &[i64]) -> (i64, i64, f64) {
    if hist.len() == 1 {
        // (the histogram itself, compared as its one value)
        return (0, 1, hist[0] as f64);
    }
    let min = *hist.iter().min().unwrap();
    let max = *hist.iter().max().unwrap();
    let (mut best, mut best_len) = ((0, 0), -1i64);
    let mut i = 0;
    while i < hist.len() {
        if hist[i] == min {
            let s = i;
            while i < hist.len() && hist[i] == min {
                i += 1;
            }
            if (i - s) as i64 > best_len {
                best_len = (i - s) as i64;
                best = (s as i64, i as i64);
            }
        } else {
            i += 1;
        }
    }
    (best.0, best.1, if 0.0 < max as f64 { -(min as f64) / max as f64 } else { 0.0 })
}

fn xy_cut(t: &Table, node: &mut Node) {
    let (x0, y0, x1, y1) = (node.x0, node.y0, node.x1, node.y1);
    let mut xh = vec![0i64; (x1 - x0) as usize];
    let mut yh = vec![0i64; (y1 - y0) as usize];
    for y in y0..y1 {
        for x in x0..x1 {
            let v = t.cells[y as usize * t.w + x as usize] as i64;
            xh[(x - x0) as usize] += v;
            yh[(y - y0) as usize] += v;
        }
    }
    let (xb, xe, xv) = min_span(&xh);
    let (yb, ye, yv) = min_span(&yh);
    let (xb, xe, yb, ye) = (xb + x0, xe + x0, yb + y0, ye + y0);
    if (x0, x1, y0, y1) == (xb, xe, yb, ye) {
        return;
    }
    let split_x = if yv < xv {
        true
    } else if xv < yv {
        false
    } else {
        (xe - xb) >= (ye - yb)
    };
    let parts: [(i64, i64, i64, i64); 3] = if split_x {
        [(x0, y0, xb, y1), (xb, y0, xe, y1), (xe, y0, x1, y1)]
    } else {
        [(x0, y0, x1, yb), (x0, yb, x1, ye), (x0, ye, x1, y1)]
    };
    for (a, b, c, d) in parts {
        if !(a < c && b < d) || (a, b, c, d) == (x0, y0, x1, y1) {
            continue;
        }
        let mut child = Node::new(a, b, c, d);
        xy_cut(t, &mut child);
        node.children.push(child);
    }
}

fn leaves<'a>(node: &'a Node, route: &mut Vec<usize>, out: &mut Vec<(Vec<usize>, &'a Node)>) {
    if node.children.is_empty() {
        out.push((route.clone(), node));
    }
    for (i, c) in node.children.iter().enumerate() {
        route.push(i);
        leaves(c, route, out);
        route.pop();
    }
}

fn sort_nodes(node: &mut Node, b: &[[i64; 4]]) -> (usize, usize) {
    if !node.lines.is_empty() {
        node.num_lines = node.lines.len();
        node.num_vertical = node.lines.iter().filter(|&&i| b[i][2] - b[i][0] < b[i][3] - b[i][1]).count();
        if node.num_lines > 1 {
            let v = node.is_vertical();
            // (np.lexsort, stable: right to left then down when vertical, else down then right)
            node.lines.sort_by_key(|&i| if v { (-b[i][0], b[i][1]) } else { (b[i][1], b[i][0]) });
        }
    } else {
        for i in 0..node.children.len() {
            let (n, v) = sort_nodes(&mut node.children[i], b);
            node.num_lines += n;
            node.num_vertical += v;
        }
        if node.is_x_split() && node.is_vertical() {
            node.children.reverse();
        }
    }
    (node.num_lines, node.num_vertical)
}

fn ranking(node: &Node, ranks: &mut [i64], mut rank: i64) -> i64 {
    for &i in &node.lines {
        ranks[i] = rank;
        rank += 1;
    }
    for c in &node.children {
        rank = ranking(c, ranks, rank);
    }
    rank
}

/// Each box's rank in the reading order (`block_xy_cut.solve`, scale 1).
pub fn solve(boxes: &[[i64; 4]]) -> Vec<i64> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let grid = 100.0 * (boxes.len() as f64).sqrt();
    // (normalize_bboxes)
    let mut b: Vec<[i64; 4]> = boxes
        .iter()
        .map(|&[x0, y0, x1, y1]| [x0, y0, if x0 < x1 { x1 } else { x0 }, if y0 < y1 { y1 } else { y0 }])
        .collect();
    let x_min = b.iter().map(|v| v[0]).min().unwrap();
    let y_min = b.iter().map(|v| v[1]).min().unwrap();
    let w_page = b.iter().map(|v| v[2]).max().unwrap() - x_min;
    let h_page = b.iter().map(|v| v[3]).max().unwrap() - y_min;
    let x_grid = if w_page < h_page { grid } else { grid * (w_page as f64 / h_page as f64) };
    let y_grid = if h_page < w_page { grid } else { grid * (h_page as f64 / w_page as f64) };
    for v in b.iter_mut() {
        let nx = |a: i64| floordiv((a - x_min) as f64 * x_grid, w_page as f64) as i64;
        let ny = |a: i64| floordiv((a - y_min) as f64 * y_grid, h_page as f64) as i64;
        *v = [nx(v[0]), ny(v[1]), nx(v[2]), ny(v[3])].map(|a| a.max(0));
    }
    // (make_mesh_table)
    let w = (b.iter().map(|v| v[2]).max().unwrap() + 1) as usize;
    let h = (b.iter().map(|v| v[3]).max().unwrap() + 1) as usize;
    let mut t = Table { w, cells: vec![0; w * h] };
    for v in &b {
        for y in v[1]..v[3] {
            for x in v[0]..v[2] {
                t.cells[y as usize * w + x as usize] = 1;
            }
        }
    }
    let mut root = Node::new(0, 0, w as i64, h as i64);
    xy_cut(&t, &mut root);
    // (assign_bbox_to_node: each box to the leaf of the largest "IoU" as the Python computes it)
    let mut assigned: Vec<(Vec<usize>, usize)> = Vec::new();
    {
        let mut ls = Vec::new();
        leaves(&root, &mut Vec::new(), &mut ls);
        for (i, bb) in b.iter().enumerate() {
            let mut best: Option<(usize, f64)> = None;
            for (j, (_, n)) in ls.iter().enumerate() {
                let ix0 = bb[0].max(n.x0);
                let iy0 = bb[1].max(n.y0);
                let ix1 = bb[2].min(n.x1);
                let iy1 = bb[3].min(n.y1);
                let inter = (ix1 - ix0 + 1).max(0) * (iy1 - iy0 + 1).max(0);
                let box_area = (bb[2] - n.x0 + 1) * (bb[3] - n.y0 + 1);
                let boxes_area = (n.x1 - bb[0] + 1) * (n.y1 - bb[1] + 1);
                let iou = inter as f64 / (box_area + boxes_area - inter) as f64;
                // (np.nanargmax: the first of the largest, NaN left out)
                if !iou.is_nan() && best.is_none_or(|(_, v)| iou > v) {
                    best = Some((j, iou));
                }
            }
            assigned.push((ls[best.map_or(0, |(j, _)| j)].0.clone(), i));
        }
    }
    for (route, i) in assigned {
        let mut n = &mut root;
        for k in route {
            n = &mut n.children[k];
        }
        n.lines.push(i);
    }
    sort_nodes(&mut root, &b);
    let mut ranks = vec![-1; boxes.len()];
    ranking(&root, &mut ranks, 0);
    ranks
}

// ---- reorder.py ----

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
    let (x, y, w, h) = (e.x as f64, e.y as f64, e.w as f64, e.h as f64);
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
            let (w, h) = (e.w as f64, e.h as f64);
            vertical += usize::from(w < h);
            widths.push(w);
            heights.push(h);
            let (cx, cy) = (e.x as f64 + w / 2.0, e.y as f64 + h / 2.0);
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

fn traverse_sort(children: &mut Vec<Element>) {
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

// ---- warichu_block.py ----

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
fn group_warichu(page: &mut Element, next_id: &mut usize) {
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
        .filter(|l| l.kind == "割注")
        .map(|l| {
            let (x0, y0, x1, y1) = (l.x, l.y, l.x + l.w, l.y + l.h);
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
        (block.x, block.y, block.w, block.h) = (x0, y0, x1 - x0, y1 - y0);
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

fn ungroup_warichu(el: &mut Element) {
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

// ---- smooth_order.py ----

fn smooth(children: &mut Vec<Element>, diam: f64) {
    // (per child taking part: its index, order, where it begins and ends)
    type Point = (f64, f64);
    let mut items: Vec<(usize, f64, Point, Point)> = Vec::new();
    let mut unsorted = Vec::new();
    for (k, e) in children.iter_mut().enumerate() {
        match e.tag {
            Tag::TextBlock => {
                let lines: Vec<&Element> = e.children.iter().filter(|c| c.tag == Tag::Line).collect();
                // (a text block without lines takes no part, and is left out if the rest is reordered)
                let Some(last) = lines.last() else { continue };
                let orders: Vec<f64> = lines.iter().map(|l| l.order.unwrap_or(f64::NAN)).collect();
                // (the Python's beg_pos keeps being set: the last line's, as end_pos)
                let cx = last.x as f64 + last.w as f64 / 2.0;
                items.push((k, orders[orders.len() / 2], (cx, last.y as f64), (cx, (last.y + last.h) as f64)));
            }
            Tag::Line => {
                let cx = e.x as f64 + e.w as f64 / 2.0;
                items.push((k, e.order.unwrap_or(f64::NAN), (cx, e.y as f64), (cx, (e.y + e.h) as f64)));
            }
            Tag::Block => {
                smooth(&mut e.children, diam);
                unsorted.push(k);
            }
            _ => unsorted.push(k),
        }
    }
    let n = items.len();
    if n == 0 {
        return;
    }
    let max = items.iter().map(|i| i.1).fold(f64::NEG_INFINITY, f64::max);
    let min = items.iter().map(|i| i.1).fold(f64::INFINITY, f64::min);
    let range = max - min;
    if n > 1 && range == 0.0 {
        // (the Python divides by zero here)
        return;
    }
    let weight = |i: usize, j: usize| {
        let od = (items[i].1 - items[j].1).abs() / range;
        let (x0, y0) = items[i].3;
        let (x1, y1) = items[j].2;
        ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt() / diam + od
    };
    // (the edges of the networkx DiGraph, in the order they are added)
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let max_step = if n < 20 { 3 } else { 2 };
    for step in 1..max_step {
        for i in 0..n.saturating_sub(step) {
            adj[i].push((i + step, weight(i, i + step)));
            adj[i + step].push((i, weight(i + step, i)));
        }
    }
    // (find_minimum_hamiltonian_path over nx.all_simple_paths from 0 to n - 1, depth first)
    let mut best: (f64, Option<Vec<usize>>) = (99999.0, None);
    if n == 1 {
        best = (0.0, Some(vec![0]));
    } else {
        fn dfs(
            adj: &[Vec<(usize, f64)>],
            cur: &mut Vec<usize>,
            seen: &mut [bool],
            best: &mut (f64, Option<Vec<usize>>),
        ) {
            let n = adj.len();
            let u = *cur.last().unwrap();
            for &(v, _) in &adj[u] {
                if seen[v] {
                    continue;
                }
                if v == n - 1 {
                    if cur.len() + 1 == n {
                        let mut p = cur.clone();
                        p.push(v);
                        let mut wsum = 0.0;
                        for k in 0..p.len() - 1 {
                            wsum += adj[p[k]].iter().find(|e| e.0 == p[k + 1]).unwrap().1;
                        }
                        if wsum < best.0 {
                            *best = (wsum, Some(p));
                        }
                    }
                    continue;
                }
                seen[v] = true;
                cur.push(v);
                dfs(adj, cur, seen, best);
                cur.pop();
                seen[v] = false;
            }
        }
        let mut seen = vec![false; n];
        seen[0] = true;
        dfs(&adj, &mut vec![0], &mut seen, &mut best);
    }
    let Some(path) = best.1 else { return };
    let mut old: Vec<Option<Element>> = std::mem::take(children).into_iter().map(Some).collect();
    for i in path {
        children.push(old[items[i].0].take().unwrap());
    }
    for k in unsorted {
        children.push(old[k].take().unwrap());
    }
}

/// `eval_xml` of one page: the ranks set on the lines, then sorted and smoothed.
pub fn reading_order(page: &mut Element) {
    let boxes: Vec<[i64; 4]> = page.lines().iter().map(|l| [l.x, l.y, l.x + l.w, l.y + l.h]).collect();
    let ranks = solve(&boxes);
    for (l, r) in page.lines_mut().into_iter().zip(ranks) {
        l.order = Some(r as f64);
    }
    let mut next_id = max_id(page);
    group_warichu(page, &mut next_id);
    traverse_sort(&mut page.children);
    ungroup_warichu(page);
    let diam = ((page.w * page.w + page.h * page.h) as f64).sqrt();
    smooth(&mut page.children, diam);
}

fn max_id(e: &Element) -> usize {
    e.children.iter().map(max_id).max().unwrap_or(0).max(e.id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_floor_division_and_sort() {
        assert_eq!(floordiv(7.0, 2.0), 3.0);
        assert_eq!(floordiv(-7.0, 2.0), -4.0);
        assert_eq!(floordiv(0.3, 0.1), 2.0);
        let mut v = vec![3, 1, 2, 5, 4];
        py_sort(&mut v, |a, b| a < b);
        assert_eq!(v, [1, 2, 3, 4, 5]);
    }

    #[test]
    fn two_columns_read_right_to_left_when_vertical() {
        // (two tall lines: the right one first)
        let r = solve(&[[0, 0, 10, 100], [50, 0, 60, 100]]);
        assert_eq!(r, [1, 0]);
        // (two wide lines: the top one first)
        let r = solve(&[[0, 50, 100, 60], [0, 0, 100, 10]]);
        assert_eq!(r, [1, 0]);
    }
}
