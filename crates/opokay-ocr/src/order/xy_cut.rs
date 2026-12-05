//! `xy_cut/block_xy_cut.py`: each line's rank from a block XY-cut.

use super::pysem::floordiv;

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

#[cfg(test)]
mod tests {
    use super::*;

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
