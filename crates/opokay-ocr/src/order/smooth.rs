//! `order/smooth_order.py`: the order smoothed along the shortest path.

use crate::layout::{Element, Tag};

pub(super) fn smooth(children: &mut Vec<Element>, diam: f64) {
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
                let r = last.rect;
                let cx = r.x as f64 + r.w as f64 / 2.0;
                items.push((k, orders[orders.len() / 2], (cx, r.y as f64), (cx, r.y1() as f64)));
            }
            Tag::Line => {
                let r = e.rect;
                let cx = r.x as f64 + r.w as f64 / 2.0;
                items.push((k, e.order.unwrap_or(f64::NAN), (cx, r.y as f64), (cx, r.y1() as f64)));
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
