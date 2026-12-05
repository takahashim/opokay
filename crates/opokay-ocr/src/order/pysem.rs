//! Python's and numpy's semantics where the port depends on them.

/// Python's `a // b` of floats (as numpy's `floor_divide`).
pub(super) fn floordiv(a: f64, b: f64) -> f64 {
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
pub(super) fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 }
}

/// `list.sort` of CPython 3.12 with `lt` as `<`: below 64 items its first run and a binary
/// insertion sort, which an inconsistent order (the sorts with a margin here) depends on; at 64
/// and more a stable merge sort, the same for a consistent order.
pub(super) fn py_sort<T>(v: &mut Vec<T>, lt: impl Fn(&T, &T) -> bool) {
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
}
