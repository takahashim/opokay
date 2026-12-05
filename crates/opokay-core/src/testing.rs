//! Helpers for the tests and examples of this crate and of the backends.

/// Whether tests that need models in the cache must fail instead of skipping without
/// them: `OPOKAY_REQUIRE_GOLDEN` set to anything but empty or `0` (as in CI).
pub fn models_required() -> bool {
    std::env::var_os("OPOKAY_REQUIRE_GOLDEN").is_some_and(|v| !v.is_empty() && v != "0")
}

/// The largest `|a - b|` over two equal-length slices, NaN if any difference is NaN.
/// (`fold(0.0, f32::max)` drops a NaN: a kernel that gave NaN would pass a tolerance check.)
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slices of different lengths");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, |m, d| if m.is_nan() || d.is_nan() { f32::NAN } else { m.max(d) })
}

#[cfg(test)]
mod tests {
    use super::max_abs_diff;

    #[test]
    fn a_nan_is_not_dropped() {
        assert_eq!(max_abs_diff(&[1.0, 2.0, 5.0], &[1.5, 2.0, 3.0]), 2.0);
        assert!(max_abs_diff(&[1.0, f32::NAN, 5.0], &[1.0, 2.0, 5.0]).is_nan());
        assert!(max_abs_diff(&[f32::NAN, 1.0], &[0.0, 0.0]).is_nan());
        assert!(max_abs_diff(&[f32::INFINITY, 1.0], &[f32::INFINITY, 0.0]).is_nan());
        assert!(max_abs_diff(&[], &[]) == 0.0);
    }
}
