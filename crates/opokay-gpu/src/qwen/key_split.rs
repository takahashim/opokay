//! How the decode attentions split a row's keys over workgroups: the host's side (how many to
//! dispatch) and the kernels' (which keys each takes) by one rule, side by side since they have to
//! agree.

#[cfg(not(target_arch = "wasm32"))]
use crate::plan::TILE_MIN_ROWS;

#[cfg(not(target_arch = "wasm32"))]
/// The split of a pass's `keys` (its longest row's) for the split attention: `(splits, keys
/// per split)`. Passes of decode rows (up to `TILE_MIN_ROWS`) give 0 keys per split: each row
/// takes its own span in the kernel (`row_span`), the one it has alone, so that its splits and
/// its rounding do not depend on the other rows (HISTORY 8.54); `splits` is then the longest
/// row's. Longer passes take fewer splits as they have more rows.
pub(super) fn split_keys(keys: usize, nkv: usize, t: usize, target_wgs: usize, min_span: usize) -> (usize, usize) {
    let nsplit = target_wgs.div_ceil(nkv * if t <= TILE_MIN_ROWS { 1 } else { t }).min(keys.div_ceil(min_span)).max(1);
    let span = keys.div_ceil(nsplit).next_multiple_of(32);
    let nsplit = keys.div_ceil(span);
    if t <= TILE_MIN_ROWS { (nsplit, 0) } else { (nsplit, span) }
}

/// The workgroups a decode row's keys are split over (about), on the kernels with subgroups or
/// the ones without.
pub(super) fn target_wgs(sg: bool) -> usize {
    if sg { super::shaders::SG_WGS } else { 256 }
}

/// The WGSL function `row_span(span, keys, nkv)`, the keys per split of a row: `span`, or with 0 its
/// own, as [`split_keys`] splits a pass of that row alone. Its splits are then those it has
/// alone, whatever the other rows of the pass (the extra splits are empty, weighted 0).
pub(super) fn row_span(target_wgs: usize, min_span: usize) -> String {
    assert!(min_span.is_multiple_of(32), "a span of whole blocks, not {min_span} keys");
    format!(
        "fn row_span(span: u32, keys: u32, nkv: u32) -> u32 {{
    if (span > 0u) {{ return span; }}
    let ns = max(1u, min(({target_wgs}u + nkv - 1u) / nkv, (keys + {}u) / {min_span}u));
    return (((keys + ns - 1u) / ns + 31u) / 32u) * 32u;
}}",
        min_span - 1
    )
}
