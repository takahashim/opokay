//! RGB images and the resizes NDL OCR-Lite's Python does them with, integer for integer: Pillow's
//! bicubic (the layout detector's input) and OpenCV's bilinear (each line's).

use anyhow::{Context, Result, bail, ensure};

/// 8-bit RGB, row by row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Rgb {
    pub fn new(width: usize, height: usize) -> Rgb {
        Rgb { width, height, data: vec![0; width * height * 3] }
    }

    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// A binary PPM (P6, maxval 255), as `pdftoppm` writes.
    pub fn from_ppm(bytes: &[u8]) -> Result<Rgb> {
        let mut pos = 0;
        let mut field = || -> Result<&[u8]> {
            loop {
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if pos < bytes.len() && bytes[pos] == b'#' {
                    while pos < bytes.len() && bytes[pos] != b'\n' {
                        pos += 1;
                    }
                    continue;
                }
                break;
            }
            let start = pos;
            while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            ensure!(start < pos, "a short PPM header");
            Ok(&bytes[start..pos])
        };
        ensure!(field()? == b"P6", "not a binary PPM (P6)");
        let num = |f: &[u8]| -> Result<usize> { Ok(std::str::from_utf8(f)?.parse()?) };
        let width = num(field()?)?;
        let height = num(field()?)?;
        let max = num(field()?)?;
        if max != 255 {
            bail!("a PPM of maxval {max} (only 255)");
        }
        let data = bytes.get(pos + 1..pos + 1 + width * height * 3).context("a truncated PPM")?.to_vec();
        Ok(Rgb { width, height, data })
    }

    pub fn to_ppm(&self) -> Vec<u8> {
        let mut out = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
        out.extend_from_slice(&self.data);
        out
    }

    /// The part from (x0, y0), w x h, clipped to the image (as numpy's slicing).
    pub fn crop(&self, x0: i64, y0: i64, w: i64, h: i64) -> Rgb {
        let clip = |v: i64, max: usize| v.clamp(0, max as i64) as usize;
        let (xa, xb) = (clip(x0, self.width), clip(x0 + w, self.width));
        let (ya, yb) = (clip(y0, self.height), clip(y0 + h, self.height));
        let (w, h) = (xb.saturating_sub(xa), yb.saturating_sub(ya));
        let mut out = Rgb::new(w, h);
        for y in 0..h {
            let src = ((ya + y) * self.width + xa) * 3;
            out.data[y * w * 3..(y + 1) * w * 3].copy_from_slice(&self.data[src..src + w * 3]);
        }
        out
    }

    /// Turned 90 degrees counterclockwise (`cv2.ROTATE_90_COUNTERCLOCKWISE`).
    pub fn rotate_ccw(&self) -> Rgb {
        let (w, h) = (self.width, self.height);
        let mut out = Rgb::new(h, w);
        for y in 0..h {
            for x in 0..w {
                // (source (x, y) goes to (y, w - 1 - x))
                let (dx, dy) = (y, w - 1 - x);
                let s = (y * w + x) * 3;
                let d = (dy * h + dx) * 3;
                out.data[d..d + 3].copy_from_slice(&self.data[s..s + 3]);
            }
        }
        out
    }

    /// Padded with black on the right and bottom to a square of the longer side.
    pub fn pad_square(&self) -> Rgb {
        let n = self.width.max(self.height);
        let mut out = Rgb::new(n, n);
        for y in 0..self.height {
            let s = y * self.width * 3;
            out.data[y * n * 3..y * n * 3 + self.width * 3].copy_from_slice(&self.data[s..s + self.width * 3]);
        }
        out
    }
}

// ---- Pillow's resample (libImaging/Resample.c), bicubic, 8 bits per channel ----

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bicubic(x: f64) -> f64 {
    let a = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// Per output pixel: the first input pixel, how many, and their fixed-point weights.
fn pil_coeffs(in_size: usize, out_size: usize) -> (Vec<(usize, usize)>, Vec<i32>, usize) {
    let scale = in_size as f32 as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    let mut k = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let mut ww = 0.0;
        for (x, kx) in k.iter_mut().enumerate().take(xmax) {
            let w = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            *kx = w;
            ww += w;
        }
        for x in 0..ksize {
            let v = if x < xmax && ww != 0.0 {
                k[x] / ww
            } else if x < xmax {
                k[x]
            } else {
                0.0
            };
            kk[xx * ksize + x] = if v < 0.0 {
                (-0.5 + v * (1u32 << PRECISION_BITS) as f64) as i32
            } else {
                (0.5 + v * (1u32 << PRECISION_BITS) as f64) as i32
            };
        }
        bounds.push((xmin, xmax));
    }
    (bounds, kk, ksize)
}

fn clip8(v: i32) -> u8 {
    if v >= (1 << PRECISION_BITS << 8) {
        255
    } else if v <= 0 {
        0
    } else {
        (v >> PRECISION_BITS) as u8
    }
}

/// `Image.resize((w, h))` of Pillow (bicubic, its default): the horizontal pass, then the vertical.
pub fn resize_pil_bicubic(img: &Rgb, w: usize, h: usize) -> Rgb {
    if (img.width, img.height) == (w, h) {
        return img.clone();
    }
    let mut cur = img.clone();
    if w != img.width {
        let (bounds, kk, ksize) = pil_coeffs(img.width, w);
        let mut out = Rgb::new(w, cur.height);
        for y in 0..cur.height {
            let row = &cur.data[y * cur.width * 3..(y + 1) * cur.width * 3];
            for (xx, &(xmin, xmax)) in bounds.iter().enumerate() {
                let k = &kk[xx * ksize..];
                for c in 0..3 {
                    let mut ss = 1i32 << (PRECISION_BITS - 1);
                    for x in 0..xmax {
                        ss = ss.wrapping_add(row[(x + xmin) * 3 + c] as i32 * k[x]);
                    }
                    out.data[(y * w + xx) * 3 + c] = clip8(ss);
                }
            }
        }
        cur = out;
    }
    if h != img.height {
        let (bounds, kk, ksize) = pil_coeffs(img.height, h);
        let mut out = Rgb::new(cur.width, h);
        for (yy, &(ymin, ymax)) in bounds.iter().enumerate() {
            let k = &kk[yy * ksize..];
            for x in 0..cur.width {
                for c in 0..3 {
                    let mut ss = 1i32 << (PRECISION_BITS - 1);
                    for (y, &ky) in k.iter().enumerate().take(ymax) {
                        ss = ss.wrapping_add(cur.data[((y + ymin) * cur.width + x) * 3 + c] as i32 * ky);
                    }
                    out.data[(yy * cur.width + x) * 3 + c] = clip8(ss);
                }
            }
        }
        cur = out;
    }
    cur
}

// ---- OpenCV's resize, INTER_LINEAR, 8 bits (imgproc/src/resize.cpp) ----

const COEF_BITS: i32 = 11;
const COEF_SCALE: i32 = 1 << COEF_BITS;

/// Per output position: the first source index and the two fixed-point weights. Across, a
/// position past an edge takes the edge pixel whole; down, only the rows are clamped (as OpenCV).
fn cv_linear_taps(src: usize, dst: usize, across: bool) -> Vec<(i64, i32, i32)> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let mut s = f.floor() as i64;
            let mut f = f - s as f32;
            if across && s < 0 {
                f = 0.0;
                s = 0;
            }
            if across && s >= src as i64 - 1 {
                f = 0.0;
                s = src as i64 - 1;
            }
            let a1 = (f * COEF_SCALE as f32).round_ties_even() as i32;
            let a0 = ((1.0 - f) * COEF_SCALE as f32).round_ties_even() as i32;
            (s, a0, a1)
        })
        .collect()
}

/// `cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)` on 8-bit RGB: the horizontal pass in
/// integers, the vertical as OpenCV's SIMD rows do it (`VResizeLinearVec_32s8u`); an exact halving
/// of both sides goes to INTER_AREA as OpenCV sends it.
pub fn resize_cv_linear(img: &Rgb, w: usize, h: usize) -> Rgb {
    if (img.width, img.height) == (w, h) {
        return img.clone();
    }
    if img.width == 2 * w && img.height == 2 * h {
        let mut out = Rgb::new(w, h);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let p = |yy: usize, xx: usize| img.data[(yy * img.width + xx) * 3 + c] as u32;
                    let s = p(2 * y, 2 * x) + p(2 * y, 2 * x + 1) + p(2 * y + 1, 2 * x) + p(2 * y + 1, 2 * x + 1);
                    out.data[(y * w + x) * 3 + c] = ((s + 2) >> 2) as u8;
                }
            }
        }
        return out;
    }
    let xt = cv_linear_taps(img.width, w, true);
    let yt = cv_linear_taps(img.height, h, false);
    let last = img.width - 1;
    // (a source row resized across, in units of COEF_SCALE)
    let hrow = |y: usize| -> Vec<i32> {
        let row = &img.data[y * img.width * 3..(y + 1) * img.width * 3];
        let mut out = vec![0i32; w * 3];
        for (d, &(s, a0, a1)) in xt.iter().enumerate() {
            let s = s as usize;
            let s1 = (s + 1).min(last);
            for c in 0..3 {
                out[d * 3 + c] = row[s * 3 + c] as i32 * a0 + row[s1 * 3 + c] as i32 * a1;
            }
        }
        out
    };
    let mut out = Rgb::new(w, h);
    let row = |y: i64| y.clamp(0, img.height as i64 - 1) as usize;
    for (d, &(s, b0, b1)) in yt.iter().enumerate() {
        let r0 = hrow(row(s));
        let r1 = hrow(row(s + 1));
        for x in 0..w * 3 {
            let t0 = ((r0[x] >> 4) * b0) >> 16;
            let t1 = ((r1[x] >> 4) * b1) >> 16;
            out.data[d * w * 3 + x] = ((t0 + t1 + 2) >> 2).clamp(0, 255) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppm_round_trip_and_rotation() {
        let mut img = Rgb::new(3, 2);
        for (i, v) in img.data.iter_mut().enumerate() {
            *v = i as u8;
        }
        assert_eq!(Rgb::from_ppm(&img.to_ppm()).unwrap(), img);
        let r = img.rotate_ccw();
        assert_eq!((r.width, r.height), (2, 3));
        // (the top right pixel goes to the top left)
        assert_eq!(&r.data[0..3], &img.data[6..9]);
        assert_eq!(img.rotate_ccw().rotate_ccw().rotate_ccw().rotate_ccw(), img);
    }
}
