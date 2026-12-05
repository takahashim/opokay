//! A box on a page, in pixels. The models and the layout speak of boxes as corners
//! (`x0, y0, x1, y1`) and as a corner with a size (`x, y, w, h`); one type holds both.

/// A box by its top left corner and its size (a width or height of 0 or less is an empty box).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    pub x: i64,
    pub y: i64,
    pub w: i64,
    pub h: i64,
}

impl Rect {
    /// The box from its corners.
    pub fn from_xyxy(x0: i64, y0: i64, x1: i64, y1: i64) -> Rect {
        Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 }
    }

    /// The right edge.
    pub fn x1(&self) -> i64 {
        self.x + self.w
    }

    /// The bottom edge.
    pub fn y1(&self) -> i64 {
        self.y + self.h
    }

    /// `[x0, y0, x1, y1]`.
    pub fn xyxy(&self) -> [i64; 4] {
        [self.x, self.y, self.x1(), self.y1()]
    }

    /// The center, rounded down (as Python's `//` does).
    pub fn center(&self) -> (i64, i64) {
        ((self.x + self.x1()).div_euclid(2), (self.y + self.y1()).div_euclid(2))
    }

    /// Whether `(px, py)` is in the box, its edges included.
    pub fn contains(&self, (px, py): (i64, i64)) -> bool {
        self.x <= px && px <= self.x1() && self.y <= py && py <= self.y1()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corners_and_center() {
        let r = Rect::from_xyxy(10, 20, 15, 30);
        assert_eq!((r.w, r.h, r.x1(), r.y1()), (5, 10, 15, 30));
        assert_eq!(r.xyxy(), [10, 20, 15, 30]);
        // (rounded down, also below 0)
        assert_eq!(r.center(), (12, 25));
        assert_eq!(Rect::from_xyxy(-3, -4, 0, 0).center(), (-2, -2));
        assert!(r.contains((10, 30)) && !r.contains((16, 25)));
    }
}
