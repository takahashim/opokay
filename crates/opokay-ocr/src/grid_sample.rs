//! GridSample, 2D bilinear with zero padding, as a typed op with the corners computed once per
//! output point and the channels in parallel. tract's own goes through Vecs per sample, slow where
//! the points fall inside the input: the detector's 12 took 3 to 4 s of a dense page.
use rayon::prelude::*;
use tract_core::internal::*;
use tract_core::ops::nn::grid_sample::{GridSample, InterpolationMode, PaddingMode};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastGridSample(pub GridSample);

impl Op for FastGridSample {
    fn name(&self) -> StaticName {
        "FastGridSample".into()
    }
    op_as_typed_op!();
}

impl EvalOp for FastGridSample {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let g = &self.0;
        let fast = g.mode == InterpolationMode::Bilinear
            && g.padding_mode == PaddingMode::Zeros
            && inputs[0].rank() == 4
            && inputs[0].datum_type() == f32::datum_type()
            && inputs[1].datum_type() == f32::datum_type();
        if !fast {
            return EvalOp::eval(g, ctx, inputs);
        }
        let (x, grid) = args_2!(inputs);
        let x = x.to_plain_array_view::<f32>()?;
        let grid = grid.to_plain_array_view::<f32>()?;
        let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
        let (ho, wo) = (grid.shape()[1], grid.shape()[2]);
        let xs = x.as_slice().context("x not contiguous")?;
        let gs = grid.as_slice().context("grid not contiguous")?;
        let (fw, fh) = (w as f32, h as f32);
        let den = |v: f32, size: f32| {
            if g.align_corners { (v + 1.0) / 2.0 * (size - 1.0) } else { ((v + 1.0) * size - 1.0) / 2.0 }
        };
        let pts = ho * wo;
        let mut out = vec![0f32; n * c * pts];
        for b in 0..n {
            // (per point: the 4 corners' offsets in a plane, -1 outside, and their weights)
            let mut idx = vec![[-1isize; 4]; pts];
            let mut wt = vec![[0f32; 4]; pts];
            for p in 0..pts {
                let gx = den(gs[(b * pts + p) * 2], fw);
                let gy = den(gs[(b * pts + p) * 2 + 1], fh);
                let (x0, y0) = (gx.floor(), gy.floor());
                let (dx, dy) = (gx - x0, gy - y0);
                let (x0, y0) = (x0 as isize, y0 as isize);
                let corners = [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)];
                let ws = [(1.0 - dx) * (1.0 - dy), dx * (1.0 - dy), (1.0 - dx) * dy, dx * dy];
                for k in 0..4 {
                    let (cx, cy) = corners[k];
                    if cx >= 0 && cy >= 0 && (cx as usize) < w && (cy as usize) < h {
                        idx[p][k] = cy * w as isize + cx;
                        wt[p][k] = ws[k];
                    }
                }
            }
            let plane = h * w;
            out[b * c * pts..(b + 1) * c * pts].par_chunks_mut(pts).enumerate().for_each(|(ch, o)| {
                let src = &xs[(b * c + ch) * plane..(b * c + ch + 1) * plane];
                for p in 0..pts {
                    let mut s = 0f32;
                    for k in 0..4 {
                        let i = idx[p][k];
                        if i >= 0 {
                            s += wt[p][k] * src[i as usize];
                        }
                    }
                    o[p] = s;
                }
            });
        }
        let t = tract_ndarray::ArrayD::from_shape_vec(vec![n, c, ho, wo], out)?;
        Ok(tvec!(t.into_tensor().into_tvalue()))
    }
}

impl TypedOp for FastGridSample {
    as_op!();
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        self.0.output_facts(inputs)
    }
}

/// The typed model's GridSample nodes replaced by FastGridSample.
pub fn patch(model: &mut TypedModel) -> usize {
    let mut n = 0;
    for node in model.nodes.iter_mut() {
        if let Some(g) = node.op_as::<GridSample>() {
            node.op = Box::new(FastGridSample(g.clone()));
            n += 1;
        }
    }
    n
}
