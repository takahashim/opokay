//! The models on tract: the layout detector (DEIM, `deim.py`) and the line recognizers (PARSeq,
//! `parseq.py`), with their inputs made and outputs read as NDL OCR-Lite's Python does.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use tract_linalg::multithread::{Executor, multithread_tract_scope};
use tract_onnx::prelude::*;

use crate::image::{Rgb, resize_cv_linear, resize_pil_bicubic};

type Plan = Arc<TypedRunnableModel>;

fn load(path: &Path, inputs: &[(DatumType, &[usize])]) -> Result<Plan> {
    let t = std::time::Instant::now();
    let mut model =
        tract_onnx::onnx().model_for_path(path).with_context(|| format!("reading the model {}", path.display()))?;
    for (i, (dt, shape)) in inputs.iter().enumerate() {
        model.set_input_fact(i, dt.fact(*shape).into())?;
    }
    let mut typed = model.into_typed()?;
    crate::grid_sample::patch(&mut typed);
    // (most of a load: the largest recognizer, its 100 steps unrolled, takes about 20 s here)
    let plan = typed.into_optimized()?.into_runnable()?;
    if std::env::var_os("OPOKAY_OCR_TIMING").is_some() {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        eprintln!("[ocr] {name} loaded in {:.1} s", t.elapsed().as_secs_f64());
    }
    Ok(plan)
}

/// What the detector found: the class (an index of [`CLASSES`]), the box in the page's pixels,
/// the score and the predicted size of the line (1, 2, 3: the recognizer to read it with).
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    pub class: usize,
    pub bbox: [i32; 4],
    pub score: f32,
    pub chars: f32,
}

/// The detector's classes (`config/ndl.yaml`), with the names the XML gives them (`ndl_parser.py`).
pub const CLASSES: [(&str, &str); 17] = [
    ("text_block", "本文ブロック"),
    ("line_main", "本文"),
    ("line_caption", "キャプション"),
    ("line_ad", "広告文字"),
    ("line_note", "割注"),
    ("line_note_tochu", "頭注"),
    ("block_fig", "図版"),
    ("block_ad", "広告"),
    ("block_pillar", "柱"),
    ("block_folio", "ノンブル"),
    ("block_rubi", "ルビ"),
    ("block_chart", "組織図"),
    ("block_eqn", "数式"),
    ("block_cfm", "化学式"),
    ("block_eng", "欧文"),
    ("block_table", "表組"),
    ("line_title", "タイトル本文"),
];

/// The layout detector: an 800 x 800 input of the page padded to a square.
pub struct Detector {
    plan: Plan,
    executor: Executor,
    /// (`--det-conf-threshold`)
    pub conf_threshold: f32,
}

const DET_SIZE: usize = 800;

impl Detector {
    pub fn new(path: &Path, threads: usize) -> Result<Detector> {
        let plan = load(path, &[(f32::datum_type(), &[1, 3, DET_SIZE, DET_SIZE]), (i64::datum_type(), &[1, 2])])?;
        let executor = if threads > 1 { Executor::multithread(threads) } else { Executor::SingleThread };
        Ok(Detector { plan, executor, conf_threshold: 0.25 })
    }

    /// The input (`DEIM.preprocess`): padded, resized as Pillow, normalized in f32 as numpy.
    fn input(img: &Rgb) -> Tensor {
        let sq = resize_pil_bicubic(&img.pad_square(), DET_SIZE, DET_SIZE);
        let mean = [0.485f32, 0.456, 0.406];
        let inv_std = [1.0 / 0.229f32, 1.0 / 0.224f32, 1.0 / 0.225f32];
        let k = (1.0f64 / 255.0) as f32;
        let plane = DET_SIZE * DET_SIZE;
        let mut v = vec![0f32; 3 * plane];
        for p in 0..plane {
            for c in 0..3 {
                v[c * plane + p] = (sq.data[p * 3 + c] as f32 * k - mean[c]) * inv_std[c];
            }
        }
        tract_ndarray::ArrayD::from_shape_vec(vec![1, 3, DET_SIZE, DET_SIZE], v).unwrap().into_tensor()
    }

    /// The detections over the threshold, in the model's order (`DEIM.detect`).
    pub fn detect(&self, img: &Rgb) -> Result<Vec<Detection>> {
        let x = Self::input(img);
        let size = tract_ndarray::arr2(&[[DET_SIZE as i64, DET_SIZE as i64]]).into_dyn().into_tensor();
        let outs = multithread_tract_scope(self.executor.clone(), || self.plan.run(tvec![x.into(), size.into()]))?;
        ensure!(outs.len() == 4, "the detector gave {} outputs (4: labels, boxes, scores, chars)", outs.len());
        let labels = outs[0].cast_to::<i64>()?;
        let labels = labels.to_plain_array_view::<i64>()?;
        let boxes = outs[1].to_plain_array_view::<f32>()?;
        let scores = outs[2].to_plain_array_view::<f32>()?;
        let chars = outs[3].cast_to::<f32>()?;
        let chars = chars.to_plain_array_view::<f32>()?;
        let n = scores.len();
        let side = img.width.max(img.height);
        // (float32 as numpy: the scale of the padded square over the input's side)
        let scale = side as f32 / DET_SIZE as f32;
        let mut out = Vec::new();
        for i in 0..n {
            let score = scores.as_slice().unwrap()[i];
            if score <= self.conf_threshold {
                continue;
            }
            let b = &boxes.as_slice().unwrap()[i * 4..i * 4 + 4];
            let mut bbox = [0i32; 4];
            for k in 0..4 {
                bbox[k] = ((b[k] * scale) as i32).clamp(0, side as i32);
            }
            let class = labels.as_slice().unwrap()[i] - 1;
            if !(0..CLASSES.len() as i64).contains(&class) {
                bail!("a detection of class {class}");
            }
            out.push(Detection { class: class as usize, bbox, score, chars: chars.as_slice().unwrap()[i] });
        }
        Ok(out)
    }
}

/// A line recognizer: a 24-pixel-high input of one width, characters out of the charset.
pub struct Recognizer {
    plan: Plan,
    width: usize,
    charset: Arc<Vec<char>>,
}

const REC_HEIGHT: usize = 24;

impl Recognizer {
    pub fn new(path: &Path, width: usize, charset: Arc<Vec<char>>) -> Result<Recognizer> {
        let plan = load(path, &[(f32::datum_type(), &[1, 3, REC_HEIGHT, width])])?;
        Ok(Recognizer { plan, width, charset })
    }

    /// The input (`PARSEQ.preprocess`): a tall line turned, resized as OpenCV, BGR in [-1, 1].
    fn input(&self, img: &Rgb) -> Tensor {
        let turned;
        let img = if img.height as f64 > img.width as f64 * 0.8 {
            turned = img.rotate_ccw();
            &turned
        } else {
            img
        };
        let r = resize_cv_linear(img, self.width, REC_HEIGHT);
        let plane = self.width * REC_HEIGHT;
        let mut v = vec![0f32; 3 * plane];
        for p in 0..plane {
            for c in 0..3 {
                v[c * plane + p] = r.data[p * 3 + (2 - c)] as f32 / 127.5 - 1.0;
            }
        }
        tract_ndarray::ArrayD::from_shape_vec(vec![1, 3, REC_HEIGHT, self.width], v).unwrap().into_tensor()
    }

    /// The line's text (`PARSEQ.read`): the best class at each position up to the first 0.
    pub fn read(&self, img: &Rgb) -> Result<String> {
        if img.is_empty() {
            return Ok(String::new());
        }
        let outs = self.plan.run(tvec![self.input(img).into()])?;
        let logits = outs[0].to_plain_array_view::<f32>()?;
        let shape = logits.shape();
        let (steps, classes) = (shape[1], shape[2]);
        let v = logits.as_slice().context("the recognizer's output")?;
        let mut s = String::new();
        for t in 0..steps {
            let row = &v[t * classes..(t + 1) * classes];
            // (the first of the largest, as numpy's argmax)
            let mut best = 0;
            for (i, &x) in row.iter().enumerate() {
                if x > row[best] {
                    best = i;
                }
            }
            if best == 0 {
                break;
            }
            s.push(*self.charset.get(best - 1).context("a class past the charset")?);
        }
        Ok(s)
    }
}

/// The recognizers' characters: `charset_train` of `config/NDLmoji.yaml`, a YAML string in
/// double quotes.
pub fn charset(yaml: &str) -> Result<Vec<char>> {
    let line = yaml
        .lines()
        .find_map(|l| l.trim_start().strip_prefix("charset_train:"))
        .context("no charset_train in the charset file")?
        .trim();
    let body =
        line.strip_prefix('"').and_then(|l| l.strip_suffix('"')).context("charset_train not in double quotes")?;
    let mut out = Vec::new();
    let mut it = body.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let e = it.next().context("a trailing backslash")?;
        let hex = |it: &mut std::str::Chars, n: usize| -> Result<char> {
            let h: String = it.take(n).collect();
            char::from_u32(u32::from_str_radix(&h, 16)?).context("a bad escape")
        };
        out.push(match e {
            '0' => '\0',
            'a' => '\x07',
            'b' => '\x08',
            't' | '\t' => '\t',
            'n' => '\n',
            'v' => '\x0b',
            'f' => '\x0c',
            'r' => '\r',
            'e' => '\x1b',
            ' ' => ' ',
            '"' => '"',
            '/' => '/',
            '\\' => '\\',
            'N' => '\u{85}',
            '_' => '\u{a0}',
            'L' => '\u{2028}',
            'P' => '\u{2029}',
            'x' => hex(&mut it, 2)?,
            'u' => hex(&mut it, 4)?,
            'U' => hex(&mut it, 8)?,
            other => bail!("an unknown escape \\{other}"),
        });
    }
    Ok(out)
}
