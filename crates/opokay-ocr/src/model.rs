//! The models on tract: the layout detector (DEIM, `deim.py`) and the line recognizers (PARSeq,
//! `parseq.py`), with their inputs made and outputs read as NDL OCR-Lite's Python does.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use tract_linalg::multithread::{Executor, multithread_tract_scope};
use tract_onnx::prelude::*;

use crate::image::{Rgb, resize_cv_linear, resize_pil_bicubic};
use crate::rect::Rect;

type Plan = Arc<TypedRunnableModel>;

fn load(path: &Path, inputs: &[(DatumType, &[usize])], timing: bool) -> Result<Plan> {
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
    if timing {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        eprintln!("[ocr] {name} loaded in {:.1} s", t.elapsed().as_secs_f64());
    }
    Ok(plan)
}

/// What the detector found: the class, the box in the page's pixels, the score and the
/// predicted size of the line (1, 2, 3: the recognizer to read it with).
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    pub class: Class,
    pub bbox: Rect,
    pub score: f32,
    pub chars: f32,
}

/// The detector's classes, in the order of its labels (`config/ndl.yaml`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    TextBlock,
    LineMain,
    LineCaption,
    LineAd,
    LineNote,
    LineNoteTochu,
    BlockFig,
    BlockAd,
    BlockPillar,
    BlockFolio,
    BlockRubi,
    BlockChart,
    BlockEqn,
    BlockCfm,
    BlockEng,
    BlockTable,
    LineTitle,
}

impl Class {
    pub const ALL: [Class; 17] = [
        Class::TextBlock,
        Class::LineMain,
        Class::LineCaption,
        Class::LineAd,
        Class::LineNote,
        Class::LineNoteTochu,
        Class::BlockFig,
        Class::BlockAd,
        Class::BlockPillar,
        Class::BlockFolio,
        Class::BlockRubi,
        Class::BlockChart,
        Class::BlockEqn,
        Class::BlockCfm,
        Class::BlockEng,
        Class::BlockTable,
        Class::LineTitle,
    ];

    /// The class of the detector's `index`th label.
    pub fn from_index(index: i64) -> Option<Class> {
        usize::try_from(index).ok().and_then(|i| Class::ALL.get(i).copied())
    }

    /// Its name in `config/ndl.yaml`.
    pub fn name(self) -> &'static str {
        match self {
            Class::TextBlock => "text_block",
            Class::LineMain => "line_main",
            Class::LineCaption => "line_caption",
            Class::LineAd => "line_ad",
            Class::LineNote => "line_note",
            Class::LineNoteTochu => "line_note_tochu",
            Class::BlockFig => "block_fig",
            Class::BlockAd => "block_ad",
            Class::BlockPillar => "block_pillar",
            Class::BlockFolio => "block_folio",
            Class::BlockRubi => "block_rubi",
            Class::BlockChart => "block_chart",
            Class::BlockEqn => "block_eqn",
            Class::BlockCfm => "block_cfm",
            Class::BlockEng => "block_eng",
            Class::BlockTable => "block_table",
            Class::LineTitle => "line_title",
        }
    }

    /// The name the XML gives it (`ndl_parser.py`).
    pub fn label(self) -> &'static str {
        match self {
            Class::TextBlock => "本文ブロック",
            Class::LineMain => "本文",
            Class::LineCaption => "キャプション",
            Class::LineAd => "広告文字",
            Class::LineNote => "割注",
            Class::LineNoteTochu => "頭注",
            Class::BlockFig => "図版",
            Class::BlockAd => "広告",
            Class::BlockPillar => "柱",
            Class::BlockFolio => "ノンブル",
            Class::BlockRubi => "ルビ",
            Class::BlockChart => "組織図",
            Class::BlockEqn => "数式",
            Class::BlockCfm => "化学式",
            Class::BlockEng => "欧文",
            Class::BlockTable => "表組",
            Class::LineTitle => "タイトル本文",
        }
    }

    /// Whether it is a line of text (`line_*`), the classes a line is read from.
    pub fn is_line(self) -> bool {
        self.name().starts_with("line_")
    }
}

/// The layout detector: an 800 x 800 input of the page padded to a square.
pub struct Detector {
    plan: Plan,
    executor: Executor,
    /// Detections of this score or less are dropped (`--det-conf-threshold`, 0.25 by default there
    /// too). It is above the layout's own 0.1 (`layout::SCORE_THR`, `get_relationship_rect`'s
    /// `score_thr`), which only acts if this is lowered.
    pub conf_threshold: f32,
}

const DET_SIZE: usize = 800;

impl Detector {
    pub fn new(path: &Path, threads: usize, timing: bool) -> Result<Detector> {
        let plan =
            load(path, &[(f32::datum_type(), &[1, 3, DET_SIZE, DET_SIZE]), (i64::datum_type(), &[1, 2])], timing)?;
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
        let (labels, boxes, scores, chars) = (
            labels.as_slice().context("the detector's labels")?,
            boxes.as_slice().context("the detector's boxes")?,
            scores.as_slice().context("the detector's scores")?,
            chars.as_slice().context("the detector's character counts")?,
        );
        ensure!(
            boxes.len() >= scores.len() * 4 && labels.len() >= scores.len() && chars.len() >= scores.len(),
            "the detector's outputs differ in length"
        );
        let n = scores.len();
        let side = img.width.max(img.height);
        // (float32 as numpy: the scale of the padded square over the input's side)
        let scale = side as f32 / DET_SIZE as f32;
        let mut out = Vec::new();
        for i in 0..n {
            let score = scores[i];
            if score <= self.conf_threshold {
                continue;
            }
            let b = &boxes[i * 4..i * 4 + 4];
            let [x0, y0, x1, y1] = [0, 1, 2, 3].map(|k| i64::from(((b[k] * scale) as i32).clamp(0, side as i32)));
            let label = labels[i] - 1;
            let Some(class) = Class::from_index(label) else { bail!("a detection of class {label}") };
            out.push(Detection { class, bbox: Rect::from_xyxy(x0, y0, x1, y1), score, chars: chars[i] });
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
    pub fn new(path: &Path, width: usize, charset: Arc<Vec<char>>, timing: bool) -> Result<Recognizer> {
        let plan = load(path, &[(f32::datum_type(), &[1, 3, REC_HEIGHT, width])], timing)?;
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

/// The newest model file of `dir` named `prefix*.onnx`.
pub fn find_model(dir: &Path, prefix: &str) -> Result<PathBuf> {
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {} (NDL OCR-Lite's models)", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix) && n.ends_with(".onnx"))
        })
        .collect();
    names.sort();
    names.pop().with_context(|| format!("no {prefix}*.onnx in {}", dir.display()))
}

/// The recognizers' characters, from NDL OCR-Lite's `config/NDLmoji.yaml`.
pub fn load_charset(file: &Path) -> Result<Vec<char>> {
    let yaml = std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
    charset(&yaml)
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
