//! The line recognizers, by the number of characters they take: each crop is read by the one of
//! its predicted size, and again by the next larger when the text fills it (`process_cascade`).

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::image::Rgb;
use crate::model::Recognizer;

/// One recognizer's model and when its reading is not enough.
pub(crate) struct Tier {
    /// The start of its file's name in the models' directory.
    pub prefix: &'static str,
    /// Its input's width.
    pub width: usize,
    /// A line it reads in this many characters or more goes to the next tier (the model holds
    /// 30, 50 and 100 characters).
    pub refill_at: Option<usize>,
}

pub(crate) const TIERS: [Tier; 3] = [
    Tier { prefix: "parseq-ndl-24x256-30-", width: 256, refill_at: Some(25) },
    Tier { prefix: "parseq-ndl-24x384-50-", width: 384, refill_at: Some(45) },
    Tier { prefix: "parseq-ndl-24x768-100-", width: 768, refill_at: None },
];

/// A line of the largest tier of this many characters or more, if wider than tall, is read
/// again in halves: it may have been cut off.
const HALVE_AT: usize = 98;

/// The tier a crop starts at, from the detector's predicted size (3: up to 30 characters,
/// 2: up to 50, else up to 100).
pub(crate) fn first_tier(predicted: f64) -> usize {
    if predicted == 3.0 {
        0
    } else if predicted == 2.0 {
        1
    } else {
        2
    }
}

/// The recognizers of [`TIERS`], and the threads that read crops with them.
pub(crate) struct Cascade {
    recognizers: [Recognizer; 3],
    pool: rayon::ThreadPool,
    timing: bool,
}

impl Cascade {
    pub fn new(recognizers: Vec<Recognizer>, threads: usize, timing: bool) -> Result<Cascade> {
        let recognizers = recognizers.try_into().ok().context("a recognizer for each tier")?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build()?;
        Ok(Cascade { recognizers, pool, timing })
    }

    /// The text of each crop, given the detector's predicted size of each.
    pub fn read(&self, crops: &[Rgb], predicted: &[f64]) -> Result<Vec<String>> {
        let mut text = vec![String::new(); crops.len()];
        let mut waiting: [Vec<usize>; 3] = Default::default();
        for (i, &p) in predicted.iter().enumerate() {
            waiting[first_tier(p)].push(i);
        }
        for (t, tier) in TIERS.iter().enumerate() {
            let todo = std::mem::take(&mut waiting[t]);
            let started = std::time::Instant::now();
            let read = self.read_all(t, todo.iter().map(|&i| &crops[i]).collect())?;
            if self.timing {
                eprintln!("[ocr] recognizer {t}: {} lines in {:.2} s", todo.len(), started.elapsed().as_secs_f64());
            }
            let mut promoted = false;
            for (&i, s) in todo.iter().zip(read) {
                match tier.refill_at {
                    Some(n) if s.chars().count() >= n => {
                        waiting[t + 1].push(i);
                        promoted = true;
                    }
                    _ => text[i] = s,
                }
            }
            if promoted {
                waiting[t + 1].sort_unstable();
            }
        }
        // (the halves of the wide lines that filled the largest)
        let full: Vec<usize> = (0..crops.len())
            .filter(|&i| text[i].chars().count() >= HALVE_AT && crops[i].height < crops[i].width)
            .collect();
        let mut halves = Vec::new();
        for &i in &full {
            let c = &crops[i];
            let half = (c.width / 2) as i64;
            halves.push(c.crop(0, 0, half, c.height as i64));
            halves.push(c.crop(half, 0, c.width as i64 - half, c.height as i64));
        }
        let read = self.read_all(2, halves.iter().collect())?;
        for (&i, pair) in full.iter().zip(read.chunks(2)) {
            text[i] = pair.concat();
        }
        Ok(text)
    }

    /// The crops read by recognizer `t`, in parallel.
    fn read_all(&self, t: usize, crops: Vec<&Rgb>) -> Result<Vec<String>> {
        let rec = &self.recognizers[t];
        self.pool.install(|| crops.into_par_iter().map(|c| rec.read(c)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_detectors_size_picks_the_first_tier() {
        assert_eq!([3.0, 2.0, 1.0, 2.4, 100.0].map(first_tier), [0, 1, 2, 2, 2]);
    }

    #[test]
    fn every_tier_but_the_last_hands_on() {
        let refills: Vec<_> = TIERS.iter().map(|t| t.refill_at).collect();
        assert_eq!(refills, [Some(25), Some(45), None]);
        // (the models are 30, 50 and 100 characters wide of 8 pixels' steps, as their names say)
        assert!(TIERS.iter().all(|t| t.prefix.contains(&format!("24x{}-", t.width))));
    }
}
