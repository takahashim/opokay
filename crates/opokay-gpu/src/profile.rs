//! Profiling (`OPOKAY_PROFILE`): time spent recording vs. waiting for the GPU, and the GPU
//! time of each kernel (which the devices measure: `dev`).

use std::collections::HashMap;

/// The GPU time of each kernel by name (`OPOKAY_PROFILE=2`), however the device measures it.
#[derive(Default)]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct KernelTotals(HashMap<String, (f64, usize)>);

#[derive(Default)]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct Profile {
    pub(crate) last_sync: Option<web_time::Instant>,
    pub(crate) record: std::time::Duration,
    pub(crate) wait: std::time::Duration,
    pub(crate) dispatches: usize,
    pub(crate) syncs: usize,
}

impl KernelTotals {
    /// Adds a dispatch of `name` that took `ns`.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn add(&mut self, name: String, ns: f64) {
        let e = self.0.entry(name).or_default();
        e.0 += ns;
        e.1 += 1;
    }

    /// The kernels, longest first, on stderr under `title`.
    pub(crate) fn report(&self, title: &str) {
        if self.0.is_empty() {
            return;
        }
        let mut v: Vec<_> = self.0.iter().collect();
        v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        let total: f64 = v.iter().map(|x| x.1.0).sum();
        eprintln!("[{title}] total {:.1} ms", total / 1e6);
        for (name, (ns, n)) in v {
            eprintln!(
                "  {name:<34} {:>9.2} ms {:>5.1}%  {n:>6} calls  {:>8.1} us/call",
                ns / 1e6,
                100.0 * ns / total,
                ns / 1e3 / *n as f64
            );
        }
    }
}

impl Profile {
    /// Recording and waiting time per synchronization, on stderr.
    pub(crate) fn report(&self) {
        if self.syncs == 0 {
            return;
        }
        eprintln!(
            "[wgpu profile] {} syncs: record {:.2?}/sync, GPU wait {:.2?}/sync, {} dispatches/sync",
            self.syncs,
            self.record / self.syncs as u32,
            self.wait / self.syncs as u32,
            self.dispatches / self.syncs
        );
    }
}
