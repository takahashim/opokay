//! The GPU time of each dispatch from timestamp queries (`OPOKAY_PROFILE=2`): two per dispatch,
//! written by a compute pass of its own, read back with the next read.

use crate::profile::KernelTotals;

/// The dispatches timed between two reads; those after them are not.
const MAX_TIMED: usize = 2048;

/// Bytes of a dispatch's two timestamps.
const PAIR_BYTES: u64 = 16;

pub(super) struct Timestamps {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    staging: wgpu::Buffer,
    period_ns: f64,
    /// The names of the dispatches timed since the last read, in the order of their queries.
    pending: Vec<String>,
    totals: KernelTotals,
}

/// Where a pass writes its times.
pub(super) struct PassTimes {
    queries: wgpu::QuerySet,
    first: u32,
}

impl PassTimes {
    pub(super) fn writes(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(self.first),
            end_of_pass_write_index: Some(self.first + 1),
        }
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))] // (read back by the blocking `read` only)
impl Timestamps {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: MAX_TIMED as u64 * PAIR_BYTES,
                usage,
                mapped_at_creation: false,
            })
        };
        Timestamps {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: (MAX_TIMED * 2) as u32,
            }),
            resolve: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            staging: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            period_ns: queue.get_timestamp_period() as f64,
            pending: Vec::new(),
            totals: KernelTotals::default(),
        }
    }

    /// The queries of the next pass, a dispatch of `name`; `None` when all are taken.
    pub(super) fn next_pass(&mut self, name: String) -> Option<PassTimes> {
        (self.pending.len() < MAX_TIMED).then(|| {
            let first = 2 * self.pending.len() as u32;
            self.pending.push(name);
            PassTimes { queries: self.queries.clone(), first }
        })
    }

    /// Records the copy of the pending times to where [`Timestamps::collect`] reads them.
    pub(super) fn resolve(&self, enc: &mut wgpu::CommandEncoder) {
        if !self.pending.is_empty() {
            enc.resolve_query_set(&self.queries, 0..2 * self.pending.len() as u32, &self.resolve, 0);
            enc.copy_buffer_to_buffer(&self.resolve, 0, &self.staging, 0, self.pending.len() as u64 * PAIR_BYTES);
        }
    }

    /// Adds the pending times to the totals, once the submission of [`Timestamps::resolve`] is done.
    pub(super) fn collect(&mut self, device: &wgpu::Device) {
        if self.pending.is_empty() {
            return;
        }
        let ts: Vec<[u64; 2]> = {
            let bytes = self.pending.len() as u64 * PAIR_BYTES;
            self.staging.map_async(wgpu::MapMode::Read, ..bytes, |r| r.expect("map failed"));
            device.poll(wgpu::PollType::wait_indefinitely()).expect("device lost");
            bytemuck::cast_slice(&self.staging.get_mapped_range(..bytes).expect("mapped")).to_vec()
        };
        self.staging.unmap();
        for (name, [begin, end]) in self.pending.drain(..).zip(ts) {
            self.totals.add(name, end.saturating_sub(begin) as f64 * self.period_ns);
        }
    }

    pub(super) fn report(&self) {
        self.totals.report("wgpu kernels");
    }
}
