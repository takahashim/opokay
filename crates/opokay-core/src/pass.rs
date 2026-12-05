//! The rows of a forward pass: what each row is and which KV pages it reads and writes.

use crate::page;

/// Row metadata of one forward pass. Rows of the same sequence are consecutive and have
/// consecutive positions; every row sees the keys of its own sequence at positions `<= pos`.
#[derive(Debug, Clone, Default)]
pub struct PassMeta {
    /// Token id of each row.
    pub ids: Vec<u32>,
    /// Absolute position of each row in its sequence.
    pub pos: Vec<u32>,
    /// Arena slot (`page * PAGE + pos % PAGE`) where the row's K/V are written.
    pub kv_slot: Vec<u32>,
    /// Offset of the row's sequence page table in `pages`.
    pub pt_off: Vec<u32>,
    /// Page tables of the sequences in the pass, concatenated.
    pub pages: Vec<u32>,
}

impl PassMeta {
    /// The pass of the rows `rows` alone (in that order), with the same page tables.
    pub fn select(&self, rows: &[usize]) -> PassMeta {
        let pick = |v: &[u32]| rows.iter().map(|&r| v[r]).collect();
        PassMeta {
            ids: pick(&self.ids),
            pos: pick(&self.pos),
            kv_slot: pick(&self.kv_slot),
            pt_off: pick(&self.pt_off),
            pages: self.pages.clone(),
        }
    }

    /// The page table of row `row`'s sequence (followed by those of later sequences).
    pub fn page_table(&self, row: usize) -> &[u32] {
        &self.pages[self.pt_off[row] as usize..]
    }

    /// The arena slot of position `pos` of row `row`'s sequence.
    pub fn slot(&self, row: usize, pos: usize) -> usize {
        page::slot(self.page_table(row), pos)
    }
}

/// The rows of a pass: its metadata, and the row of each item's last token.
pub struct PassRows {
    pub meta: PassMeta,
    pub last: Vec<usize>,
}
