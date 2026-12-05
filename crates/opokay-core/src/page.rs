//! How a sequence's positions map to the KV arena: pages of `PAGE` tokens, found through the
//! sequence's page table. What the bookkeeping of pages ([`crate::kv`]) and the rows of a pass
//! ([`crate::pass`]) both stand on.

/// KV cache page size in tokens. Sequences own lists of pages; a page can be shared by
/// several sequences (common prefixes) and is copied before it is written while shared.
pub const PAGE: usize = 128;

/// The arena slot of position `pos` of a sequence whose page table is `pages`.
pub fn slot(pages: &[u32], pos: usize) -> usize {
    pages[pos / PAGE] as usize * PAGE + pos % PAGE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_position_is_in_its_page_at_its_offset() {
        let pages = [7, 2];
        assert_eq!(slot(&pages, 0), 7 * PAGE);
        assert_eq!(slot(&pages, PAGE - 1), 7 * PAGE + PAGE - 1);
        assert_eq!(slot(&pages, PAGE), 2 * PAGE);
        assert_eq!(slot(&pages, PAGE + 5), 2 * PAGE + 5);
    }
}
