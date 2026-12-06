//! `SegPostingPatch` merge operand for `cf_attr_postings`.
//!
//! Updating a filterable attribute in place (same `RowId`) must remove the row's `LocalId` from
//! the posting of the old value and add it to the posting of the new value. Both edits are
//! expressed as a `SegPostingPatch` operand so no read-modify-write is needed on the write path.
//!
//! ```text
//! [version: u8 = 0x01]
//! [add_count: u32 LE][add_locals: add_count × u32 LE, ascending, unique]
//! [rem_count: u32 LE][rem_locals: rem_count × u32 LE, ascending, unique]
//! ```

use std::collections::BTreeMap;

use roaring::RoaringBitmap;

use izzydb_core::config::LocalId;
use izzydb_core::error::{Result, TreeError};

use super::SegPosting;

/// Binary version byte of the `SegPostingPatch` operand format.
pub const SEG_POSTING_PATCH_VERSION: u8 = 0x01;

/// Decoded `SegPostingPatch`: locals to add to and remove from one segment posting.
///
/// ```text
/// SegPostingPatch { add: [5, 9], rem: [2] }   // posting {1,2} -> {1,5,9}
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SegPostingPatch {
    /// Ascending, unique locals to insert.
    pub add: Vec<LocalId>,
    /// Ascending, unique locals to remove; disjoint from `add`.
    pub rem: Vec<LocalId>,
}

impl SegPostingPatch {
    /// Build a patch from arbitrary (unsorted, possibly overlapping) edits; a local listed in
    /// both `add` and `rem` is treated as an add.
    pub fn new(add: impl IntoIterator<Item = LocalId>, rem: impl IntoIterator<Item = LocalId>) -> Self {
        let mut add: Vec<LocalId> = add.into_iter().collect();
        add.sort_unstable();
        add.dedup();
        let mut rem: Vec<LocalId> = rem.into_iter().filter(|l| add.binary_search(l).is_err()).collect();
        rem.sort_unstable();
        rem.dedup();
        Self { add, rem }
    }

    /// True when the patch changes nothing.
    pub fn is_empty(&self) -> bool {
        self.add.is_empty() && self.rem.is_empty()
    }

    /// Encode the operand.
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(9 + (self.add.len() + self.rem.len()) * 4);
        buf.push(SEG_POSTING_PATCH_VERSION);
        buf.extend_from_slice(&(self.add.len() as u32).to_le_bytes());
        for l in &self.add {
            buf.extend_from_slice(&l.to_le_bytes());
        }
        buf.extend_from_slice(&(self.rem.len() as u32).to_le_bytes());
        for l in &self.rem {
            buf.extend_from_slice(&l.to_le_bytes());
        }
        buf
    }

    /// Decode an operand.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let err = |m: &str| TreeError::CorruptedData(format!("cf_attr_postings patch: {m}"));
        if bytes.first() != Some(&SEG_POSTING_PATCH_VERSION) {
            return Err(err("unsupported version"));
        }
        let mut off = 1usize;
        let read_list = |off: &mut usize| -> Result<Vec<LocalId>> {
            let n = bytes
                .get(*off..*off + 4)
                .ok_or_else(|| err("truncated count"))?;
            let n = u32::from_le_bytes(n.try_into().unwrap()) as usize;
            *off += 4;
            let end = off
                .checked_add(n.checked_mul(4).ok_or_else(|| err("count overflow"))?)
                .ok_or_else(|| err("count overflow"))?;
            let raw = bytes.get(*off..end).ok_or_else(|| err("truncated locals"))?;
            *off = end;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect())
        };
        let add = read_list(&mut off)?;
        let rem = read_list(&mut off)?;
        if off != bytes.len() {
            return Err(err("trailing bytes"));
        }
        Ok(Self { add, rem })
    }
}

/// Apply `operands` (oldest first) to `existing` and return an encoded [`SegPosting`].
///
/// An empty result is encoded as an empty sparse posting (`[0x00]`), which every posting reader
/// treats as zero matches.
pub fn full_merge_postings<'a>(
    existing: Option<&[u8]>,
    operands: impl IntoIterator<Item = &'a [u8]>,
) -> Result<Vec<u8>> {
    let mut bm: RoaringBitmap = match existing {
        Some(bytes) => SegPosting::decode(bytes)?.into_bitmap(),
        None => RoaringBitmap::new(),
    };
    for op in operands {
        let patch = SegPostingPatch::decode(op)?;
        for l in &patch.rem {
            bm.remove(*l);
        }
        for l in &patch.add {
            bm.insert(*l);
        }
    }
    SegPosting::from_bitmap(bm).encode()
}

/// Combine `operands` (oldest first) into one `SegPostingPatch` with last-writer-wins per local.
pub fn partial_merge_postings<'a>(
    operands: impl IntoIterator<Item = &'a [u8]>,
) -> Result<Vec<u8>> {
    // `true` = final state is "present", `false` = final state is "absent".
    let mut state: BTreeMap<LocalId, bool> = BTreeMap::new();
    for op in operands {
        let patch = SegPostingPatch::decode(op)?;
        for l in patch.rem {
            state.insert(l, false);
        }
        for l in patch.add {
            state.insert(l, true);
        }
    }
    let add = state.iter().filter(|&(_, &p)| p).map(|(&l, _)| l);
    let rem = state.iter().filter(|&(_, &p)| !p).map(|(&l, _)| l);
    Ok(SegPostingPatch::new(add, rem).encode())
}
