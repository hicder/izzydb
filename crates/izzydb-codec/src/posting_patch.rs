//! `SegPostingPatch` merge operands for `cf_attr_postings`.
//!
//! Binary format (v1):
//! ```text
//! [version: u8 = 0x01]
//! [add_count: u32 LE][add_locals: add_count * u32 LE (sorted, unique)]
//! [rem_count: u32 LE][rem_locals: rem_count * u32 LE (sorted, unique)]
//! ```
//! `add_locals` and `rem_locals` are disjoint within one operand.

use std::collections::BTreeMap;

use izzydb_core::config::LocalId;
use izzydb_core::error::{Result, TreeError};

use super::posting::SegPosting;

pub const SEG_POSTING_PATCH_VERSION: u8 = 0x01;

/// A decoded `SegPostingPatch` operand.
///
/// ```text
/// SegPostingPatch { adds: vec![3, 9], removes: vec![4] }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SegPostingPatch {
    /// Sorted-unique `LocalId`s to insert.
    pub adds: Vec<LocalId>,
    /// Sorted-unique `LocalId`s to remove.
    pub removes: Vec<LocalId>,
}

impl SegPostingPatch {
    /// Build a patch from (possibly unsorted) add/remove iterables; last operation per
    /// `LocalId` in `ops` order wins when built via [`Self::from_ops`].
    pub fn new(
        adds: impl IntoIterator<Item = LocalId>,
        removes: impl IntoIterator<Item = LocalId>,
    ) -> Self {
        let mut adds: Vec<LocalId> = adds.into_iter().collect();
        let mut removes: Vec<LocalId> = removes.into_iter().collect();
        adds.sort_unstable();
        adds.dedup();
        removes.sort_unstable();
        removes.dedup();
        removes.retain(|l| adds.binary_search(l).is_err());
        Self { adds, removes }
    }

    /// Build from chronological `(local, is_add)` operations; last op per local wins.
    pub fn from_ops(ops: impl IntoIterator<Item = (LocalId, bool)>) -> Self {
        let mut state: BTreeMap<LocalId, bool> = BTreeMap::new();
        for (local, is_add) in ops {
            state.insert(local, is_add);
        }
        let mut adds = Vec::new();
        let mut removes = Vec::new();
        for (local, is_add) in state {
            if is_add {
                adds.push(local);
            } else {
                removes.push(local);
            }
        }
        Self { adds, removes }
    }

    pub fn is_empty(&self) -> bool {
        self.adds.is_empty() && self.removes.is_empty()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(9 + (self.adds.len() + self.removes.len()) * 4);
        buf.push(SEG_POSTING_PATCH_VERSION);
        buf.extend_from_slice(&(self.adds.len() as u32).to_le_bytes());
        for &l in &self.adds {
            buf.extend_from_slice(&l.to_le_bytes());
        }
        buf.extend_from_slice(&(self.removes.len() as u32).to_le_bytes());
        for &l in &self.removes {
            buf.extend_from_slice(&l.to_le_bytes());
        }
        buf
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 9 {
            return Err(TreeError::CorruptedData("SegPostingPatch too short".into()));
        }
        if bytes[0] != SEG_POSTING_PATCH_VERSION {
            return Err(TreeError::CorruptedData(format!(
                "unsupported SegPostingPatch version: {}",
                bytes[0]
            )));
        }
        let read_list = |off: &mut usize| -> Result<Vec<LocalId>> {
            if *off + 4 > bytes.len() {
                return Err(TreeError::CorruptedData(
                    "SegPostingPatch count truncated".into(),
                ));
            }
            let count = u32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap()) as usize;
            *off += 4;
            let end = off.checked_add(count.saturating_mul(4)).ok_or_else(|| {
                TreeError::CorruptedData("SegPostingPatch length overflow".into())
            })?;
            if end > bytes.len() {
                return Err(TreeError::CorruptedData(
                    "SegPostingPatch locals truncated".into(),
                ));
            }
            let mut out = Vec::with_capacity(count);
            let mut prev: Option<LocalId> = None;
            for i in 0..count {
                let v = u32::from_le_bytes(bytes[*off + i * 4..*off + i * 4 + 4].try_into().unwrap());
                if let Some(p) = prev
                    && v <= p
                {
                    return Err(TreeError::CorruptedData(
                        "SegPostingPatch locals not strictly ascending".into(),
                    ));
                }
                prev = Some(v);
                out.push(v);
            }
            *off = end;
            Ok(out)
        };
        let mut off = 1usize;
        let adds = read_list(&mut off)?;
        let removes = read_list(&mut off)?;
        if off != bytes.len() {
            return Err(TreeError::CorruptedData(
                "SegPostingPatch trailing bytes".into(),
            ));
        }
        if adds.iter().any(|l| removes.binary_search(l).is_ok()) {
            return Err(TreeError::CorruptedData(
                "SegPostingPatch adds/removes overlap".into(),
            ));
        }
        Ok(Self { adds, removes })
    }
}

/// Full merge: apply `operands` (oldest first) to the posting in `existing` (if any),
/// returning a freshly encoded `SegPosting` (empty sparse posting when the result is empty).
pub fn merge_posting_operands(existing: Option<&[u8]>, operands: &[&[u8]]) -> Result<Vec<u8>> {
    let mut posting = match existing {
        Some(bytes) => SegPosting::decode(bytes)?,
        None => SegPosting::default(),
    };
    for op in operands {
        let patch = SegPostingPatch::decode(op)?;
        for &l in &patch.removes {
            posting.remove(l);
        }
        for &l in &patch.adds {
            posting.insert(l);
        }
    }
    posting.encode()
}

/// Partial merge: collapse `operands` (oldest first, last op per `LocalId` wins) into one patch.
pub fn partial_merge_posting_operands(operands: &[&[u8]]) -> Result<Vec<u8>> {
    let mut patches = Vec::with_capacity(operands.len());
    for op in operands {
        patches.push(SegPostingPatch::decode(op)?);
    }
    let mut state: BTreeMap<LocalId, bool> = BTreeMap::new();
    for patch in &patches {
        for &l in &patch.removes {
            state.insert(l, false);
        }
        for &l in &patch.adds {
            state.insert(l, true);
        }
    }
    let mut adds = Vec::new();
    let mut removes = Vec::new();
    for (local, is_add) in state {
        if is_add {
            adds.push(local);
        } else {
            removes.push(local);
        }
    }
    Ok(SegPostingPatch { adds, removes }.encode())
}

#[cfg(test)]
mod tests {
    use super::*;
    use roaring::RoaringBitmap;

    #[test]
    fn seg_posting_patch_roundtrip_and_merge() {
        let base = SegPosting::from_locals(&[1, 2, 3]).encode().unwrap();
        let p1 = SegPostingPatch::new([2, 4], [1]).encode();
        let p2 = SegPostingPatch::new([], [2]).encode();
        let merged = merge_posting_operands(Some(&base), &[&p1, &p2]).unwrap();
        let posting = SegPosting::decode(&merged).unwrap();
        let expected: RoaringBitmap = [3, 4].into_iter().collect();
        assert_eq!(posting.as_bitmap(), &expected);

        // Partial merge: 2 add then remove cancels out of adds.
        let combined = partial_merge_posting_operands(&[&p1, &p2]).unwrap();
        assert_eq!(
            SegPostingPatch::decode(&combined).unwrap(),
            SegPostingPatch::new([4], [1, 2])
        );
        let via = merge_posting_operands(Some(&base), &[&combined]).unwrap();
        assert_eq!(via, merged);
    }

    #[test]
    fn seg_posting_patch_empty_result_and_no_base() {
        let base = SegPosting::from_locals(&[5]).encode().unwrap();
        let p = SegPostingPatch::new([], [5]).encode();
        let merged = merge_posting_operands(Some(&base), &[&p]).unwrap();
        // Empty sparse posting (1 byte tag).
        assert_eq!(merged, vec![0]);
        let from_none = SegPostingPatch::new([7], []).encode();
        let merged = merge_posting_operands(None, &[&from_none]).unwrap();
        assert_eq!(
            SegPosting::decode(&merged).unwrap().as_bitmap(),
            &RoaringBitmap::from_iter([7])
        );
    }

    #[test]
    fn seg_posting_patch_sparse_roaring_transition() {
        let locals: Vec<u32> = (0..40).collect();
        let base = SegPosting::from_locals(&locals).encode().unwrap();
        let removes: Vec<u32> = (0..39).collect();
        let p = SegPostingPatch::new([], removes).encode();
        let merged = merge_posting_operands(Some(&base), &[&p]).unwrap();
        assert_eq!(merged[0], 0); // sparse again
        assert_eq!(SegPosting::decode(&merged).unwrap().as_bitmap().len(), 1);
    }

    #[test]
    fn seg_posting_patch_rejects_corruption() {
        assert!(SegPostingPatch::decode(&[]).is_err());
        assert!(SegPostingPatch::decode(&[9, 0, 0, 0, 0, 0, 0, 0, 0]).is_err());
        // Overlapping add/remove
        let mut buf = vec![1u8];
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        assert!(SegPostingPatch::decode(&buf).is_err());
        // Unsorted
        let mut buf = vec![1u8];
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        assert!(SegPostingPatch::decode(&buf).is_err());
    }
}
