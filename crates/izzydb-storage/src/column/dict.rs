//! Chunk-scoped string dictionary codec (`cf_columns` dictionary blobs).
//!
//! Binary format (version 1):
//! ```text
//! [version: u8 = 1]
//! [flags: u8]                    // bit 0: DICT_FLAG_SORTED (entries in strict UTF-8 byte order)
//! [reserved: u16 = 0]
//! [entry_count: u32 LE]          // N
//! [offsets: (N + 1) * u32 LE]    // monotonic byte offsets into data; offsets[0] == 0
//! [data: bytes]                  // concatenated entry bytes
//! ```

use std::collections::HashMap;
use std::ops::Range;
use std::sync::OnceLock;

use izzydb_core::error::{Result, TreeError};

/// Version byte stored at the start of every `ColumnDict` blob.
pub const COLUMN_DICT_VERSION: u8 = 1;
/// Header flag bit: dictionary entries are stored in strictly ascending byte order.
pub const DICT_FLAG_SORTED: u8 = 0x01;
/// Default maximum distinct entries accepted while building one chunk dictionary.
pub const MAX_DICT_ENTRIES: usize = 65_536;
/// Default maximum concatenated entry bytes accepted while building one chunk dictionary.
pub const MAX_DICT_BYTES: usize = 2 * 1024 * 1024;

const DICT_HEADER_LEN: usize = 8;

/// Comparison operator understood by [`ColumnDict::range_bounds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    /// Strictly less than the target.
    Lt,
    /// Less than or equal to the target.
    Lte,
    /// Strictly greater than the target.
    Gt,
    /// Greater than or equal to the target.
    Gte,
}

/// Owned, decodable chunk dictionary mapping dense `u32` codes to string bytes.
///
/// Dictionaries live in `cf_columns` under `column_dict_key(seg, attr, chunk)` and are shared by
/// up to 256 data blocks (`65,536` rows) in one sealed segment. Sorted dictionaries support
/// binary-search equality and contiguous code-range pushdown; in-place appends that break sorted
/// order flip the `sorted` flag and maintain a hash index for O(1) equality lookups.
///
/// ```text
/// let dict = ColumnDict::parse(&bytes)?;
/// assert_eq!(dict.find_eq(b"beta"), Some(1));
/// assert_eq!(dict.get(1), Some(b"beta".as_slice()));
/// ```
#[derive(Debug, Clone)]
pub struct ColumnDict {
    /// `true` when entries are in strictly ascending byte order (`DICT_FLAG_SORTED`).
    sorted: bool,
    /// `entry_count + 1` monotonic byte offsets into `data` (`offsets[0] == 0`).
    offsets: Vec<u32>,
    /// Concatenated entry bytes, sliced by `offsets`.
    data: Vec<u8>,
    /// Hash map from entry bytes to code, built lazily only when an unsorted dictionary is
    /// probed with `find_eq`.
    unsorted_index: OnceLock<HashMap<Box<[u8]>, u32>>,
}

fn validate_utf8_entry(bytes: &[u8]) -> Result<()> {
    std::str::from_utf8(bytes).map(|_| ()).map_err(|e| {
        TreeError::CorruptedData(format!("ColumnDict entry invalid utf8: {e}"))
    })
}

fn build_unsorted_index(offsets: &[u32], data: &[u8]) -> HashMap<Box<[u8]>, u32> {
    let count = offsets.len().saturating_sub(1);
    let mut index = HashMap::with_capacity(count);
    for i in 0..count {
        let start = offsets[i] as usize;
        let end = offsets[i + 1] as usize;
        index.insert(data[start..end].to_vec().into_boxed_slice(), i as u32);
    }
    index
}

impl Default for ColumnDict {
    fn default() -> Self {
        Self::new()
    }
}

impl ColumnDict {
    /// Create an empty sorted dictionary.
    pub fn new() -> Self {
        Self {
            sorted: true,
            offsets: vec![0],
            data: Vec::new(),
            unsorted_index: OnceLock::new(),
        }
    }

    /// Build a sorted dictionary from entries already in strictly ascending byte order.
    pub fn from_sorted_entries<I, S>(entries: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<[u8]>,
    {
        let mut dict = Self::new();
        for entry in entries {
            let bytes = entry.as_ref();
            validate_utf8_entry(bytes)?;
            if let Some(last_code) = dict.len().checked_sub(1) {
                let last = dict.get(last_code as u32).unwrap();
                if bytes <= last {
                    return Err(TreeError::CorruptedData(
                        "ColumnDict entries are not strictly sorted".into(),
                    ));
                }
            }
            dict.push_raw(bytes)?;
        }
        Ok(dict)
    }

    /// Build a dictionary by appending `entries` in order, clearing `sorted` if an entry is
    /// not greater than the previous entry.
    pub fn from_entries<I, S>(entries: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<[u8]>,
    {
        let mut dict = Self::new();
        for entry in entries {
            dict.append(entry.as_ref())?;
        }
        Ok(dict)
    }

    /// Parse and validate a `ColumnDict` blob.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < DICT_HEADER_LEN {
            return Err(TreeError::CorruptedData(
                "ColumnDict header truncated".into(),
            ));
        }
        if bytes[0] != COLUMN_DICT_VERSION {
            return Err(TreeError::CorruptedData(format!(
                "unsupported ColumnDict version: {}",
                bytes[0]
            )));
        }
        let flags = bytes[1];
        if flags & !DICT_FLAG_SORTED != 0 {
            return Err(TreeError::CorruptedData(format!(
                "invalid ColumnDict flags: {flags:#04x}"
            )));
        }
        let reserved = u16::from_le_bytes([bytes[2], bytes[3]]);
        if reserved != 0 {
            return Err(TreeError::CorruptedData(
                "ColumnDict reserved bytes non-zero".into(),
            ));
        }
        let entry_count = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let offsets_count = entry_count
            .checked_add(1)
            .ok_or_else(|| TreeError::CorruptedData("ColumnDict offset count overflow".into()))?;
        let offsets_bytes = offsets_count
            .checked_mul(4)
            .ok_or_else(|| TreeError::CorruptedData("ColumnDict offsets size overflow".into()))?;
        let data_start = DICT_HEADER_LEN
            .checked_add(offsets_bytes)
            .ok_or_else(|| TreeError::CorruptedData("ColumnDict size overflow".into()))?;
        if bytes.len() < data_start {
            return Err(TreeError::CorruptedData(
                "ColumnDict offsets/data truncated".into(),
            ));
        }
        let data_len = bytes.len() - data_start;
        let mut offsets = Vec::with_capacity(offsets_count);
        let mut prev = 0u32;
        for i in 0..offsets_count {
            let off = DICT_HEADER_LEN + i * 4;
            let value = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            if i == 0 {
                if value != 0 {
                    return Err(TreeError::CorruptedData(
                        "ColumnDict first offset must be zero".into(),
                    ));
                }
            } else if value < prev {
                return Err(TreeError::CorruptedData(
                    "ColumnDict offsets not monotonic".into(),
                ));
            }
            prev = value;
            offsets.push(value);
        }
        if prev as usize != data_len {
            return Err(TreeError::CorruptedData(
                "ColumnDict final offset does not match data length".into(),
            ));
        }
        let data_bytes = &bytes[data_start..];
        let data_str = std::str::from_utf8(data_bytes).map_err(|e| {
            TreeError::CorruptedData(format!("ColumnDict data invalid utf8: {e}"))
        })?;
        for &offset in &offsets {
            if !data_str.is_char_boundary(offset as usize) {
                return Err(TreeError::CorruptedData(format!(
                    "ColumnDict offset {offset} is not a UTF-8 character boundary"
                )));
            }
        }
        let sorted = (flags & DICT_FLAG_SORTED) != 0;
        let dict = Self {
            sorted,
            offsets,
            data: data_bytes.to_vec(),
            unsorted_index: OnceLock::new(),
        };
        if sorted {
            for i in 1..dict.len() {
                if dict.entry_bytes(i - 1) >= dict.entry_bytes(i) {
                    return Err(TreeError::CorruptedData(
                        "ColumnDict sorted entries not strictly ascending".into(),
                    ));
                }
            }
        }
        Ok(dict)
    }

    /// Encode this dictionary into its binary representation.
    pub fn encode(&self) -> Vec<u8> {
        let entry_count = self.len();
        let mut buf = Vec::with_capacity(
            DICT_HEADER_LEN + self.offsets.len() * 4 + self.data.len(),
        );
        buf.push(COLUMN_DICT_VERSION);
        buf.push(if self.sorted { DICT_FLAG_SORTED } else { 0 });
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&(entry_count as u32).to_le_bytes());
        for &off in &self.offsets {
            buf.extend_from_slice(&off.to_le_bytes());
        }
        buf.extend_from_slice(&self.data);
        buf
    }

    /// Number of dictionary entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Whether the dictionary has no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether entries are in strictly ascending byte order.
    #[inline]
    pub fn is_sorted(&self) -> bool {
        self.sorted
    }

    /// Concatenated entry byte length (`data.len()`).
    #[inline]
    pub fn data_len(&self) -> usize {
        self.data.len()
    }

    /// Approximate in-memory footprint in bytes (used by the bounded cache).
    pub fn byte_size(&self) -> usize {
        self.offsets.len() * 4
            + self.data.len()
            + self
                .unsorted_index
                .get()
                .map_or(0, |map| map.len() * 96 + self.data.len())
    }

    /// Look up entry bytes by dense code in O(1).
    #[inline]
    pub fn get(&self, code: u32) -> Option<&[u8]> {
        let idx = code as usize;
        if idx >= self.len() {
            return None;
        }
        Some(self.entry_bytes(idx))
    }

    /// Look up a validated UTF-8 entry by dense code in O(1).
    ///
    /// Construction parses and validates every entry once, so this performs no per-call UTF-8
    /// validation.
    #[inline]
    pub fn get_str(&self, code: u32) -> Option<&str> {
        let idx = code as usize;
        if idx >= self.len() {
            return None;
        }
        let bytes = self.entry_bytes(idx);
        // SAFETY: every constructor (`parse`, `from_sorted_entries`, `append`, `from_entries`)
        // validates that the entry bytes are valid UTF-8.
        Some(unsafe { std::str::from_utf8_unchecked(bytes) })
    }

    /// Look up the code for `target`, using binary search when sorted or the hash index when
    /// unsorted.
    pub fn find_eq(&self, target: &[u8]) -> Option<u32> {
        if self.sorted {
            let n = self.len();
            let mut lo = 0usize;
            let mut hi = n;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                match self.entry_bytes(mid).cmp(target) {
                    std::cmp::Ordering::Less => lo = mid + 1,
                    std::cmp::Ordering::Greater => hi = mid,
                    std::cmp::Ordering::Equal => return Some(mid as u32),
                }
            }
            None
        } else {
            let offsets = &self.offsets;
            let data = &self.data;
            let index = self
                .unsorted_index
                .get_or_init(|| build_unsorted_index(offsets, data));
            index.get(target).copied()
        }
    }

    /// Return the contiguous code range matching `op target` for a sorted dictionary.
    /// Returns `None` when the dictionary is unsorted (callers compare decoded entries instead).
    pub fn range_bounds(&self, op: CmpOp, target: &[u8]) -> Option<Range<u32>> {
        if !self.sorted {
            return None;
        }
        let n = self.len() as u32;
        let lb = self.lower_bound(target) as u32;
        let ub = self.upper_bound(target) as u32;
        Some(match op {
            CmpOp::Lt => 0..lb,
            CmpOp::Lte => 0..ub,
            CmpOp::Gt => ub..n,
            CmpOp::Gte => lb..n,
        })
    }

    /// Append a new entry, assigning the next dense code. Clears `sorted` (and builds the
    /// equality hash index) if the new entry is not strictly greater than the previous entry.
    pub fn append(&mut self, s: &[u8]) -> Result<u32> {
        validate_utf8_entry(s)?;
        let code = self.len();
        if code >= u32::MAX as usize {
            return Err(TreeError::CorruptedData(
                "ColumnDict entry count exceeds u32".into(),
            ));
        }
        let new_data_len = self
            .data
            .len()
            .checked_add(s.len())
            .ok_or_else(|| TreeError::CorruptedData("ColumnDict data size overflow".into()))?;
        if new_data_len > u32::MAX as usize {
            return Err(TreeError::CorruptedData(
                "ColumnDict data size exceeds u32".into(),
            ));
        }
        let code = code as u32;
        let remains_sorted = if !self.sorted {
            false
        } else if code == 0 {
            true
        } else {
            let last = self.entry_bytes(self.len() - 1);
            s > last
        };
        self.push_raw(s)?;
        if !remains_sorted && self.sorted {
            self.sorted = false;
            self.unsorted_index = OnceLock::new();
        } else if !self.sorted
            && let Some(index) = self.unsorted_index.get_mut()
        {
            index.insert(s.to_vec().into_boxed_slice(), code);
        }
        Ok(code)
    }

    fn push_raw(&mut self, s: &[u8]) -> Result<()> {
        debug_assert!(std::str::from_utf8(s).is_ok());
        let new_data_len = self
            .data
            .len()
            .checked_add(s.len())
            .ok_or_else(|| TreeError::CorruptedData("ColumnDict data size overflow".into()))?;
        if new_data_len > u32::MAX as usize {
            return Err(TreeError::CorruptedData(
                "ColumnDict data size exceeds u32".into(),
            ));
        }
        self.data.extend_from_slice(s);
        self.offsets.push(new_data_len as u32);
        Ok(())
    }

    fn entry_bytes(&self, idx: usize) -> &[u8] {
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        &self.data[start..end]
    }

    fn lower_bound(&self, target: &[u8]) -> usize {
        let mut lo = 0usize;
        let mut hi = self.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.entry_bytes(mid) < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    fn upper_bound(&self, target: &[u8]) -> usize {
        let mut lo = 0usize;
        let mut hi = self.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.entry_bytes(mid) <= target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dict_roundtrip_and_sorted_lookup() {
        let dict = ColumnDict::from_sorted_entries(["alpha", "beta", "gamma"]).unwrap();
        assert_eq!(dict.len(), 3);
        assert!(dict.is_sorted());
        let bytes = dict.encode();
        let parsed = ColumnDict::parse(&bytes).unwrap();
        assert_eq!(parsed.get(0), Some(b"alpha".as_slice()));
        assert_eq!(parsed.get(1), Some(b"beta".as_slice()));
        assert_eq!(parsed.get(2), Some(b"gamma".as_slice()));
        assert_eq!(parsed.get(3), None);
        assert_eq!(parsed.find_eq(b"beta"), Some(1));
        assert_eq!(parsed.find_eq(b"delta"), None);
        assert_eq!(parsed.range_bounds(CmpOp::Lt, b"beta"), Some(0..1));
        assert_eq!(parsed.range_bounds(CmpOp::Lte, b"beta"), Some(0..2));
        assert_eq!(parsed.range_bounds(CmpOp::Gt, b"beta"), Some(2..3));
        assert_eq!(parsed.range_bounds(CmpOp::Gte, b"beta"), Some(1..3));
    }

    #[test]
    fn dict_append_clears_sorted_and_keeps_lookup() {
        let mut dict = ColumnDict::from_sorted_entries(["b", "d"]).unwrap();
        assert_eq!(dict.append(b"a").unwrap(), 2);
        assert!(!dict.is_sorted());
        assert_eq!(dict.range_bounds(CmpOp::Gt, b"a"), None);
        assert_eq!(dict.find_eq(b"b"), Some(0));
        assert_eq!(dict.find_eq(b"a"), Some(2));
        let parsed = ColumnDict::parse(&dict.encode()).unwrap();
        assert!(!parsed.is_sorted());
        assert_eq!(parsed.find_eq(b"d"), Some(1));
        assert_eq!(parsed.find_eq(b"a"), Some(2));
    }

    #[test]
    fn dict_validates_utf8_and_get_str() {
        assert!(ColumnDict::from_sorted_entries([&[0xffu8][..]]).is_err());
        let mut dict = ColumnDict::new();
        assert!(dict.append(&[0xff]).is_err());
        assert!(dict.append(b"ok").is_ok());
        assert_eq!(dict.get_str(0), Some("ok"));

        let bytes = ColumnDict::from_sorted_entries(["a", "b"]).unwrap().encode();
        let mut invalid = bytes.clone();
        let last = invalid.len() - 1;
        invalid[last] = 0xff;
        assert!(ColumnDict::parse(&invalid).is_err());
        let mut bad_boundary = ColumnDict::from_sorted_entries(["é", "éz"]).unwrap().encode();
        // Corrupt entry 1's start offset to cut inside the two-byte UTF-8 char.
        let first_offset_pos = 8 + 4;
        bad_boundary[first_offset_pos..first_offset_pos + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        assert!(ColumnDict::parse(&bad_boundary).is_err());
    }

    #[test]
    fn dict_rejects_corruption() {
        assert!(ColumnDict::parse(&[]).is_err());
        let good = ColumnDict::from_sorted_entries(["a", "b"]).unwrap().encode();
        let mut bad_version = good.clone();
        bad_version[0] = 2;
        assert!(ColumnDict::parse(&bad_version).is_err());
        let mut bad_flags = good.clone();
        bad_flags[1] = 0x80;
        assert!(ColumnDict::parse(&bad_flags).is_err());
        let mut bad_reserved = good.clone();
        bad_reserved[2] = 1;
        assert!(ColumnDict::parse(&bad_reserved).is_err());
        // Final offset beyond data (offsets len = entry_count + 1 = 3, last at 8 + 2*4).
        let mut bad_offset = good.clone();
        let last_off = 8 + 2 * 4;
        bad_offset[last_off..last_off + 4].copy_from_slice(&99u32.to_le_bytes());
        assert!(ColumnDict::parse(&bad_offset).is_err());
        // Marking unsorted with flag but bad monotonic offsets.
        let mut bad_monotonic = good.clone();
        let first_off = 8;
        bad_monotonic[first_off..first_off + 4].copy_from_slice(&2u32.to_le_bytes());
        assert!(ColumnDict::parse(&bad_monotonic).is_err());
        assert!(ColumnDict::from_sorted_entries(["a", "a"]).is_err());
    }
}
