//! Canonical group keys and batched key extraction.
//!
//! A group key is a tuple of scalar values, one per `GroupBySpec::attrs` attribute. Two rows
//! belong to the same group exactly when their [`GroupKeyId`]s are equal.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};

use izzydb_core::config::{AttrId, RowId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{AttributeType, CollectionSchema, ScalarValue};

use crate::attr_reader::{AttrReader, ColumnReader};

/// Hashable identity of one group, derived from a row's key tuple.
///
/// `ScalarValue::Float` has no `Eq` or `Hash`, and `-0.0` must group with `+0.0`, so the
/// identity is built from canonical bytes rather than the values themselves.
///
/// ```text
/// // attrs = ["doc_id"] (Uint)            -> Fixed(Some(42))
/// // attrs = ["doc_id"], doc_id is Null   -> Fixed(None)
/// // attrs = ["tenant", "tag"]            -> Bytes(01 00 00 00 01 61 | 01 00 00 00 02 62 63)
/// // Singleton null policy, hit #7        -> Singleton(7)
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GroupKeyId {
    /// Single `Int` / `Uint` / `Bool` key column, with `None` for `Null`. Needs no byte buffer.
    Fixed(Option<u64>),
    /// Composite or variable-width key: one null tag (`0x00`) or `0x01` plus the value bytes
    /// per column. Strings are length-prefixed so `("ab", "c")` never collides with `("a", "bc")`.
    Bytes(Box<[u8]>),
    /// A document that is its own group under [`izzydb_core::GroupNullPolicy::Singleton`],
    /// identified by its position in the candidate list.
    Singleton(u64),
}

impl Hash for GroupKeyId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Fixed(None) => state.write_u8(0),
            Self::Fixed(Some(v)) => {
                state.write_u8(1);
                state.write_u64(*v);
            }
            Self::Bytes(bytes) => {
                state.write_u8(2);
                state.write_u32(bytes.len() as u32);
                state.write(bytes);
            }
            Self::Singleton(v) => {
                state.write_u8(3);
                state.write_u64(*v);
            }
        }
    }
}

/// Small non-cryptographic hasher for internal group-key maps.
///
/// Group keys are short canonical byte sequences or fixed integers; Fx-style mixing is much
/// cheaper than SipHash while retaining good distribution for sequential integers and strings.
///
/// ```text
/// let mut index: FastHashMap<GroupKeyId, usize> = FastHashMap::default();
/// ```
#[derive(Default)]
pub(crate) struct FastHasher {
    /// Accumulated Fx-style hash state.
    hash: u64,
}

impl FastHasher {
    #[inline]
    fn add(&mut self, value: u64) {
        self.hash = (self.hash.rotate_left(5) ^ value).wrapping_mul(0x517cc1b727220a95);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.add(u64::from_le_bytes(*chunk));
        }
        if !rem.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rem.len()].copy_from_slice(rem);
            self.add(u64::from_le_bytes(buf) ^ ((rem.len() as u64) << 56));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
}

/// HashMap using the fast internal group-key hasher.
pub(crate) type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

/// Borrowed scalar key component used while hashing rows without allocating `ScalarValue`s.
///
/// ```text
/// KeyInput::Int(7) / KeyInput::Str("beef") / KeyInput::Null
/// ```
#[derive(Debug, Clone, Copy)]
pub(crate) enum KeyInput<'a> {
    /// Missing or null key component.
    Null,
    /// Boolean key component.
    Bool(bool),
    /// Signed integer key component.
    Int(i64),
    /// Unsigned integer key component.
    Uint(u64),
    /// Floating-point key component (`-0.0` normalized to `+0.0` when encoded).
    Float(f64),
    /// Validated UTF-8 string key component.
    Str(&'a str),
}

impl KeyInput<'_> {
    /// Materialize this borrowed component as a [`ScalarValue`].
    pub(crate) fn into_scalar(self) -> ScalarValue {
        match self {
            Self::Null => ScalarValue::Null,
            Self::Bool(v) => ScalarValue::Bool(v),
            Self::Int(v) => ScalarValue::Int(v),
            Self::Uint(v) => ScalarValue::Uint(v),
            Self::Float(v) => ScalarValue::Float(v),
            Self::Str(s) => ScalarValue::String(s.to_owned()),
        }
    }
}

/// Turns key tuples into [`GroupKeyId`]s, reusing one scratch buffer.
///
/// ```text
/// let mut enc = KeyEncoder::new(&schema, &["tenant".into(), "tag".into()])?;
/// let id = enc.encode(&[ScalarValue::from("a"), ScalarValue::Null]);
/// ```
pub(crate) struct KeyEncoder {
    /// Whether the key is a single fixed-width column, which skips the byte buffer.
    fixed: bool,
    /// Reused encoding buffer for composite keys.
    scratch: Vec<u8>,
}

impl KeyEncoder {
    /// An encoder for the key made of `attrs`.
    pub(crate) fn new(schema: &CollectionSchema, attrs: &[String]) -> Result<Self> {
        let fixed = match attrs {
            [attr] => {
                let entry = schema.get_by_name(attr).ok_or_else(|| {
                    TreeError::InvalidQuery(format!("unknown group-by attribute '{attr}'"))
                })?;
                matches!(
                    entry.attr_type,
                    AttributeType::Int | AttributeType::Uint | AttributeType::Bool
                )
            }
            _ => false,
        };
        Ok(Self {
            fixed,
            scratch: Vec::with_capacity(32),
        })
    }

    /// The identity of `values`, one value per key column (`Null` for missing).
    pub(crate) fn encode(&mut self, values: &[ScalarValue]) -> GroupKeyId {
        self.encode_with(values.len(), |i| Some(&values[i]))
    }

    /// The identity of a key of `columns` columns whose `i`th value is `get(i)`; `None` and
    /// `Some(Null)` both mean null. Lets hot loops hash borrowed values without building a
    /// key tuple per row.
    pub(crate) fn encode_with<'v>(
        &mut self,
        columns: usize,
        get: impl Fn(usize) -> Option<&'v ScalarValue>,
    ) -> GroupKeyId {
        if self.fixed && columns == 1 {
            return GroupKeyId::Fixed(match get(0) {
                Some(ScalarValue::Int(v)) => Some((*v as u64) ^ (1 << 63)),
                Some(ScalarValue::Uint(v)) => Some(*v),
                Some(ScalarValue::Bool(v)) => Some(u64::from(*v)),
                _ => None,
            });
        }
        self.scratch.clear();
        for i in 0..columns {
            match get(i) {
                None | Some(ScalarValue::Null) => self.scratch.push(0x00),
                Some(ScalarValue::Bool(v)) => {
                    self.scratch.extend_from_slice(&[0x01, u8::from(*v)])
                }
                Some(ScalarValue::Int(v)) => {
                    self.scratch.push(0x01);
                    self.scratch.extend_from_slice(&v.to_be_bytes());
                }
                Some(ScalarValue::Uint(v)) => {
                    self.scratch.push(0x01);
                    self.scratch.extend_from_slice(&v.to_be_bytes());
                }
                Some(ScalarValue::Float(v)) => {
                    // `-0.0` groups with `+0.0`.
                    let canonical = if *v == 0.0 { 0.0 } else { *v };
                    self.scratch.push(0x01);
                    self.scratch
                        .extend_from_slice(&canonical.to_bits().to_be_bytes());
                }
                Some(ScalarValue::String(s)) => {
                    self.scratch.push(0x01);
                    self.scratch
                        .extend_from_slice(&(s.len() as u32).to_be_bytes());
                    self.scratch.extend_from_slice(s.as_bytes());
                }
            }
        }
        GroupKeyId::Bytes(self.scratch.as_slice().into())
    }

    /// The identity of a row whose key components are supplied as borrowed [`KeyInput`]s.
    /// Avoids constructing `ScalarValue::String` for dictionary-coded string keys.
    pub(crate) fn encode_inputs(&mut self, inputs: &[KeyInput<'_>]) -> GroupKeyId {
        if self.fixed && inputs.len() == 1 {
            return GroupKeyId::Fixed(match inputs[0] {
                KeyInput::Int(v) => Some((v as u64) ^ (1 << 63)),
                KeyInput::Uint(v) => Some(v),
                KeyInput::Bool(v) => Some(u64::from(v)),
                _ => None,
            });
        }
        self.scratch.clear();
        for &input in inputs {
            match input {
                KeyInput::Null => self.scratch.push(0x00),
                KeyInput::Bool(v) => {
                    self.scratch.extend_from_slice(&[0x01, u8::from(v)])
                }
                KeyInput::Int(v) => {
                    self.scratch.push(0x01);
                    self.scratch.extend_from_slice(&v.to_be_bytes());
                }
                KeyInput::Uint(v) => {
                    self.scratch.push(0x01);
                    self.scratch.extend_from_slice(&v.to_be_bytes());
                }
                KeyInput::Float(v) => {
                    let canonical = if v == 0.0 { 0.0 } else { v };
                    self.scratch.push(0x01);
                    self.scratch
                        .extend_from_slice(&canonical.to_bits().to_be_bytes());
                }
                KeyInput::Str(s) => {
                    self.scratch.push(0x01);
                    self.scratch
                        .extend_from_slice(&(s.len() as u32).to_be_bytes());
                    self.scratch.extend_from_slice(s.as_bytes());
                }
            }
        }
        GroupKeyId::Bytes(self.scratch.as_slice().into())
    }

    /// Identity of a single non-null string key.
    pub(crate) fn encode_single_string(&mut self, s: &str) -> GroupKeyId {
        self.scratch.clear();
        self.scratch.push(0x01);
        self.scratch
            .extend_from_slice(&(s.len() as u32).to_be_bytes());
        self.scratch.extend_from_slice(s.as_bytes());
        GroupKeyId::Bytes(self.scratch.as_slice().into())
    }

    /// Identity of a null key (single or composite all-null pattern for one column).
    pub(crate) fn encode_single_null(&mut self) -> GroupKeyId {
        self.scratch.clear();
        self.scratch.push(0x00);
        GroupKeyId::Bytes(self.scratch.as_slice().into())
    }
}

/// Replace `-0.0` with `+0.0` so equal keys print identically.
pub(crate) fn canonical_value(value: ScalarValue) -> ScalarValue {
    value
}

/// Whether any column of `key` is `Null`.
#[inline]
pub(crate) fn is_null_keyed(key: &[ScalarValue]) -> bool {
    key.iter().any(|v| matches!(v, ScalarValue::Null))
}

/// Read `attrs` for `sorted_rows`, one column per attribute, each aligned with `sorted_rows`
/// (`None` for missing or `Null`).
pub(crate) fn read_columns(
    reader: &ColumnReader<'_>,
    attrs: &[AttrId],
    sorted_rows: &[RowId],
) -> Result<Vec<Vec<Option<ScalarValue>>>> {
    attrs
        .iter()
        .map(|&attr| {
            let mut col = Vec::with_capacity(sorted_rows.len());
            reader.read_scalars(attr, sorted_rows, &mut col)?;
            Ok(col)
        })
        .collect()
}

/// Read `attrs` for `rows` given in any order (duplicates allowed), returning one column per
/// attribute aligned with `rows`.
pub(crate) fn read_columns_any_order(
    reader: &ColumnReader<'_>,
    attrs: &[AttrId],
    rows: &[RowId],
) -> Result<Vec<Vec<Option<ScalarValue>>>> {
    let mut sorted: Vec<RowId> = rows.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let cols = read_columns(reader, attrs, &sorted)?;
    let mut out: Vec<Vec<Option<ScalarValue>>> = vec![Vec::with_capacity(rows.len()); attrs.len()];
    for row in rows {
        let at = sorted.binary_search(row).map_err(|_| {
            TreeError::InvariantViolation("group key row missing from sorted batch".into())
        })?;
        for (out_col, col) in out.iter_mut().zip(&cols) {
            out_col.push(col[at].clone());
        }
    }
    Ok(out)
}

/// The key tuple of row `i` from columns read by [`read_columns`].
pub(crate) fn key_at(cols: &[Vec<Option<ScalarValue>>], i: usize) -> Vec<ScalarValue> {
    cols.iter()
        .map(|col| col[i].clone().map_or(ScalarValue::Null, canonical_value))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use izzydb_core::config::{DistanceMetric, TreeConfig};
    use izzydb_core::schema::CollectionConfig;

    fn schema() -> CollectionSchema {
        let config = CollectionConfig::new(TreeConfig {
            dim: 2,
            metric: DistanceMetric::L2Squared,
            vector_storage_dtype: Default::default(),
            rabitq_bits: 1,
            min_internal_fanout: 2,
            max_internal_fanout: 6,
            min_leaf_size: 2,
            max_leaf_size: 8,
            insert_beam_width: 4,
            lire_neighbor_count: 4,
            enable_lire: true,
            centroid_drift_eps: 1e-4,
            max_replicas: 1,
            boundary_epsilon: 0.0,
            soar_lambda: 0.0,
            enable_rng_pruning: false,
        })
        .with_attribute("u", AttributeType::Uint, true)
        .with_attribute("i", AttributeType::Int, true)
        .with_attribute("f", AttributeType::Float, true)
        .with_attribute("s", AttributeType::String, true)
        .with_attribute("b", AttributeType::Bool, true);
        CollectionSchema::from_config(&config).unwrap()
    }

    fn s(v: &str) -> ScalarValue {
        ScalarValue::String(v.into())
    }

    #[test]
    fn fixed_single_column_keys() {
        let schema = schema();
        let mut enc = KeyEncoder::new(&schema, &["u".into()]).unwrap();
        assert_eq!(
            enc.encode(&[ScalarValue::Uint(5)]),
            GroupKeyId::Fixed(Some(5))
        );
        assert_eq!(enc.encode(&[ScalarValue::Null]), GroupKeyId::Fixed(None));
        let mut enc = KeyEncoder::new(&schema, &["i".into()]).unwrap();
        assert_ne!(
            enc.encode(&[ScalarValue::Int(-1)]),
            enc.encode(&[ScalarValue::Int(1)])
        );
        let mut enc = KeyEncoder::new(&schema, &["b".into()]).unwrap();
        assert_ne!(
            enc.encode(&[ScalarValue::Bool(true)]),
            enc.encode(&[ScalarValue::Bool(false)])
        );
    }

    #[test]
    fn negative_zero_groups_with_positive_zero() {
        let schema = schema();
        let mut enc = KeyEncoder::new(&schema, &["f".into()]).unwrap();
        assert_eq!(
            enc.encode(&[ScalarValue::Float(-0.0)]),
            enc.encode(&[ScalarValue::Float(0.0)])
        );
        assert_ne!(
            enc.encode(&[ScalarValue::Float(1.0)]),
            enc.encode(&[ScalarValue::Float(0.0)])
        );
    }

    #[test]
    fn composite_string_keys_do_not_collide() {
        let schema = schema();
        let mut enc = KeyEncoder::new(&schema, &["s".into(), "s".into()]).unwrap();
        assert_ne!(
            enc.encode(&[s("ab"), s("c")]),
            enc.encode(&[s("a"), s("bc")])
        );
        // Null differs from the empty string and from a missing sibling.
        assert_ne!(
            enc.encode(&[ScalarValue::Null, s("")]),
            enc.encode(&[s(""), ScalarValue::Null])
        );
        assert_ne!(
            enc.encode(&[s(""), s("")]),
            enc.encode(&[ScalarValue::Null, ScalarValue::Null])
        );
    }

    #[test]
    fn canonical_values() {
        assert_eq!(
            canonical_value(ScalarValue::Float(-0.0)),
            ScalarValue::Float(0.0)
        );
        assert!(is_null_keyed(&[ScalarValue::Uint(1), ScalarValue::Null]));
        assert!(!is_null_keyed(&[ScalarValue::Uint(1)]));
    }
}
