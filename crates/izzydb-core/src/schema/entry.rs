//! Schema entries and the collection schema.

use std::collections::HashMap;
use crate::config::AttrId;
use crate::error::{Result, TreeError};

use super::*;

/// Persisted schema entry mapping attribute name <-> compact `AttrId`.
#[derive(Debug, Clone, PartialEq)]
pub struct SchemaEntry {
    pub id: AttrId,
    pub name: String,
    pub attr_type: AttributeType,
    pub filterable: bool,
    pub full_text_search: Option<FullTextSearchConfig>,
    pub column: bool,
    pub dictionary: bool,
    pub fsst: bool,
}

impl SchemaEntry {
    /// Returns `true` if this attribute is transposed into `ColumnBlock`s (`cf_columns`)
    /// for sealed segments.
    #[inline]
    pub fn is_columnar(&self) -> bool {
        self.filterable
            || self.column
            || self.dictionary
            || self.fsst
            || matches!(
                self.attr_type,
                AttributeType::Bool
                    | AttributeType::Int
                    | AttributeType::Uint
                    | AttributeType::Float
            )
    }
}

/// Persistent collection schema registry mapping attribute names to monotonic `AttrId`s.
#[derive(Debug, Clone, PartialEq)]
pub struct CollectionSchema {
    pub(super) has_vectors: bool,
    pub(super) entries: Vec<SchemaEntry>,
    pub(super) by_name: HashMap<String, usize>,
    pub(super) by_id: HashMap<AttrId, usize>,
    pub(super) next_attr_id: AttrId,
}

impl CollectionSchema {
    /// Build a fresh schema from `CollectionConfig`.
    pub fn from_config(config: &CollectionConfig) -> Result<Self> {
        config.validate()?;
        let mut schema = Self {
            has_vectors: config.vector.is_some(),
            entries: Vec::with_capacity(config.attributes.len()),
            by_name: HashMap::with_capacity(config.attributes.len()),
            by_id: HashMap::with_capacity(config.attributes.len()),
            next_attr_id: 0,
        };
        for attr in &config.attributes {
            schema.register(attr)?;
        }
        Ok(schema)
    }

    pub fn has_vectors(&self) -> bool {
        self.has_vectors
    }

    pub(super) fn register(&mut self, attr: &AttributeConfig) -> Result<AttrId> {
        let id = self.next_attr_id;
        self.next_attr_id = self
            .next_attr_id
            .checked_add(1)
            .ok_or_else(|| TreeError::InvalidSchema("AttrId space exhausted".into()))?;
        let idx = self.entries.len();
        self.entries.push(SchemaEntry {
            id,
            name: attr.name.clone(),
            attr_type: attr.attr_type,
            filterable: attr.filterable,
            full_text_search: attr.full_text_search.clone(),
            column: attr.column,
            dictionary: attr.dictionary,
            fsst: attr.fsst,
        });
        self.by_name.insert(attr.name.clone(), idx);
        self.by_id.insert(id, idx);
        Ok(id)
    }

    /// Reconcile a reopened schema against `config`, checking existing column types/flags
    /// and registering any newly declared attributes. Returns `true` if new attributes were added.
    pub fn reconcile(&mut self, config: &CollectionConfig) -> Result<bool> {
        config.validate()?;
        let cfg_has_vectors = config.vector.is_some();
        if self.has_vectors != cfg_has_vectors {
            return Err(TreeError::ConfigMismatch {
                field: "has_vectors",
                expected: self.has_vectors.to_string(),
                actual: cfg_has_vectors.to_string(),
            });
        }
        let mut changed = false;
        for attr in &config.attributes {
            if let Some(existing) = self.get_by_name(&attr.name) {
                if existing.attr_type != attr.attr_type {
                    return Err(TreeError::ConfigMismatch {
                        field: "attribute_type",
                        expected: format!("{}:{:?}", existing.name, existing.attr_type),
                        actual: format!("{}:{:?}", attr.name, attr.attr_type),
                    });
                }
                if existing.filterable != attr.filterable {
                    return Err(TreeError::ConfigMismatch {
                        field: "attribute_filterable",
                        expected: format!("{}:{}", existing.name, existing.filterable),
                        actual: format!("{}:{}", attr.name, attr.filterable),
                    });
                }
                if existing.column != attr.column {
                    return Err(TreeError::ConfigMismatch {
                        field: "attribute_column",
                        expected: format!("{}:{}", existing.name, existing.column),
                        actual: format!("{}:{}", attr.name, attr.column),
                    });
                }
                if existing.dictionary != attr.dictionary {
                    return Err(TreeError::ConfigMismatch {
                        field: "attribute_dictionary",
                        expected: format!("{}:{}", existing.name, existing.dictionary),
                        actual: format!("{}:{}", attr.name, attr.dictionary),
                    });
                }
                if existing.fsst != attr.fsst {
                    return Err(TreeError::ConfigMismatch {
                        field: "attribute_fsst",
                        expected: format!("{}:{}", existing.name, existing.fsst),
                        actual: format!("{}:{}", attr.name, attr.fsst),
                    });
                }
                if existing.full_text_search != attr.full_text_search {
                    return Err(TreeError::ConfigMismatch {
                        field: "attribute_full_text_search",
                        expected: format!("{}:{:?}", existing.name, existing.full_text_search),
                        actual: format!("{}:{:?}", attr.name, attr.full_text_search),
                    });
                }
            } else {
                self.register(attr)?;
                changed = true;
            }
        }
        Ok(changed)
    }

    pub fn get_by_name(&self, name: &str) -> Option<&SchemaEntry> {
        self.by_name.get(name).map(|&idx| &self.entries[idx])
    }

    pub fn get_by_id(&self, id: AttrId) -> Option<&SchemaEntry> {
        self.by_id.get(&id).map(|&idx| &self.entries[idx])
    }

    pub fn entries(&self) -> &[SchemaEntry] {
        &self.entries
    }

    /// Whether any attribute in this schema has full-text search enabled.
    pub fn has_fts(&self) -> bool {
        self.entries.iter().any(|e| e.full_text_search.is_some())
    }

    /// Iterate over all schema entries with full-text search enabled.
    pub fn fts_entries(&self) -> impl Iterator<Item = &SchemaEntry> {
        self.entries
            .iter()
            .filter(|e| e.full_text_search.is_some())
    }

    /// Validate document attributes against this schema.
    pub fn validate_attributes(&self, attrs: &Attributes) -> Result<()> {
        for (name, val) in attrs {
            let entry = self.get_by_name(name).ok_or_else(|| TreeError::InvalidAttribute {
                name: name.clone(),
                reason: "attribute is not declared in collection schema".into(),
            })?;
            match (val, entry.attr_type) {
                (AttributeValue::Null, _) => {}
                (AttributeValue::Bool(_), AttributeType::Bool) => {}
                (AttributeValue::Int(_), AttributeType::Int) => {}
                (AttributeValue::Uint(_), AttributeType::Uint) => {}
                (AttributeValue::Float(v), AttributeType::Float) => {
                    if v.is_nan() {
                        return Err(TreeError::InvalidAttribute {
                            name: name.clone(),
                            reason: "NaN float attribute values are not allowed".into(),
                        });
                    }
                }
                (AttributeValue::String(_), AttributeType::String) => {}
                (AttributeValue::StringArray(items), AttributeType::StringArray) => {
                    if let Some(fts) = &entry.full_text_search
                        && fts.tokenizer == Tokenizer::PreTokenizedArray
                    {
                        for tok in items {
                            if tok.is_empty() {
                                return Err(TreeError::InvalidAttribute {
                                    name: name.clone(),
                                    reason: "PreTokenizedArray tokens cannot be empty".into(),
                                });
                            }
                            if tok.chars().count() > fts.max_token_length {
                                return Err(TreeError::InvalidAttribute {
                                    name: name.clone(),
                                    reason: format!(
                                        "PreTokenizedArray token length exceeds max_token_length ({})",
                                        fts.max_token_length
                                    ),
                                });
                            }
                        }
                    }
                }
                (AttributeValue::IntArray(_), AttributeType::IntArray) => {}
                (AttributeValue::UintArray(_), AttributeType::UintArray) => {}
                _ => {
                    return Err(TreeError::InvalidAttribute {
                        name: name.clone(),
                        reason: format!(
                            "value does not match declared type {:?}",
                            entry.attr_type
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Encode schema for persistence in `default[\x01schema]` (version 7).
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.push(7u8); // version
        buf.push(u8::from(self.has_vectors));
        buf.extend_from_slice(&self.next_attr_id.to_le_bytes());
        buf.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for entry in &self.entries {
            buf.extend_from_slice(&entry.id.to_le_bytes());
            buf.push(entry.attr_type.as_u8());
            buf.push(
                u8::from(entry.filterable)
                    | (u8::from(entry.column) << 1)
                    | (u8::from(entry.dictionary) << 2)
                    | (u8::from(entry.fsst) << 3),
            );
            match &entry.full_text_search {
                Some(fts) => {
                    buf.push(1);
                    fts.encode(&mut buf);
                }
                None => buf.push(0),
            }
            let name_bytes = entry.name.as_bytes();
            buf.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
            buf.extend_from_slice(name_bytes);
        }
        buf
    }

    /// Decode schema from `default[\x01schema]` (versions 5, 6, and 7; v5 decodes
    /// `dictionary = false, fsst = false`, v6 decodes `fsst = false`).
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(TreeError::CorruptedData(
                "CollectionSchema payload too short".into(),
            ));
        }
        let version = bytes[0];
        if version != 5 && version != 6 && version != 7 {
            return Err(TreeError::CorruptedData(format!(
                "unsupported CollectionSchema version: {version}"
            )));
        }
        let has_vectors = decode_bool_byte(bytes[1], "schema has_vectors")?;
        let next_attr_id = u16::from_le_bytes(bytes[2..4].try_into().unwrap());
        let count = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let mut off = 8;

        let mut entries = Vec::with_capacity(count);
        let mut by_name = HashMap::with_capacity(count);
        let mut by_id = HashMap::with_capacity(count);

        for idx in 0..count {
            if off + 5 > bytes.len() {
                return Err(TreeError::CorruptedData(
                    "CollectionSchema entry header truncated".into(),
                ));
            }
            let id = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap());
            let attr_type = AttributeType::from_u8(bytes[off + 2])?;
            let flag_byte = bytes[off + 3];
            let max_flag = match version {
                5 => 3,
                6 => 7,
                _ => 15,
            };
            if flag_byte > max_flag {
                return Err(TreeError::CorruptedData(format!(
                    "invalid schema attribute flags: {flag_byte}"
                )));
            }
            let filterable = (flag_byte & 1) != 0;
            let column = (flag_byte & 2) != 0;
            let dictionary = version >= 6 && (flag_byte & 4) != 0;
            let fsst = version >= 7 && (flag_byte & 8) != 0;
            if dictionary && attr_type != AttributeType::String {
                return Err(TreeError::CorruptedData(format!(
                    "dictionary flag set on non-String attribute type {:?}",
                    attr_type
                )));
            }
            if fsst && attr_type != AttributeType::String {
                return Err(TreeError::CorruptedData(format!(
                    "fsst flag set on non-String attribute type {:?}",
                    attr_type
                )));
            }
            let has_fts = decode_bool_byte(bytes[off + 4], "schema has_fts")?;
            off += 5;

            let full_text_search = if has_fts {
                let fts = FullTextSearchConfig::decode(bytes, &mut off)?;
                Some(fts)
            } else {
                None
            };

            if off + 4 > bytes.len() {
                return Err(TreeError::CorruptedData(
                    "CollectionSchema entry name_len truncated".into(),
                ));
            }
            let name_len = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            if off + name_len > bytes.len() {
                return Err(TreeError::CorruptedData(
                    "CollectionSchema entry name truncated".into(),
                ));
            }
            let name = std::str::from_utf8(&bytes[off..off + name_len])
                .map_err(|e| TreeError::CorruptedData(format!("invalid utf8 in schema: {e}")))?
                .to_owned();
            off += name_len;

            if by_name.contains_key(&name) || by_id.contains_key(&id) {
                return Err(TreeError::CorruptedData(
                    "duplicate entry in CollectionSchema".into(),
                ));
            }
            by_name.insert(name.clone(), idx);
            by_id.insert(id, idx);
            entries.push(SchemaEntry {
                id,
                name,
                attr_type,
                filterable,
                full_text_search,
                column,
                dictionary,
                fsst,
            });
        }
        if off != bytes.len() {
            return Err(TreeError::CorruptedData(
                "trailing bytes in CollectionSchema".into(),
            ));
        }

        Ok(Self {
            has_vectors,
            entries,
            by_name,
            by_id,
            next_attr_id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_v6_roundtrip_and_v5_decode() {
        let cfg = CollectionConfig::without_vectors().with_attribute_config(
            AttributeConfig::new("cat", AttributeType::String)
                .filterable(true)
                .with_dictionary(true)
                .with_fsst(true),
        );
        let schema = CollectionSchema::from_config(&cfg).unwrap();
        let bytes = schema.encode();
        assert_eq!(bytes[0], 7);
        let decoded = CollectionSchema::decode(&bytes).unwrap();
        assert_eq!(decoded, schema);
        assert!(decoded.get_by_name("cat").unwrap().dictionary);
        assert!(decoded.get_by_name("cat").unwrap().fsst);
        assert!(decoded.get_by_name("cat").unwrap().is_columnar());

        // Hand-build a version-5 schema payload (no dictionary bit).
        let mut v5 = Vec::new();
        v5.push(5u8);
        v5.push(0u8);
        v5.extend_from_slice(&1u16.to_le_bytes());
        v5.extend_from_slice(&1u32.to_le_bytes());
        v5.extend_from_slice(&0u16.to_le_bytes());
        v5.push(AttributeType::String.as_u8());
        v5.push(0b11);
        v5.push(0);
        v5.extend_from_slice(&3u32.to_le_bytes());
        v5.extend_from_slice(b"cat");
        let decoded_v5 = CollectionSchema::decode(&v5).unwrap();
        let entry = decoded_v5.get_by_name("cat").unwrap();
        assert!(entry.filterable && entry.column);
        assert!(!entry.dictionary);
        assert!(!entry.fsst);

        // Hand-build a version-6 schema payload (dictionary bit, no fsst bit).
        let mut v6 = Vec::new();
        v6.push(6u8);
        v6.push(0u8);
        v6.extend_from_slice(&1u16.to_le_bytes());
        v6.extend_from_slice(&1u32.to_le_bytes());
        v6.extend_from_slice(&0u16.to_le_bytes());
        v6.push(AttributeType::String.as_u8());
        v6.push(0b101);
        v6.push(0);
        v6.extend_from_slice(&3u32.to_le_bytes());
        v6.extend_from_slice(b"cat");
        let decoded_v6 = CollectionSchema::decode(&v6).unwrap();
        let entry6 = decoded_v6.get_by_name("cat").unwrap();
        assert!(entry6.dictionary);
        assert!(!entry6.fsst);
    }

    #[test]
    fn dictionary_validation_and_reconcile() {
        let bad = CollectionConfig::without_vectors().with_attribute_config(
            AttributeConfig::new("n", AttributeType::Int).with_dictionary(true),
        );
        assert!(matches!(bad.validate(), Err(TreeError::InvalidSchema(_))));

        let with_dict = CollectionConfig::without_vectors().with_attribute_config(
            AttributeConfig::new("cat", AttributeType::String).with_dictionary(true),
        );
        let mut schema = CollectionSchema::from_config(&with_dict).unwrap();
        let without_dict = CollectionConfig::without_vectors()
            .with_attribute_config(AttributeConfig::new("cat", AttributeType::String));
        assert!(matches!(
            schema.reconcile(&without_dict),
            Err(TreeError::ConfigMismatch { field: "attribute_dictionary", .. })
        ));

        let bad_fsst = CollectionConfig::without_vectors().with_attribute_config(
            AttributeConfig::new("n", AttributeType::Int).with_fsst(true),
        );
        assert!(matches!(bad_fsst.validate(), Err(TreeError::InvalidSchema(_))));
        let with_fsst = CollectionConfig::without_vectors().with_attribute_config(
            AttributeConfig::new("cat", AttributeType::String).with_fsst(true),
        );
        let mut schema2 = CollectionSchema::from_config(&with_fsst).unwrap();
        let without_fsst = CollectionConfig::without_vectors()
            .with_attribute_config(AttributeConfig::new("cat", AttributeType::String));
        assert!(matches!(
            schema2.reconcile(&without_fsst),
            Err(TreeError::ConfigMismatch { field: "attribute_fsst", .. })
        ));
        let _ = &mut schema2;
    }
}
