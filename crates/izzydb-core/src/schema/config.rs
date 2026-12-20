//! Column storage mode and attribute/collection configuration.

use crate::config::{AttrId, SegmentConfig, TreeConfig};
use crate::error::{Result, TreeError};
use std::collections::HashSet;

use super::*;

/// Configuration for a single attribute column in a collection.
#[derive(Debug, Clone, PartialEq)]
pub struct AttributeConfig {
    pub name: String,
    pub attr_type: AttributeType,
    pub filterable: bool,
    pub full_text_search: Option<FullTextSearchConfig>,
    /// Opt non-filterable inline strings / string arrays into sealed-segment `cf_columns`.
    pub column: bool,
    /// Opt a `String` attribute into chunk-scoped dictionary encoding in `cf_columns`.
    pub dictionary: bool,
    /// Opt a `String` attribute into chunk-scoped FSST compression in `cf_columns`.
    pub fsst: bool,
}

impl AttributeConfig {
    /// Create a filterable inline attribute definition.
    pub fn new(name: impl Into<String>, attr_type: AttributeType) -> Self {
        Self {
            name: name.into(),
            attr_type,
            filterable: true,
            full_text_search: None,
            column: false,
            dictionary: false,
            fsst: false,
        }
    }

    /// Set whether this attribute is indexed for filtering.
    pub fn filterable(mut self, filterable: bool) -> Self {
        self.filterable = filterable;
        self
    }

    /// Enable full-text search indexing and BM25 scoring on this attribute.
    pub fn full_text_search(mut self, config: FullTextSearchConfig) -> Self {
        self.full_text_search = Some(config);
        self
    }

    /// Opt an inline attribute into sealed-segment columnar storage (`cf_columns`).
    pub fn with_column(mut self, column: bool) -> Self {
        self.column = column;
        self
    }

    /// Enable opt-in chunk-scoped dictionary encoding for a `String` attribute in `cf_columns`.
    pub fn with_dictionary(mut self, dictionary: bool) -> Self {
        self.dictionary = dictionary;
        self
    }

    /// Enable opt-in chunk-scoped FSST compression for a `String` attribute in `cf_columns`.
    pub fn with_fsst(mut self, fsst: bool) -> Self {
        self.fsst = fsst;
        self
    }
}

/// Top-level configuration for opening or creating a [`Collection`](crate::Collection) (in `izzydb`).
///
/// Controls vector tree geometry, segment sealing thresholds, attribute/FTS schema, RocksDB I/O
/// mode, and FTS query concurrency.
///
/// ```text
/// let cfg = CollectionConfig::without_vectors()
///     .with_fts_attribute("body", AttributeType::String, false, FullTextSearchConfig::default())
///     .with_fts_parallel_segments(4);
/// ```
#[derive(Debug, Clone)]
pub struct CollectionConfig {
    /// Optional RaBitQ vector clustering tree configuration (`None` for vectorless collections).
    pub vector: Option<TreeConfig>,
    /// Segment sealing and column transposition lifecycle settings.
    pub segment: SegmentConfig,
    /// Schema definitions for indexed, filterable, column, and full-text attributes.
    pub attributes: Vec<AttributeConfig>,
    /// Bypass the OS page cache using `O_DIRECT` for RocksDB SST reads and flush/compaction I/O.
    pub direct_io: bool,
    /// Maximum number of segment shards executed in parallel during FTS MAXSCORE queries
    /// (`None` uses all Rayon threads; `Some(1)` runs single-threaded across all segments).
    pub fts_parallel_segments: Option<usize>,
    /// Shared RocksDB block cache capacity in bytes (`None` uses the 128 MiB default).
    ///
    /// ```text
    /// let cfg = CollectionConfig::new(tree).with_block_cache_bytes(512 * 1024 * 1024);
    /// ```
    pub block_cache_bytes: Option<usize>,
    /// Build per-segment bit-sliced indexes for ordered numeric filterable attributes
    /// (opt-in; default `false` after the Phase 6 measurement showed no win for uniform `f64`).
    pub bit_sliced_index: bool,
}

impl CollectionConfig {
    pub fn new(tree: TreeConfig) -> Self {
        Self {
            vector: Some(tree),
            segment: SegmentConfig::default(),
            attributes: Vec::new(),
            direct_io: false,
            fts_parallel_segments: None,
            block_cache_bytes: None,
            bit_sliced_index: false,
        }
    }

    pub fn without_vectors() -> Self {
        Self {
            vector: None,
            segment: SegmentConfig::default(),
            attributes: Vec::new(),
            direct_io: false,
            fts_parallel_segments: None,
            block_cache_bytes: None,
            bit_sliced_index: false,
        }
    }

    /// Set the shared RocksDB block cache capacity in bytes.
    pub fn with_block_cache_bytes(mut self, bytes: usize) -> Self {
        self.block_cache_bytes = Some(bytes);
        self
    }

    pub fn with_direct_io(mut self, direct_io: bool) -> Self {
        self.direct_io = direct_io;
        self
    }

    /// Enable or disable per-segment bit-sliced indexes for ordered numeric range filters.
    pub fn with_bit_sliced_index(mut self, enabled: bool) -> Self {
        self.bit_sliced_index = enabled;
        self
    }

    /// Cap the number of segment shards executed in parallel for FTS MAXSCORE queries.
    ///
    /// Pass `1` to force single-threaded MAXSCORE across all segments.
    pub fn with_fts_parallel_segments(mut self, parallel_segments: usize) -> Self {
        self.fts_parallel_segments = Some(parallel_segments);
        self
    }

    pub fn with_seal_rows(mut self, seal_rows: u32) -> Self {
        self.segment.seal_rows = seal_rows;
        self
    }

    pub fn with_segment_config(mut self, segment: SegmentConfig) -> Self {
        self.segment = segment;
        self
    }

    pub fn with_attribute(
        mut self,
        name: impl Into<String>,
        attr_type: AttributeType,
        filterable: bool,
    ) -> Self {
        self.attributes.push(AttributeConfig {
            name: name.into(),
            attr_type,
            filterable,
            full_text_search: None,
            column: false,
            dictionary: false,
            fsst: false,
        });
        self
    }

    pub fn with_column_attribute(
        mut self,
        name: impl Into<String>,
        attr_type: AttributeType,
        filterable: bool,
        column: bool,
    ) -> Self {
        self.attributes.push(AttributeConfig {
            name: name.into(),
            attr_type,
            filterable,
            full_text_search: None,
            column,
            dictionary: false,
            fsst: false,
        });
        self
    }


    pub fn with_attribute_config(mut self, attr: AttributeConfig) -> Self {
        self.attributes.push(attr);
        self
    }

    pub fn with_fts_attribute(
        mut self,
        name: impl Into<String>,
        attr_type: AttributeType,
        filterable: bool,
        fts: FullTextSearchConfig,
    ) -> Self {
        self.attributes.push(AttributeConfig {
            name: name.into(),
            attr_type,
            filterable,
            full_text_search: Some(fts),
            column: false,
            dictionary: false,
            fsst: false,
        });
        self
    }

    pub fn validate(&self) -> Result<()> {
        if let Some(ref tree) = self.vector {
            tree.validate()?;
        }
        self.segment.validate()?;
        if self.fts_parallel_segments == Some(0) {
            return Err(TreeError::InvalidConfig(
                "fts_parallel_segments must be >= 1".into(),
            ));
        }
        if self.block_cache_bytes == Some(0) {
            return Err(TreeError::InvalidConfig(
                "block_cache_bytes must be >= 1".into(),
            ));
        }
        let mut seen = HashSet::with_capacity(self.attributes.len());
        for attr in &self.attributes {
            if attr.name.is_empty() {
                return Err(TreeError::InvalidSchema(
                    "attribute name cannot be empty".into(),
                ));
            }
            if !seen.insert(attr.name.as_str()) {
                return Err(TreeError::InvalidSchema(format!(
                    "duplicate attribute name '{}'",
                    attr.name
                )));
            }
            if attr.dictionary && attr.attr_type != AttributeType::String {
                return Err(TreeError::InvalidSchema(format!(
                    "attribute '{}' enables dictionary encoding but is not a String attribute",
                    attr.name
                )));
            }
            if attr.fsst && attr.attr_type != AttributeType::String {
                return Err(TreeError::InvalidSchema(format!(
                    "attribute '{}' enables FSST compression but is not a String attribute",
                    attr.name
                )));
            }
            if let Some(fts) = &attr.full_text_search {
                fts.validate(&attr.name, attr.attr_type)?;
            }
        }
        if self.attributes.len() > AttrId::MAX as usize {
            return Err(TreeError::InvalidSchema(
                "too many attributes for u16 AttrId".into(),
            ));
        }
        Ok(())
    }
}
