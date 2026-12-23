//! Rust side of the BIGANN benchmark adapter for IzzyDB.
//!
//! Commands:
//!   * `build`  converts a BIGANN `.fbin`/`.u8bin` file into a Parquet file and
//!     bulk-imports it into an IzzyDB collection, or bulk-imports an
//!     existing Parquet file directly (`--parquet`).
//!   * `serve`  keeps a collection open and answers batched k-NN queries over
//!     stdin/stdout using a small binary protocol.
//!   * `build-graph` builds and persists the centroid-graph sidecar.
//!   * `bench` runs warmup + repeated query sweeps and reports recall/latency JSON.
//!   * `shard-parquet` extracts one deterministic `splitmix64(id) % num_shards`
//!     shard of a Parquet dataset, preserving original `id`s.
//!   * `compute-gt` computes exact L2-squared top-k ground truth for a shard
//!     (with optional parent-GT cross-check).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use arrow_array::builder::{FixedSizeListBuilder, Float32Builder, UInt64Builder};
use arrow_array::{
    Array, FixedSizeListArray, Float32Array, Float64Array, Int32Array, Int64Array, LargeListArray,
    ListArray, RecordBatch, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use izzydb::config::{DistanceMetric, VectorStorageDtype};
use izzydb::{AnnSearchProfile, Collection, CollectionConfig, SearchOptions, TreeConfig};
use izzydb_bulk::{BulkImportConfig, bulk_import};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
enum DType {
    F32,
    U8,
}

impl DType {
    fn elem_size(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::U8 => 1,
        }
    }
}

fn usage() -> ! {
    eprintln!(
        "usage:\n  izzydb_runner build --db DIR (--input FILE | --parquet FILE) --dim D --dtype f32|u8 --metric l2|cosine|dot [--vector-storage-dtype f32|f16] [--rabitq-bits 1|2] [options]\n  izzydb_runner serve --db DIR --dim D --metric l2|cosine|dot [--vector-storage-dtype f32|f16] [--rabitq-bits 1|2] [options]\n  izzydb_runner build-graph --db DIR --dim D --metric l2|cosine|dot [--vector-storage-dtype f32|f16] [--rabitq-bits 1|2] [--block-cache-mb N]\n  izzydb_runner shard-parquet --input FILE --output FILE --dim D --num-shards N --shard S\n  izzydb_runner compute-gt --parquet FILE --queries FILE --output FILE --dim D --k N [--parent-gt FILE --num-shards N --shard S]\n  izzydb_runner bench --db DIR --dim D --metric l2|cosine|dot --queries FILE --gt FILE [--vector-storage-dtype f32|f16] [--rabitq-bits 1|2] [--parent-gt FILE --num-shards N --shard S] [--k N --nprobe N --beam-width N --rerank N --routing-probe-expand F --centroid-beam-scale F --max-extra N --centroid-prune-eps F --adaptive-probing B --centroid-graph B --block-cache-mb N --direct-io B --warmup N --reps N --concurrency N --max-queries N --profile-stages B --json-out FILE]"
    );
    std::process::exit(2);
}

fn parse_metric(s: &str) -> DistanceMetric {
    match s {
        "l2" | "euclidean" | "L2Squared" => DistanceMetric::L2Squared,
        "cosine" | "angular" | "Cosine" => DistanceMetric::Cosine,
        "dot" | "ip" | "DotProduct" => DistanceMetric::DotProduct,
        other => {
            eprintln!("unknown metric: {other}");
            std::process::exit(2);
        }
    }
}

fn parse_dtype(s: &str) -> DType {
    match s {
        "f32" | "float32" => DType::F32,
        "u8" | "uint8" => DType::U8,
        other => {
            eprintln!("unknown dtype: {other}");
            std::process::exit(2);
        }
    }
}

fn parse_vector_storage_dtype(s: &str) -> VectorStorageDtype {
    match s {
        "f32" | "float32" => VectorStorageDtype::F32,
        "f16" | "float16" => VectorStorageDtype::F16,
        other => {
            eprintln!("unknown vector storage dtype: {other}");
            std::process::exit(2);
        }
    }
}

struct Cli {
    command: String,
    db: PathBuf,
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    parquet: Option<PathBuf>,
    parent_gt: Option<PathBuf>,
    num_shards: Option<u64>,
    shard: Option<u64>,
    dim: usize,
    dtype: DType,
    metric: DistanceMetric,
    fill_factor: f32,
    train_sample: usize,
    memory_mb: usize,
    threads: usize,
    max_leaf_size: Option<usize>,
    min_leaf_size: Option<usize>,
    enable_lire: Option<bool>,
    large_scale: bool,
    max_replicas: Option<u8>,
    boundary_epsilon: Option<f32>,
    soar_lambda: Option<f32>,
    enable_rng_pruning: Option<bool>,
    centroid_graph: bool,
    block_cache_mb: Option<usize>,
    direct_io: bool,
    vector_storage_dtype: VectorStorageDtype,
    rabitq_bits: u8,
    queries: Option<PathBuf>,
    gt: Option<PathBuf>,
    k: usize,
    nprobe: Option<usize>,
    beam_width: Option<usize>,
    rerank: Option<usize>,
    routing_probe_expand: Option<f32>,
    centroid_beam_scale: Option<f32>,
    max_extra: Option<usize>,
    centroid_prune_eps: Option<f32>,
    adaptive_probing: bool,
    warmup: usize,
    reps: usize,
    concurrency: usize,
    max_queries: Option<usize>,
    profile_stages: bool,
    json_out: Option<PathBuf>,
}

fn parse_cli() -> Cli {
    let mut args = std::env::args().skip(1);
    let Some(command) = args.next() else { usage() };
    let mut db: Option<PathBuf> = None;
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut parquet: Option<PathBuf> = None;
    let mut parent_gt: Option<PathBuf> = None;
    let mut num_shards: Option<u64> = None;
    let mut shard: Option<u64> = None;
    let mut dim: Option<usize> = None;
    let mut dtype = DType::F32;
    let mut metric = DistanceMetric::L2Squared;
    let mut fill_factor = 0.75f32;
    let mut train_sample = 1_000_000usize;
    let mut memory_mb = 2048usize;
    let mut threads = 0usize;
    let mut max_leaf_size = None;
    let mut min_leaf_size = None;
    let mut enable_lire = None;
    let mut large_scale = false;
    let mut max_replicas: Option<u8> = None;
    let mut boundary_epsilon: Option<f32> = None;
    let mut soar_lambda: Option<f32> = None;
    let mut enable_rng_pruning: Option<bool> = None;
    let mut centroid_graph = false;
    let mut block_cache_mb: Option<usize> = None;
    let mut direct_io = false;
    let mut vector_storage_dtype = VectorStorageDtype::F32;
    let mut rabitq_bits: u8 = 1;
    let mut queries: Option<PathBuf> = None;
    let mut gt: Option<PathBuf> = None;
    let mut k: usize = 10;
    let mut nprobe: Option<usize> = None;
    let mut beam_width: Option<usize> = None;
    let mut rerank: Option<usize> = None;
    let mut routing_probe_expand: Option<f32> = None;
    let mut centroid_beam_scale: Option<f32> = None;
    let mut max_extra: Option<usize> = None;
    let mut centroid_prune_eps: Option<f32> = None;
    let mut adaptive_probing = false;
    let mut warmup: usize = 1000;
    let mut reps: usize = 3;
    let mut concurrency: usize = 1;
    let mut max_queries: Option<usize> = None;
    let mut profile_stages = false;
    let mut json_out: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        let mut next = || args.next().unwrap_or_else(|| usage());
        match arg.as_str() {
            "--db" => db = Some(PathBuf::from(next())),
            "--input" => input = Some(PathBuf::from(next())),
            "--output" => output = Some(PathBuf::from(next())),
            "--parquet" => parquet = Some(PathBuf::from(next())),
            "--parent-gt" => parent_gt = Some(PathBuf::from(next())),
            "--num-shards" => {
                num_shards = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--shard" => {
                shard = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--dim" => {
                dim = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--dtype" => dtype = parse_dtype(&next()),
            "--metric" => metric = parse_metric(&next()),
            "--fill-factor" => {
                fill_factor = next().parse().unwrap_or_else(|_| usage());
            }
            "--train-sample" => {
                train_sample = next().parse().unwrap_or_else(|_| usage());
            }
            "--memory-mb" => {
                memory_mb = next().parse().unwrap_or_else(|_| usage());
            }
            "--threads" => {
                threads = next().parse().unwrap_or_else(|_| usage());
            }
            "--max-leaf-size" => {
                max_leaf_size = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--min-leaf-size" => {
                min_leaf_size = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--enable-lire" => {
                enable_lire = Some(match next().as_str() {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => usage(),
                });
            }
            "--large-scale" => {
                large_scale = match next().as_str() {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => usage(),
                };
            }
            "--max-replicas" => {
                max_replicas = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--boundary-epsilon" => {
                boundary_epsilon = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--soar-lambda" => {
                soar_lambda = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--enable-rng-pruning" => {
                enable_rng_pruning = Some(match next().as_str() {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => usage(),
                });
            }
            "--centroid-graph" => {
                centroid_graph = match next().as_str() {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => usage(),
                };
            }
            "--block-cache-mb" => {
                block_cache_mb = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--direct-io" => {
                direct_io = match next().as_str() {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => usage(),
                };
            }
            "--vector-storage-dtype" => {
                vector_storage_dtype = parse_vector_storage_dtype(&next());
            }
            "--rabitq-bits" => {
                rabitq_bits = match next().as_str() {
                    "1" => 1,
                    "2" => 2,
                    _ => usage(),
                };
            }
            "--queries" => queries = Some(PathBuf::from(next())),
            "--gt" => gt = Some(PathBuf::from(next())),
            "--k" => k = next().parse().unwrap_or_else(|_| usage()),
            "--nprobe" => nprobe = Some(next().parse().unwrap_or_else(|_| usage())),
            "--beam-width" => beam_width = Some(next().parse().unwrap_or_else(|_| usage())),
            "--rerank" => rerank = Some(next().parse().unwrap_or_else(|_| usage())),
            "--routing-probe-expand" => {
                routing_probe_expand = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--centroid-beam-scale" => {
                centroid_beam_scale = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--max-extra" => max_extra = Some(next().parse().unwrap_or_else(|_| usage())),
            "--centroid-prune-eps" => {
                centroid_prune_eps = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--adaptive-probing" => {
                adaptive_probing = match next().as_str() {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => usage(),
                };
            }
            "--warmup" => warmup = next().parse().unwrap_or_else(|_| usage()),
            "--reps" => reps = next().parse().unwrap_or_else(|_| usage()),
            "--concurrency" => concurrency = next().parse().unwrap_or_else(|_| usage()),
            "--max-queries" => {
                max_queries = Some(next().parse().unwrap_or_else(|_| usage()));
            }
            "--profile-stages" => {
                profile_stages = match next().as_str() {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => usage(),
                };
            }
            "--json-out" => json_out = Some(PathBuf::from(next())),
            "-h" | "--help" => usage(),
            other => {
                eprintln!("unknown argument: {other}");
                usage();
            }
        }
    }

    let needs_db = matches!(
        command.as_str(),
        "build" | "serve" | "build-graph" | "bench"
    );
    if needs_db && db.is_none() {
        usage();
    }

    Cli {
        command,
        db: db.unwrap_or_default(),
        input,
        output,
        parquet,
        parent_gt,
        num_shards,
        shard,
        dim: dim.unwrap_or_else(|| usage()),
        dtype,
        metric,
        fill_factor,
        train_sample,
        memory_mb,
        threads,
        max_leaf_size,
        min_leaf_size,
        enable_lire,
        large_scale,
        max_replicas,
        boundary_epsilon,
        soar_lambda,
        enable_rng_pruning,
        centroid_graph,
        block_cache_mb,
        direct_io,
        vector_storage_dtype,
        rabitq_bits,
        queries,
        gt,
        k,
        nprobe,
        beam_width,
        rerank,
        routing_probe_expand,
        centroid_beam_scale,
        max_extra,
        centroid_prune_eps,
        adaptive_probing,
        warmup,
        reps,
        concurrency,
        max_queries,
        profile_stages,
        json_out,
    }
}

fn collection_config(cli: &Cli) -> CollectionConfig {
    let mut tree = if cli.large_scale {
        TreeConfig::large_scale(cli.dim, cli.metric)
    } else {
        TreeConfig::new(cli.dim, cli.metric)
    };
    if let Some(v) = cli.max_leaf_size {
        tree.max_leaf_size = v;
    }
    if let Some(v) = cli.min_leaf_size {
        tree.min_leaf_size = v;
    }
    if let Some(v) = cli.enable_lire {
        tree.enable_lire = v;
    }
    if cli.max_replicas.is_some()
        || cli.boundary_epsilon.is_some()
        || cli.soar_lambda.is_some()
        || cli.enable_rng_pruning.is_some()
    {
        let (d_rep, d_eps, d_soar, d_rng) = (
            tree.max_replicas,
            tree.boundary_epsilon,
            tree.soar_lambda,
            tree.enable_rng_pruning,
        );
        tree = tree.with_replication(
            cli.max_replicas.unwrap_or(d_rep),
            cli.boundary_epsilon.unwrap_or(d_eps),
            cli.soar_lambda.unwrap_or(d_soar),
            cli.enable_rng_pruning.unwrap_or(d_rng),
        );
    }
    tree = tree
        .with_vector_storage_dtype(cli.vector_storage_dtype)
        .with_rabitq_bits(cli.rabitq_bits);
    let mut cfg = CollectionConfig::new(tree);
    if let Some(mb) = cli.block_cache_mb {
        cfg = cfg.with_block_cache_bytes(mb * 1024 * 1024);
    }
    if cli.direct_io {
        cfg = cfg.with_direct_io(true);
    }
    cfg
}

fn read_fbin_header(reader: &mut impl Read, expected_dim: usize) -> io::Result<(u64, usize)> {
    let mut header = [0u8; 8];
    reader.read_exact(&mut header)?;
    let n = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as u64;
    let dim = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    if dim != expected_dim {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("file dim {dim} != expected dim {expected_dim}"),
        ));
    }
    Ok((n, dim))
}

/// Convert a BIGANN binary file (u32 n, u32 dim, then row-major vectors) to
/// a Parquet file with `id` and `vector` columns.
fn fbin_to_parquet(
    input: &Path,
    output: &Path,
    expected_dim: usize,
    dtype: DType,
) -> Result<u64, Box<dyn std::error::Error>> {
    let file = File::open(input)?;
    let mut reader = BufReader::with_capacity(4 << 20, file);
    // Peek header through a temporary copy of the first 8 bytes, then rewind is
    // awkward on BufReader; parse header here and keep reading the same stream.
    let mut header = [0u8; 8];
    reader.read_exact(&mut header)?;
    let n = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as u64;
    let dim = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    if dim != expected_dim {
        return Err(format!("file dim {dim} != expected dim {expected_dim}").into());
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, false)),
                dim as i32,
            ),
            false,
        ),
    ]));
    let props = WriterProperties::builder()
        .set_max_row_group_size(65_536)
        .build();
    let mut writer = ArrowWriter::try_new(File::create(output)?, schema.clone(), Some(props))?;

    let batch_size = 16_384usize;
    let elem = dtype.elem_size();
    let mut raw = vec![0u8; batch_size * dim * elem];
    let mut written = 0u64;
    let start = Instant::now();
    let mut last_report = start;
    while written < n {
        let rows = ((n - written) as usize).min(batch_size);
        let bytes = rows * dim * elem;
        reader.read_exact(&mut raw[..bytes])?;

        let mut id_b = UInt64Builder::with_capacity(rows);
        let mut vec_b = FixedSizeListBuilder::new(Float32Builder::new(), dim as i32)
            .with_field(Field::new("item", DataType::Float32, false));

        match dtype {
            DType::F32 => {
                for i in 0..rows {
                    id_b.append_value(written + i as u64);
                    let row = &raw[i * dim * 4..(i + 1) * dim * 4];
                    let vals = vec_b.values();
                    for chunk in row.as_chunks::<4>().0.iter() {
                        vals.append_value(f32::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3],
                        ]));
                    }
                    vec_b.append(true);
                }
            }
            DType::U8 => {
                for i in 0..rows {
                    id_b.append_value(written + i as u64);
                    let row = &raw[i * dim..(i + 1) * dim];
                    let vals = vec_b.values();
                    for &b in row {
                        vals.append_value(b as f32);
                    }
                    vec_b.append(true);
                }
            }
        }

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(id_b.finish()), Arc::new(vec_b.finish())],
        )?;
        writer.write(&batch)?;
        written += rows as u64;
        if last_report.elapsed().as_secs() >= 5 {
            eprintln!(
                "  converted {written}/{n} vectors ({:.1} MiB/s)",
                (written as f64 * dim as f64 * elem as f64) / 1_048_576.0
                    / start.elapsed().as_secs_f64().max(1e-9)
            );
            last_report = Instant::now();
        }
    }
    writer.close()?;
    Ok(n)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn shard_of(doc_id: u64, num_shards: u64) -> u64 {
    splitmix64(doc_id) % num_shards
}

fn invalid_data(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn validate_id_schema(
    path: &Path,
    col: &str,
    dt: &DataType,
) -> Result<(), Box<dyn std::error::Error>> {
    if matches!(
        dt,
        DataType::UInt64 | DataType::Int64 | DataType::UInt32 | DataType::Int32
    ) {
        Ok(())
    } else {
        Err(format!(
            "parquet file {} id column '{col}' has unsupported Arrow type {dt:?}",
            path.display()
        )
        .into())
    }
}

fn validate_vector_schema(
    path: &Path,
    col: &str,
    dt: &DataType,
    dim: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    match dt {
        DataType::FixedSizeList(inner, size) => {
            if *size as usize != dim {
                return Err(format!(
                    "parquet file {} vector column '{col}' has FixedSizeList size {size}, expected {dim}",
                    path.display()
                )
                .into());
            }
            if !matches!(inner.data_type(), DataType::Float32 | DataType::Float64) {
                return Err(format!(
                    "parquet file {} vector column '{col}' inner type must be Float32/Float64, got {:?}",
                    path.display(),
                    inner.data_type()
                )
                .into());
            }
            Ok(())
        }
        DataType::List(inner) | DataType::LargeList(inner) => {
            if !matches!(inner.data_type(), DataType::Float32 | DataType::Float64) {
                return Err(format!(
                    "parquet file {} vector column '{col}' inner type must be Float32/Float64, got {:?}",
                    path.display(),
                    inner.data_type()
                )
                .into());
            }
            Ok(())
        }
        other => Err(format!(
            "parquet file {} vector column '{col}' must be FixedSizeList or List, got {other:?}",
            path.display()
        )
        .into()),
    }
}

fn validate_parquet_columns(
    path: &Path,
    schema: &Schema,
    dim: usize,
    id_col: &str,
    vec_col: &str,
) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let id_idx = schema.index_of(id_col).map_err(|_| {
        format!(
            "parquet file {} missing id column '{id_col}' (schema fields: {:?})",
            path.display(),
            schema
                .fields()
                .iter()
                .map(|f| (f.name().clone(), f.data_type().clone()))
                .collect::<Vec<_>>()
        )
    })?;
    validate_id_schema(path, id_col, schema.field(id_idx).data_type())?;
    let vec_idx = schema.index_of(vec_col).map_err(|_| {
        format!(
            "parquet file {} missing vector column '{vec_col}' (schema fields: {:?})",
            path.display(),
            schema
                .fields()
                .iter()
                .map(|f| (f.name().clone(), f.data_type().clone()))
                .collect::<Vec<_>>()
        )
    })?;
    validate_vector_schema(path, vec_col, schema.field(vec_idx).data_type(), dim)?;
    Ok((id_idx, vec_idx))
}

enum IdColumn<'a> {
    U64(&'a UInt64Array),
    I64(&'a Int64Array),
    U32(&'a UInt32Array),
    I32(&'a Int32Array),
}

impl<'a> IdColumn<'a> {
    fn new(array: &'a dyn Array) -> Result<Self, Box<dyn std::error::Error>> {
        let any = array.as_any();
        if let Some(a) = any.downcast_ref::<UInt64Array>() {
            return Ok(Self::U64(a));
        }
        if let Some(a) = any.downcast_ref::<Int64Array>() {
            return Ok(Self::I64(a));
        }
        if let Some(a) = any.downcast_ref::<UInt32Array>() {
            return Ok(Self::U32(a));
        }
        if let Some(a) = any.downcast_ref::<Int32Array>() {
            return Ok(Self::I32(a));
        }
        Err(format!(
            "unsupported parquet id array type {:?}",
            array.data_type()
        )
        .into())
    }

    #[inline]
    fn get(&self, row: usize) -> io::Result<u64> {
        match self {
            Self::U64(a) => {
                if a.is_null(row) {
                    return Err(invalid_data("null document id in parquet"));
                }
                Ok(a.value(row))
            }
            Self::U32(a) => {
                if a.is_null(row) {
                    return Err(invalid_data("null document id in parquet"));
                }
                Ok(a.value(row) as u64)
            }
            Self::I64(a) => {
                if a.is_null(row) {
                    return Err(invalid_data("null document id in parquet"));
                }
                let v = a.value(row);
                if v < 0 {
                    return Err(invalid_data(format!("negative document id {v} in parquet")));
                }
                Ok(v as u64)
            }
            Self::I32(a) => {
                if a.is_null(row) {
                    return Err(invalid_data("null document id in parquet"));
                }
                let v = a.value(row);
                if v < 0 {
                    return Err(invalid_data(format!("negative document id {v} in parquet")));
                }
                Ok(v as u64)
            }
        }
    }
}

enum VecColumn<'a> {
    FixedF32 {
        arr: &'a FixedSizeListArray,
        values: &'a Float32Array,
        size: usize,
    },
    FixedF64 {
        arr: &'a FixedSizeListArray,
        values: &'a Float64Array,
        size: usize,
    },
    ListF32 {
        arr: &'a ListArray,
        values: &'a Float32Array,
    },
    ListF64 {
        arr: &'a ListArray,
        values: &'a Float64Array,
    },
    LargeListF32 {
        arr: &'a LargeListArray,
        values: &'a Float32Array,
    },
    LargeListF64 {
        arr: &'a LargeListArray,
        values: &'a Float64Array,
    },
}

impl<'a> VecColumn<'a> {
    fn new(array: &'a dyn Array, _dim: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let dt = array.data_type();
        match dt {
            DataType::FixedSizeList(inner, size) => {
                let arr = array
                    .as_any()
                    .downcast_ref::<FixedSizeListArray>()
                    .ok_or_else(|| format!("unexpected FixedSizeList array {dt:?}"))?;
                let values = arr.values();
                match inner.data_type() {
                    DataType::Float32 => {
                        let values = values
                            .as_any()
                            .downcast_ref::<Float32Array>()
                            .ok_or("FixedSizeList values are not Float32")?;
                        Ok(Self::FixedF32 {
                            arr,
                            values,
                            size: *size as usize,
                        })
                    }
                    DataType::Float64 => {
                        let values = values
                            .as_any()
                            .downcast_ref::<Float64Array>()
                            .ok_or("FixedSizeList values are not Float64")?;
                        Ok(Self::FixedF64 {
                            arr,
                            values,
                            size: *size as usize,
                        })
                    }
                    other => Err(format!(
                        "vector column inner type must be Float32/Float64, got {other:?}"
                    )
                    .into()),
                }
            }
            DataType::List(inner) => {
                let arr = array
                    .as_any()
                    .downcast_ref::<ListArray>()
                    .ok_or_else(|| format!("unexpected List array {dt:?}"))?;
                let values = arr.values();
                match inner.data_type() {
                    DataType::Float32 => Ok(Self::ListF32 {
                        arr,
                        values: values
                            .as_any()
                            .downcast_ref::<Float32Array>()
                            .ok_or("List values are not Float32")?,
                    }),
                    DataType::Float64 => Ok(Self::ListF64 {
                        arr,
                        values: values
                            .as_any()
                            .downcast_ref::<Float64Array>()
                            .ok_or("List values are not Float64")?,
                    }),
                    other => Err(format!(
                        "vector column inner type must be Float32/Float64, got {other:?}"
                    )
                    .into()),
                }
            }
            DataType::LargeList(inner) => {
                let arr = array
                    .as_any()
                    .downcast_ref::<LargeListArray>()
                    .ok_or_else(|| format!("unexpected LargeList array {dt:?}"))?;
                let values = arr.values();
                match inner.data_type() {
                    DataType::Float32 => Ok(Self::LargeListF32 {
                        arr,
                        values: values
                            .as_any()
                            .downcast_ref::<Float32Array>()
                            .ok_or("LargeList values are not Float32")?,
                    }),
                    DataType::Float64 => Ok(Self::LargeListF64 {
                        arr,
                        values: values
                            .as_any()
                            .downcast_ref::<Float64Array>()
                            .ok_or("LargeList values are not Float64")?,
                    }),
                    other => Err(format!(
                        "vector column inner type must be Float32/Float64, got {other:?}"
                    )
                    .into()),
                }
            }
            other => Err(format!(
                "vector column must be FixedSizeList or List, got {other:?}"
            )
            .into()),
        }
    }

    fn append_row(
        &self,
        row: usize,
        dim: usize,
        vec_b: &mut FixedSizeListBuilder<Float32Builder>,
    ) -> io::Result<()> {
        match self {
            Self::FixedF32 {
                arr,
                values,
                size,
            } => {
                if arr.is_null(row) {
                    return Err(invalid_data("null vector value in parquet"));
                }
                let start = row * *size;
                let all: &[f32] = values.values();
                vec_b
                    .values()
                    .append_slice(&all[start..start + *size]);
                vec_b.append(true);
            }
            Self::FixedF64 {
                arr,
                values,
                size,
            } => {
                if arr.is_null(row) {
                    return Err(invalid_data("null vector value in parquet"));
                }
                let start = row * *size;
                let all: &[f64] = values.values();
                for &v in &all[start..start + *size] {
                    vec_b.values().append_value(v as f32);
                }
                vec_b.append(true);
            }
            Self::ListF32 { arr, values } => {
                if arr.is_null(row) {
                    return Err(invalid_data("null vector value in parquet"));
                }
                let offsets = arr.value_offsets();
                let start = offsets[row] as usize;
                let end = offsets[row + 1] as usize;
                if end.saturating_sub(start) != dim {
                    return Err(invalid_data(format!(
                        "vector row {row} has length {}, expected {dim}",
                        end.saturating_sub(start)
                    )));
                }
                let all: &[f32] = values.values();
                vec_b.values().append_slice(&all[start..end]);
                vec_b.append(true);
            }
            Self::ListF64 { arr, values } => {
                if arr.is_null(row) {
                    return Err(invalid_data("null vector value in parquet"));
                }
                let offsets = arr.value_offsets();
                let start = offsets[row] as usize;
                let end = offsets[row + 1] as usize;
                if end.saturating_sub(start) != dim {
                    return Err(invalid_data(format!(
                        "vector row {row} has length {}, expected {dim}",
                        end.saturating_sub(start)
                    )));
                }
                let all: &[f64] = values.values();
                for &v in &all[start..end] {
                    vec_b.values().append_value(v as f32);
                }
                vec_b.append(true);
            }
            Self::LargeListF32 { arr, values } => {
                if arr.is_null(row) {
                    return Err(invalid_data("null vector value in parquet"));
                }
                let offsets = arr.value_offsets();
                let start = offsets[row] as usize;
                let end = offsets[row + 1] as usize;
                if end.saturating_sub(start) != dim {
                    return Err(invalid_data(format!(
                        "vector row {row} has length {}, expected {dim}",
                        end.saturating_sub(start)
                    )));
                }
                let all: &[f32] = values.values();
                vec_b.values().append_slice(&all[start..end]);
                vec_b.append(true);
            }
            Self::LargeListF64 { arr, values } => {
                if arr.is_null(row) {
                    return Err(invalid_data("null vector value in parquet"));
                }
                let offsets = arr.value_offsets();
                let start = offsets[row] as usize;
                let end = offsets[row + 1] as usize;
                if end.saturating_sub(start) != dim {
                    return Err(invalid_data(format!(
                        "vector row {row} has length {}, expected {dim}",
                        end.saturating_sub(start)
                    )));
                }
                let all: &[f64] = values.values();
                for &v in &all[start..end] {
                    vec_b.values().append_value(v as f32);
                }
                vec_b.append(true);
            }
        }
        Ok(())
    }

    fn append_flat(&self, row: usize, dim: usize, out: &mut Vec<f32>) -> io::Result<()> {
        match self {
            Self::FixedF32 {
                arr,
                values,
                size,
            } => {
                if arr.is_null(row) {
                    return Err(invalid_data("null vector value in parquet"));
                }
                let start = row * *size;
                let all: &[f32] = values.values();
                out.extend_from_slice(&all[start..start + *size]);
            }
            Self::FixedF64 {
                arr,
                values,
                size,
            } => {
                if arr.is_null(row) {
                    return Err(invalid_data("null vector value in parquet"));
                }
                let start = row * *size;
                let all: &[f64] = values.values();
                out.extend(all[start..start + *size].iter().map(|&v| v as f32));
            }
            Self::ListF32 { arr, values } => {
                if arr.is_null(row) {
                    return Err(invalid_data("null vector value in parquet"));
                }
                let offsets = arr.value_offsets();
                let start = offsets[row] as usize;
                let end = offsets[row + 1] as usize;
                if end.saturating_sub(start) != dim {
                    return Err(invalid_data(format!(
                        "vector row {row} has length {}, expected {dim}",
                        end.saturating_sub(start)
                    )));
                }
                let all: &[f32] = values.values();
                out.extend_from_slice(&all[start..end]);
            }
            Self::ListF64 { arr, values } => {
                if arr.is_null(row) {
                    return Err(invalid_data("null vector value in parquet"));
                }
                let offsets = arr.value_offsets();
                let start = offsets[row] as usize;
                let end = offsets[row + 1] as usize;
                if end.saturating_sub(start) != dim {
                    return Err(invalid_data(format!(
                        "vector row {row} has length {}, expected {dim}",
                        end.saturating_sub(start)
                    )));
                }
                let all: &[f64] = values.values();
                out.extend(all[start..end].iter().map(|&v| v as f32));
            }
            Self::LargeListF32 { arr, values } => {
                if arr.is_null(row) {
                    return Err(invalid_data("null vector value in parquet"));
                }
                let offsets = arr.value_offsets();
                let start = offsets[row] as usize;
                let end = offsets[row + 1] as usize;
                if end.saturating_sub(start) != dim {
                    return Err(invalid_data(format!(
                        "vector row {row} has length {}, expected {dim}",
                        end.saturating_sub(start)
                    )));
                }
                let all: &[f32] = values.values();
                out.extend_from_slice(&all[start..end]);
            }
            Self::LargeListF64 { arr, values } => {
                if arr.is_null(row) {
                    return Err(invalid_data("null vector value in parquet"));
                }
                let offsets = arr.value_offsets();
                let start = offsets[row] as usize;
                let end = offsets[row + 1] as usize;
                if end.saturating_sub(start) != dim {
                    return Err(invalid_data(format!(
                        "vector row {row} has length {}, expected {dim}",
                        end.saturating_sub(start)
                    )));
                }
                let all: &[f64] = values.values();
                out.extend(all[start..end].iter().map(|&v| v as f32));
            }
        }
        Ok(())
    }
}

fn cmd_shard_parquet(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let input = cli.input.as_ref().ok_or("shard-parquet requires --input")?;
    let output = cli.output.as_ref().ok_or("shard-parquet requires --output")?;
    let num_shards = cli
        .num_shards
        .ok_or("shard-parquet requires --num-shards")?;
    let shard = cli.shard.ok_or("shard-parquet requires --shard")?;
    if num_shards == 0 || shard >= num_shards {
        return Err(format!("invalid shard {shard} for num_shards {num_shards}").into());
    }
    let dim = cli.dim;

    let file = File::open(input)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| format!("read parquet metadata {}: {e}", input.display()))?;
    let arrow_schema = builder.schema().clone();
    let total_rows = builder.metadata().file_metadata().num_rows() as u64;
    eprintln!(
        "shard-parquet input={} rows={total_rows} row_groups={} schema={arrow_schema:?}",
        input.display(),
        builder.metadata().num_row_groups()
    );
    let (id_idx, vec_idx) =
        validate_parquet_columns(input, &arrow_schema, dim, "id", "vector")?;
    let mut projected = vec![id_idx, vec_idx];
    projected.sort_unstable();
    projected.dedup();
    let mask = ProjectionMask::roots(builder.parquet_schema(), projected);
    let reader = builder
        .with_projection(mask)
        .with_batch_size(8192)
        .build()
        .map_err(|e| format!("build parquet reader {}: {e}", input.display()))?;

    let out_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, false)),
                dim as i32,
            ),
            false,
        ),
    ]));
    let props = WriterProperties::builder()
        .set_max_row_group_size(65_536)
        .build();
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let out_file = File::create(output)?;
    let mut writer = ArrowWriter::try_new(out_file, out_schema.clone(), Some(props))?;

    let start = Instant::now();
    let mut last_report = start;
    let mut scanned = 0u64;
    let mut written = 0u64;
    let mut min_id: Option<u64> = None;
    let mut max_id: Option<u64> = None;

    for batch_res in reader {
        let batch = batch_res
            .map_err(|e| format!("read parquet batch {}: {e}", input.display()))?;
        if batch.num_rows() == 0 {
            continue;
        }
        let id_arr = batch
            .column_by_name("id")
            .ok_or("parquet batch missing id column")?;
        let vec_arr = batch
            .column_by_name("vector")
            .ok_or("parquet batch missing vector column")?;
        let id_col = IdColumn::new(id_arr.as_ref())?;
        let vec_col = VecColumn::new(vec_arr.as_ref(), dim)?;

        let mut id_b = UInt64Builder::with_capacity(batch.num_rows());
        let mut vec_b = FixedSizeListBuilder::new(Float32Builder::new(), dim as i32)
            .with_field(Field::new("item", DataType::Float32, false));
        let mut batch_written = 0usize;
        for row in 0..batch.num_rows() {
            let doc_id = id_col.get(row)?;
            if shard_of(doc_id, num_shards) != shard {
                continue;
            }
            id_b.append_value(doc_id);
            vec_col.append_row(row, dim, &mut vec_b)?;
            min_id = Some(min_id.map_or(doc_id, |m| m.min(doc_id)));
            max_id = Some(max_id.map_or(doc_id, |m| m.max(doc_id)));
            batch_written += 1;
        }
        scanned += batch.num_rows() as u64;
        if batch_written > 0 {
            written += batch_written as u64;
            let out_batch = RecordBatch::try_new(
                out_schema.clone(),
                vec![Arc::new(id_b.finish()), Arc::new(vec_b.finish())],
            )?;
            writer.write(&out_batch)?;
        }
        if last_report.elapsed().as_secs() >= 5 {
            let elapsed = start.elapsed().as_secs_f64();
            let pct = if total_rows > 0 {
                scanned as f64 / total_rows as f64 * 100.0
            } else {
                0.0
            };
            eprintln!(
                "  shard-parquet scanned {scanned}/{total_rows} ({pct:.1}%), wrote {written}, elapsed {elapsed:.1}s ({:.1}M rows/s)",
                scanned as f64 / 1e6 / elapsed.max(1e-9)
            );
            last_report = Instant::now();
        }
    }
    writer.close()?;
    let elapsed = start.elapsed().as_secs_f64();
    let min_id_s = min_id.map_or_else(|| "none".to_string(), |v| v.to_string());
    let max_id_s = max_id.map_or_else(|| "none".to_string(), |v| v.to_string());
    println!(
        "shard-parquet scanned={scanned} written={written} min_id={min_id_s} max_id={max_id_s} shard={shard}/{num_shards} elapsed={elapsed:.2}s"
    );
    eprintln!(
        "shard-parquet done: scanned={scanned} written={written} min_id={min_id_s} max_id={max_id_s} output={} elapsed={elapsed:.2}s",
        output.display()
    );
    Ok(())
}

fn read_parquet_vectors(
    path: &Path,
    dim: usize,
) -> Result<(Vec<u32>, Vec<f32>), Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| format!("read parquet metadata {}: {e}", path.display()))?;
    let arrow_schema = builder.schema().clone();
    let total_rows = builder.metadata().file_metadata().num_rows() as u64;
    eprintln!(
        "loading parquet vectors: {} rows={total_rows} row_groups={} schema={arrow_schema:?}",
        path.display(),
        builder.metadata().num_row_groups()
    );
    let (id_idx, vec_idx) = validate_parquet_columns(path, &arrow_schema, dim, "id", "vector")?;
    let mut projected = vec![id_idx, vec_idx];
    projected.sort_unstable();
    projected.dedup();
    let mask = ProjectionMask::roots(builder.parquet_schema(), projected);
    let reader = builder
        .with_projection(mask)
        .with_batch_size(8192)
        .build()
        .map_err(|e| format!("build parquet reader {}: {e}", path.display()))?;

    let rows_cap = usize::try_from(total_rows).unwrap_or(0);
    let mut doc_ids: Vec<u32> = Vec::with_capacity(rows_cap);
    let mut vectors: Vec<f32> = Vec::with_capacity(rows_cap.saturating_mul(dim));
    let start = Instant::now();
    let mut last_report = start;
    let mut loaded = 0u64;
    for batch_res in reader {
        let batch = batch_res
            .map_err(|e| format!("read parquet batch {}: {e}", path.display()))?;
        if batch.num_rows() == 0 {
            continue;
        }
        let id_arr = batch
            .column_by_name("id")
            .ok_or("parquet batch missing id column")?;
        let vec_arr = batch
            .column_by_name("vector")
            .ok_or("parquet batch missing vector column")?;
        let id_col = IdColumn::new(id_arr.as_ref())?;
        let vec_col = VecColumn::new(vec_arr.as_ref(), dim)?;
        for row in 0..batch.num_rows() {
            let doc_id = id_col.get(row)?;
            if doc_id > u32::MAX as u64 {
                return Err(format!("document id {doc_id} exceeds u32 range").into());
            }
            doc_ids.push(doc_id as u32);
            vec_col.append_flat(row, dim, &mut vectors)?;
        }
        loaded += batch.num_rows() as u64;
        if last_report.elapsed().as_secs() >= 5 {
            eprintln!(
                "  loaded {loaded}/{total_rows} vectors in {:.1}s",
                start.elapsed().as_secs_f64()
            );
            last_report = Instant::now();
        }
    }
    if vectors.len() != doc_ids.len().saturating_mul(dim) {
        return Err("internal error: loaded vector array length mismatch".into());
    }
    eprintln!(
        "loaded {} vectors ({} MiB) from {} in {:.2}s",
        doc_ids.len(),
        vectors.len() as f64 * 4.0 / 1_048_576.0,
        path.display(),
        start.elapsed().as_secs_f64()
    );
    Ok((doc_ids, vectors))
}

struct TopK {
    k: usize,
    items: Vec<(f32, u32)>,
    worst_idx: usize,
    worst_dist: f32,
    worst_id: u32,
    dists: Vec<f32>,
}

impl TopK {
    fn new(k: usize) -> Self {
        Self {
            k,
            items: Vec::with_capacity(k),
            worst_idx: 0,
            worst_dist: f32::INFINITY,
            worst_id: u32::MAX,
            dists: Vec::new(),
        }
    }

    #[inline]
    fn recompute_worst(&mut self) {
        let mut worst_idx = 0usize;
        let mut worst_dist = self.items[0].0;
        let mut worst_id = self.items[0].1;
        for (idx, &(dist, id)) in self.items.iter().enumerate().skip(1) {
            if dist > worst_dist || (dist == worst_dist && id > worst_id) {
                worst_idx = idx;
                worst_dist = dist;
                worst_id = id;
            }
        }
        self.worst_idx = worst_idx;
        self.worst_dist = worst_dist;
        self.worst_id = worst_id;
    }

    #[inline]
    fn consider(&mut self, dist: f32, id: u32) {
        if !dist.is_finite() {
            return;
        }
        if self.items.len() < self.k {
            self.items.push((dist, id));
            if self.items.len() == self.k {
                self.recompute_worst();
            }
            return;
        }
        if dist < self.worst_dist || (dist == self.worst_dist && id < self.worst_id) {
            self.items[self.worst_idx] = (dist, id);
            self.recompute_worst();
        }
    }
}

type QueryTopK = Vec<(f32, u32)>;

fn compute_exact_gt(
    queries: &[f32],
    nq: usize,
    dim: usize,
    vectors: &[f32],
    doc_ids: &[u32],
    k: usize,
) -> Result<Vec<QueryTopK>, Box<dyn std::error::Error>> {
    let n_vectors = doc_ids.len();
    if k == 0 || k > n_vectors {
        return Err(format!("k={k} invalid for {n_vectors} vectors").into());
    }
    const Q_TILE: usize = 64;
    const V_CHUNK: usize = 2048;
    let num_tiles = nq.div_ceil(Q_TILE);
    let start = Instant::now();
    let tiles_done = AtomicUsize::new(0);
    eprintln!(
        "compute-gt: brute-force exact L2^2 top-{k} over {n_vectors} vectors x {nq} queries (q_tile={Q_TILE}, v_chunk={V_CHUNK}, rayon_threads={})",
        rayon::current_num_threads()
    );
    let tile_results: Vec<Vec<QueryTopK>> = (0..num_tiles)
        .into_par_iter()
        .map(|tile| {
            let q_start = tile * Q_TILE;
            let q_end = (q_start + Q_TILE).min(nq);
            let mut states: Vec<TopK> = (q_start..q_end).map(|_| TopK::new(k)).collect();
            let mut chunk_start = 0usize;
            while chunk_start < n_vectors {
                let chunk_end = (chunk_start + V_CHUNK).min(n_vectors);
                let count = chunk_end - chunk_start;
                let flat = &vectors[chunk_start * dim..chunk_end * dim];
                let ids = &doc_ids[chunk_start..chunk_end];
                for (local, state) in states.iter_mut().enumerate() {
                    let qi = q_start + local;
                    let q = &queries[qi * dim..(qi + 1) * dim];
                    let mut dists = std::mem::take(&mut state.dists);
                    izzydb::metric::search_distances_batch(
                        DistanceMetric::L2Squared,
                        q,
                        flat,
                        dim,
                        &mut dists,
                    );
                    for (j, &d) in dists[..count].iter().enumerate() {
                        if d <= state.worst_dist {
                            state.consider(d, ids[j]);
                        }
                    }
                    state.dists = dists;
                }
                chunk_start = chunk_end;
            }
            let mut out = Vec::with_capacity(states.len());
            for mut state in states {
                state
                    .items
                    .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                out.push(state.items);
            }
            let done = tiles_done.fetch_add(1, Ordering::Relaxed) + 1;
            if done.is_multiple_of(8) || done == num_tiles {
                eprintln!(
                    "  compute-gt: {done}/{num_tiles} query tiles done in {:.1}s",
                    start.elapsed().as_secs_f64()
                );
            }
            out
        })
        .collect();
    let results: Vec<QueryTopK> = tile_results.into_iter().flatten().collect();
    eprintln!(
        "computed exact top-{k} for {nq} queries over {n_vectors} vectors in {:.2}s",
        start.elapsed().as_secs_f64()
    );
    Ok(results)
}

fn cmd_compute_gt(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let parquet = cli.parquet.as_ref().ok_or("compute-gt requires --parquet")?;
    let queries_path = cli
        .queries
        .as_ref()
        .ok_or("compute-gt requires --queries")?;
    let output = cli.output.as_ref().ok_or("compute-gt requires --output")?;
    let dim = cli.dim;
    let k = cli.k;
    if k == 0 {
        return Err("compute-gt requires --k >= 1".into());
    }
    let start = Instant::now();
    let (doc_ids, vectors) = read_parquet_vectors(parquet, dim)?;
    let (queries, nq, _qdim) = read_fbin_queries(queries_path, dim, None)?;
    let results = compute_exact_gt(&queries, nq, dim, &vectors, &doc_ids, k)?;

    let expected_bytes = 8 + nq * k * 8;
    let mut buf: Vec<u8> = Vec::with_capacity(expected_bytes);
    buf.extend_from_slice(&(nq as u32).to_le_bytes());
    buf.extend_from_slice(&(k as u32).to_le_bytes());
    for row in &results {
        if row.len() != k {
            return Err(format!("internal: query result len {} != k {k}", row.len()).into());
        }
        for &(_, id) in row {
            buf.extend_from_slice(&id.to_le_bytes());
        }
    }
    for row in &results {
        for &(dist, _) in row {
            buf.extend_from_slice(&dist.to_le_bytes());
        }
    }
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut file = BufWriter::with_capacity(1 << 20, File::create(output)?);
    file.write_all(&buf)?;
    file.flush()?;
    println!(
        "compute-gt wrote {} queries x {} to {} ({} bytes) in {:.2}s",
        nq,
        k,
        output.display(),
        buf.len(),
        start.elapsed().as_secs_f64()
    );

    if let Some(parent_path) = &cli.parent_gt {
        let num_shards = cli.num_shards.unwrap_or(64);
        let shard = cli.shard.unwrap_or(0);
        if num_shards == 0 || shard >= num_shards {
            return Err(format!("invalid shard {shard} for num_shards {num_shards}").into());
        }
        if k < 100 {
            return Err("--parent-gt cross-check requires --k >= 100".into());
        }
        let (parent_flat, parent_nq, parent_k) = read_gt(parent_path)?;
        if parent_nq < nq {
            return Err(format!(
                "parent ground truth {} has {parent_nq} queries, need {nq}",
                parent_path.display()
            )
            .into());
        }
        let mut doc_index: HashMap<u32, u32> = HashMap::with_capacity(doc_ids.len());
        for (idx, &id) in doc_ids.iter().enumerate() {
            doc_index.insert(id, idx as u32);
        }
        let mut parent_shard_docs = 0usize;
        let mut matched = 0usize;
        let mut ties = 0usize;
        let mut mismatched = 0usize;
        let mut queries_with_parent_gt = 0usize;
        let mut logged_mismatches = 0usize;
        for qi in 0..nq {
            let row = &parent_flat[qi * parent_k..(qi + 1) * parent_k];
            let exact = &results[qi];
            let exact_ids: HashSet<u32> = exact.iter().map(|&(_, id)| id).collect();
            let kth_dist = exact.last().map(|&(d, _)| d).unwrap_or(f32::INFINITY);
            let mut had = false;
            for &doc in row {
                if shard_of(doc as u64, num_shards) != shard {
                    continue;
                }
                had = true;
                parent_shard_docs += 1;
                if exact_ids.contains(&doc) {
                    matched += 1;
                    continue;
                }
                let Some(&vec_idx) = doc_index.get(&doc) else {
                    mismatched += 1;
                    if logged_mismatches < 5 {
                        eprintln!(
                            "  parent-gt mismatch: query {qi} doc {doc} missing from shard vectors"
                        );
                        logged_mismatches += 1;
                    }
                    continue;
                };
                let q = &queries[qi * dim..(qi + 1) * dim];
                let idx = vec_idx as usize;
                let v = &vectors[idx * dim..(idx + 1) * dim];
                let d = izzydb::metric::l2_squared(q, v);
                let tol = 1e-5f32 * kth_dist.abs().max(1.0);
                if d <= kth_dist + tol {
                    ties += 1;
                } else {
                    mismatched += 1;
                    if logged_mismatches < 5 {
                        eprintln!(
                            "  parent-gt mismatch: query {qi} doc {doc} dist {d} > kth {kth_dist} (tol {tol})"
                        );
                        logged_mismatches += 1;
                    }
                }
            }
            if had {
                queries_with_parent_gt += 1;
            }
        }
        println!(
            "parent-gt cross-check: matched={matched} ties={ties} mismatched={mismatched} parent_shard_docs={parent_shard_docs} queries_with_parent_gt={queries_with_parent_gt} total_queries={nq}"
        );
        if mismatched > 0 {
            return Err(format!(
                "parent-gt cross-check failed: {mismatched} non-tie mismatches"
            )
            .into());
        }
    }
    Ok(())
}

fn cmd_build(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    if cli.input.is_some() && cli.parquet.is_some() {
        eprintln!("--input and --parquet cannot both be set");
        usage();
    }
    if cli.input.is_none() && cli.parquet.is_none() {
        eprintln!("one of --input or --parquet is required");
        usage();
    }
    let db = &cli.db;
    let parent = db.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    if db.exists() {
        fs::remove_dir_all(db)?;
    }

    let stem = db
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("izzydb")
        .to_string();
    let work_dir = parent.join(format!(".{stem}.bulk_work"));
    let _ = fs::remove_dir_all(&work_dir);

    let build_start = Instant::now();
    let generated_parquet;
    let parquet_path;
    if let Some(path) = &cli.parquet {
        if !path.exists() {
            return Err(format!("parquet file not found: {}", path.display()).into());
        }
        generated_parquet = false;
        parquet_path = path.clone();
        eprintln!(
            "building izzydb index from parquet: {} (dim={}, metric={:?})",
            parquet_path.display(),
            cli.dim,
            cli.metric
        );
    } else {
        let input = cli.input.as_ref().unwrap_or_else(|| usage());
        let temp_parquet = parent.join(format!(".{stem}.bigann_input.parquet"));
        let _ = fs::remove_file(&temp_parquet);
        let t0 = Instant::now();
        let (n, dim) = {
            let file = File::open(input)?;
            let mut reader = BufReader::new(file);
            read_fbin_header(&mut reader, cli.dim)?
        };
        eprintln!(
            "building izzydb index: {n} vectors, dim={dim}, dtype={:?}, metric={:?}",
            cli.dtype, cli.metric
        );
        let converted = fbin_to_parquet(input, &temp_parquet, cli.dim, cli.dtype)?;
        eprintln!(
            "converted {converted} vectors to parquet in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        generated_parquet = true;
        parquet_path = temp_parquet;
    }

    let col_cfg = collection_config(cli);
    let mut cfg = BulkImportConfig::new(col_cfg, "id", "vector", &work_dir)
        .with_fill_factor(cli.fill_factor)
        .with_train_sample(cli.train_sample)
        .with_memory_budget_bytes(cli.memory_mb * 1024 * 1024);
    if cli.threads > 0 {
        cfg = cfg.with_threads(cli.threads);
    }
    let t_import = Instant::now();
    let report = bulk_import(db, std::slice::from_ref(&parquet_path), cfg, None)?;
    eprintln!(
        "bulk import: {} docs, {} segments, {} leaves in {:.2}s",
        report.docs_imported,
        report.segments_created,
        report.leaves,
        t_import.elapsed().as_secs_f64()
    );
    for (phase, duration) in &report.phase_timings {
        eprintln!("  phase {phase}: {:.2}s", duration.as_secs_f64());
    }
    if generated_parquet {
        let _ = fs::remove_file(&parquet_path);
    }
    let _ = fs::remove_dir_all(&work_dir);
    eprintln!("build finished in {:.2}s", build_start.elapsed().as_secs_f64());
    Ok(())
}

fn cmd_serve(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let mut col = Collection::open(&cli.db, collection_config(cli))?;
    if cli.centroid_graph && col.storage().get_centroid_graph().is_none() {
        let n = col.build_centroid_graph()?;
        eprintln!("built centroid graph over {n} leaves");
    }
    eprintln!(
        "loaded izzydb collection {} ({} live docs) in {:.2}s",
        cli.db.display(),
        col.len(),
        t0.elapsed().as_secs_f64()
    );

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut inp = BufReader::with_capacity(1 << 20, stdin.lock());
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
    let dim = cli.dim;

    loop {
        // Request header (44 bytes, little-endian):
        // nq u32, k u32, beam_width u32, rerank i32, routing_probe_expand f32,
        // nprobe i32 (-1 = unset), centroid_beam_scale f32,
        // routing_probe_expand_max_extra u32, centroid_prune_eps f32 (NaN = unset),
        // adaptive_probing i32, use_centroid_graph i32.
        let mut hdr = [0u8; 44];
        match inp.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        }
        let nq = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        let k = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let beam_width = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let rerank = i32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
        let routing_probe_expand = f32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
        let nprobe = i32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
        let centroid_beam_scale = f32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
        let max_extra = u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]) as usize;
        let prune_eps = f32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]);
        let adaptive = i32::from_le_bytes([hdr[36], hdr[37], hdr[38], hdr[39]]);
        let use_graph = i32::from_le_bytes([hdr[40], hdr[41], hdr[42], hdr[43]]);

        let mut opts = SearchOptions::new(k, beam_width.max(1));
        if rerank > 0 {
            opts = opts.with_rerank(rerank as usize);
        }
        opts = opts.with_routing_probe_expand(routing_probe_expand);
        if nprobe >= 0 {
            opts = opts.with_nprobe(nprobe as usize);
        }
        opts = opts
            .with_centroid_beam_scale(centroid_beam_scale)
            .with_routing_probe_expand_max_extra(max_extra);
        if prune_eps.is_finite() {
            opts = opts.with_centroid_prune_eps(prune_eps);
        }
        if adaptive != 0 {
            opts = opts.with_adaptive_probing(true);
        }
        if use_graph != 0 {
            opts = opts.with_centroid_graph(true);
        }

        let nvals = nq.checked_mul(dim).ok_or("request too large")?;
        let mut raw = vec![0u8; nvals * 4];
        inp.read_exact(&mut raw)?;
        let queries: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let mut out_bytes = Vec::with_capacity(8 + nq * k * 8);
        out_bytes.extend_from_slice(&(nq as u32).to_le_bytes());
        out_bytes.extend_from_slice(&(k as u32).to_le_bytes());
        for qi in 0..nq {
            let q = &queries[qi * dim..(qi + 1) * dim];
            let hits = col.search(q, opts, None)?;
            for j in 0..k {
                let id: i64 = hits.get(j).map_or(-1, |h| h.id as i64);
                out_bytes.extend_from_slice(&id.to_le_bytes());
            }
        }
        out.write_all(&out_bytes)?;
        out.flush()?;
    }
    Ok(())
}

fn cmd_build_graph(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let mut col = Collection::open(&cli.db, collection_config(cli))?;
    let t0 = Instant::now();
    let n = col.build_centroid_graph()?;
    let elapsed = t0.elapsed().as_secs_f64();
    println!("built centroid graph over {n} leaves in {elapsed:.2}s");
    eprintln!("built centroid graph over {n} leaves in {elapsed:.2}s");
    Ok(())
}

fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((pct / 100.0 * sorted.len() as f64).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx]
}

fn median_of(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2.0
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out
}

fn opt_usize_json(v: Option<usize>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "null".to_string(),
    }
}

fn opt_f32_json(v: Option<f32>) -> String {
    match v {
        Some(x) => format!("{x}"),
        None => "null".to_string(),
    }
}

#[derive(Clone, Copy, Default)]
struct IoCounters {
    rchar: u64,
    read_bytes: u64,
    syscr: u64,
}

fn io_counters() -> Option<IoCounters> {
    let text = fs::read_to_string("/proc/self/io").ok()?;
    let mut out = IoCounters::default();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(name) = parts.next() else {
            continue;
        };
        let Some(value) = parts.next().and_then(|v| v.parse::<u64>().ok()) else {
            continue;
        };
        match name {
            "rchar:" => out.rchar = value,
            "read_bytes:" => out.read_bytes = value,
            "syscr:" => out.syscr = value,
            _ => {}
        }
    }
    Some(out)
}

fn vector_storage_dtype_str(dtype: VectorStorageDtype) -> &'static str {
    match dtype {
        VectorStorageDtype::F32 => "f32",
        VectorStorageDtype::F16 => "f16",
    }
}

fn vm_status_mb() -> (Option<f64>, Option<f64>) {
    let Ok(text) = fs::read_to_string("/proc/self/status") else {
        return (None, None);
    };
    let mut rss = None;
    let mut hwm = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = rest.trim().strip_suffix(" kB").and_then(|s| s.trim().parse::<f64>().ok()).map(|kb| kb / 1024.0);
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm = rest.trim().strip_suffix(" kB").and_then(|s| s.trim().parse::<f64>().ok()).map(|kb| kb / 1024.0);
        }
    }
    (rss, hwm)
}

fn read_fbin_queries(
    path: &Path,
    expected_dim: usize,
    max_queries: Option<usize>,
) -> Result<(Vec<f32>, usize, usize), Box<dyn std::error::Error>> {
    let mut file = File::open(path)?;
    let mut header = [0u8; 8];
    file.read_exact(&mut header)?;
    let n = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let dim = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    if dim != expected_dim {
        return Err(format!("queries dim {dim} != expected dim {expected_dim}").into());
    }
    let used = max_queries.map_or(n, |m| m.min(n));
    let mut raw = vec![0u8; used * dim * 4];
    file.read_exact(&mut raw)?;
    let values: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((values, used, dim))
}

fn read_gt(
    path: &Path,
) -> Result<(Vec<u32>, usize, usize), Box<dyn std::error::Error>> {
    let mut file = File::open(path)?;
    let mut header = [0u8; 8];
    file.read_exact(&mut header)?;
    let nq = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let gt_k = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    let mut raw = vec![0u8; nq * gt_k * 4];
    file.read_exact(&mut raw)?;
    let values: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((values, nq, gt_k))
}

#[derive(Default)]
struct StagesAgg {
    routing_ns: u64,
    leaf_io_ns: u64,
    leaf_scan_ns: u64,
    dedup_ns: u64,
    rerank_ns: u64,
    resolve_ns: u64,
    leaves_routed: usize,
    leaves_probed: usize,
    candidates_after_scan: usize,
    candidates_after_dedup: usize,
    exact_vectors_read: usize,
    ex1_candidates_refined: usize,
    vector_chunks_read: usize,
    used_centroid_graph_count: usize,
    graph_fell_back_count: usize,
    count: usize,
}

impl StagesAgg {
    fn add(&mut self, p: &AnnSearchProfile) {
        self.routing_ns += p.routing_ns;
        self.leaf_io_ns += p.leaf_io_ns;
        self.leaf_scan_ns += p.leaf_scan_ns;
        self.dedup_ns += p.dedup_ns;
        self.rerank_ns += p.rerank_ns;
        self.resolve_ns += p.resolve_ns;
        self.leaves_routed += p.leaves_routed;
        self.leaves_probed += p.leaves_probed;
        self.candidates_after_scan += p.candidates_after_scan;
        self.candidates_after_dedup += p.candidates_after_dedup;
        self.exact_vectors_read += p.exact_vectors_read;
        self.ex1_candidates_refined += p.ex1_candidates_refined;
        self.vector_chunks_read += p.vector_chunks_read;
        if p.used_centroid_graph {
            self.used_centroid_graph_count += 1;
        }
        if p.graph_fell_back {
            self.graph_fell_back_count += 1;
        }
        self.count += 1;
    }

    fn merge(&mut self, other: &StagesAgg) {
        self.routing_ns += other.routing_ns;
        self.leaf_io_ns += other.leaf_io_ns;
        self.leaf_scan_ns += other.leaf_scan_ns;
        self.dedup_ns += other.dedup_ns;
        self.rerank_ns += other.rerank_ns;
        self.resolve_ns += other.resolve_ns;
        self.leaves_routed += other.leaves_routed;
        self.leaves_probed += other.leaves_probed;
        self.candidates_after_scan += other.candidates_after_scan;
        self.candidates_after_dedup += other.candidates_after_dedup;
        self.exact_vectors_read += other.exact_vectors_read;
        self.ex1_candidates_refined += other.ex1_candidates_refined;
        self.vector_chunks_read += other.vector_chunks_read;
        self.used_centroid_graph_count += other.used_centroid_graph_count;
        self.graph_fell_back_count += other.graph_fell_back_count;
        self.count += other.count;
    }
}

fn stages_avg_json(s: &StagesAgg) -> String {
    let count = s.count;
    let avg_ns = |total: u64| -> f64 {
        if count > 0 {
            total as f64 / count as f64
        } else {
            0.0
        }
    };
    let avg_usize = |total: usize| -> f64 {
        if count > 0 {
            total as f64 / count as f64
        } else {
            0.0
        }
    };
    format!(
        "{{\"count\":{count},\"routing_ns_avg\":{:.1},\"leaf_io_ns_avg\":{:.1},\"leaf_scan_ns_avg\":{:.1},\"dedup_ns_avg\":{:.1},\"rerank_ns_avg\":{:.1},\"resolve_ns_avg\":{:.1},\"leaves_routed_avg\":{:.2},\"leaves_probed_avg\":{:.2},\"candidates_after_scan_avg\":{:.2},\"candidates_after_dedup_avg\":{:.2},\"exact_vectors_read_avg\":{:.2},\"ex1_candidates_refined_avg\":{:.2},\"vector_chunks_read_avg\":{:.2},\"used_centroid_graph_queries\":{},\"graph_fell_back_queries\":{}}}",
        avg_ns(s.routing_ns),
        avg_ns(s.leaf_io_ns),
        avg_ns(s.leaf_scan_ns),
        avg_ns(s.dedup_ns),
        avg_ns(s.rerank_ns),
        avg_ns(s.resolve_ns),
        avg_usize(s.leaves_routed),
        avg_usize(s.leaves_probed),
        avg_usize(s.candidates_after_scan),
        avg_usize(s.candidates_after_dedup),
        avg_usize(s.exact_vectors_read),
        avg_usize(s.ex1_candidates_refined),
        avg_usize(s.vector_chunks_read),
        s.used_centroid_graph_count,
        s.graph_fell_back_count,
    )
}

struct ParentGtFilter {
    per_query: Vec<Vec<u32>>,
    queries_with_docs: usize,
}

fn load_parent_gt_filter(
    path: &Path,
    nq: usize,
    num_shards: u64,
    shard: u64,
) -> Result<ParentGtFilter, Box<dyn std::error::Error>> {
    if num_shards == 0 || shard >= num_shards {
        return Err(format!("invalid shard {shard} for num_shards {num_shards}").into());
    }
    let (parent_flat, parent_nq, parent_k) = read_gt(path)?;
    if parent_nq < nq {
        return Err(format!(
            "parent ground truth {} has {parent_nq} rows, need {nq}",
            path.display()
        )
        .into());
    }
    let mut per_query = Vec::with_capacity(nq);
    let mut queries_with_docs = 0usize;
    for qi in 0..nq {
        let row = &parent_flat[qi * parent_k..(qi + 1) * parent_k];
        let filtered: Vec<u32> = row
            .iter()
            .copied()
            .filter(|&id| shard_of(id as u64, num_shards) == shard)
            .collect();
        if !filtered.is_empty() {
            queries_with_docs += 1;
        }
        per_query.push(filtered);
    }
    Ok(ParentGtFilter {
        per_query,
        queries_with_docs,
    })
}

#[inline]
fn filtered_parent_recall(hits_ids: &[u64], filtered: &[u32]) -> Option<f64> {
    if filtered.is_empty() {
        return None;
    }
    let matched = filtered
        .iter()
        .filter(|&&id| hits_ids.contains(&(id as u64)))
        .count();
    Some(matched as f64 / filtered.len() as f64)
}

fn opt_f64_json(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x:.6}"),
        None => "null".to_string(),
    }
}

fn opt_u64_json(v: Option<u64>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "null".to_string(),
    }
}

struct RepResult {
    recall: f64,
    filtered_recall: Option<f64>,
    lat_ms: Vec<f64>,
    wall_qps: f64,
    duplicate_violations: usize,
    stages: Option<StagesAgg>,
    io_read_bytes: Option<u64>,
    io_rchar_bytes: Option<u64>,
    io_syscr: Option<u64>,
}

fn recall_and_check(
    hits_ids: &[u64],
    gt_topk: &HashSet<u32>,
    k: usize,
) -> (f64, usize) {
    let mut seen: HashSet<u64> = HashSet::with_capacity(hits_ids.len());
    let mut violations = 0usize;
    let mut matched = 0usize;
    for &id in hits_ids {
        if !seen.insert(id) {
            violations += 1;
        }
        if id <= u32::MAX as u64 && gt_topk.contains(&(id as u32)) {
            matched += 1;
        }
    }
    let recall = if k > 0 { matched as f64 / k as f64 } else { 0.0 };
    (recall, violations)
}

fn cmd_bench(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let queries_path = cli.queries.as_ref().ok_or("bench requires --queries")?;
    let gt_path = cli.gt.as_ref().ok_or("bench requires --gt")?;
    if cli.reps == 0 || cli.concurrency == 0 || cli.k == 0 {
        return Err("--reps, --concurrency and --k must be >= 1".into());
    }
    let (queries, nq, dim) = read_fbin_queries(queries_path, cli.dim, cli.max_queries)?;
    let (gt_flat, gt_nq, gt_k) = read_gt(gt_path)?;
    if gt_nq < nq {
        return Err(format!("ground truth has {gt_nq} rows, need {nq}").into());
    }
    let take = cli.k.min(gt_k);
    let gt_topk: Vec<HashSet<u32>> = (0..nq)
        .map(|i| gt_flat[i * gt_k..i * gt_k + take].iter().copied().collect())
        .collect();
    let parent_gt_filter = if let Some(path) = &cli.parent_gt {
        let num_shards = cli
            .num_shards
            .ok_or("--parent-gt requires --num-shards")?;
        let shard = cli.shard.ok_or("--parent-gt requires --shard")?;
        Some(load_parent_gt_filter(path, nq, num_shards, shard)?)
    } else {
        None
    };

    let mut col = Collection::open(&cli.db, collection_config(cli))?;
    if cli.centroid_graph && col.storage().get_centroid_graph().is_none() {
        let gn = col.build_centroid_graph()?;
        eprintln!("built centroid graph over {gn} leaves");
    }

    let beam_width = cli.beam_width.unwrap_or(128);
    let mut opts = SearchOptions::new(cli.k, beam_width);
    if let Some(r) = cli.rerank
        && r > 0
    {
        opts = opts.with_rerank(r);
    }
    if let Some(n) = cli.nprobe {
        opts = opts.with_nprobe(n);
    }
    if let Some(v) = cli.routing_probe_expand {
        opts = opts.with_routing_probe_expand(v);
    }
    if let Some(v) = cli.centroid_beam_scale {
        opts = opts.with_centroid_beam_scale(v);
    }
    if let Some(v) = cli.max_extra {
        opts = opts.with_routing_probe_expand_max_extra(v);
    }
    if let Some(v) = cli.centroid_prune_eps {
        opts = opts.with_centroid_prune_eps(v);
    }
    if cli.adaptive_probing {
        opts = opts.with_adaptive_probing(true);
    }
    if cli.centroid_graph {
        opts = opts.with_centroid_graph(true);
    }

    let query_at = |i: usize| &queries[i * dim..(i + 1) * dim];

    for w in 0..cli.warmup {
        let _ = col.search(query_at(w % nq), opts, None)?;
    }

    let mut reps: Vec<RepResult> = Vec::with_capacity(cli.reps);
    for _rep in 0..cli.reps {
        let io_before = io_counters();
        if cli.profile_stages {
            let wall_start = Instant::now();
            let mut lat_ms = Vec::with_capacity(nq);
            let mut recall_sum = 0.0f64;
            let mut filtered_sum = 0.0f64;
            let mut filtered_count = 0usize;
            let mut violations = 0usize;
            let mut stages = StagesAgg::default();
            for (qi, gt_row) in gt_topk.iter().enumerate() {
                let mut profile = AnnSearchProfile::default();
                let t0 = Instant::now();
                let hits = col.search_with_ann_profile(query_at(qi), opts, None, &mut profile)?;
                lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                stages.add(&profile);
                let ids: Vec<u64> = hits.iter().map(|h| h.id).collect();
                let (r, v) = recall_and_check(&ids, gt_row, cli.k);
                recall_sum += r;
                violations += v;
                if let Some(pg) = &parent_gt_filter
                    && let Some(fr) = filtered_parent_recall(&ids, &pg.per_query[qi])
                {
                    filtered_sum += fr;
                    filtered_count += 1;
                }
            }
            let wall = wall_start.elapsed().as_secs_f64();
            reps.push(RepResult {
                recall: recall_sum / nq as f64,
                filtered_recall: if filtered_count > 0 {
                    Some(filtered_sum / filtered_count as f64)
                } else {
                    None
                },
                lat_ms,
                wall_qps: nq as f64 / wall.max(1e-9),
                duplicate_violations: violations,
                stages: Some(stages),
                io_read_bytes: None,
                io_rchar_bytes: None,
                io_syscr: None,
            });
        } else if cli.concurrency == 1 {
            let wall_start = Instant::now();
            let mut lat_ms = Vec::with_capacity(nq);
            let mut recall_sum = 0.0f64;
            let mut filtered_sum = 0.0f64;
            let mut filtered_count = 0usize;
            let mut violations = 0usize;
            for (qi, gt_row) in gt_topk.iter().enumerate() {
                let t0 = Instant::now();
                let hits = col.search(query_at(qi), opts, None)?;
                lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                let ids: Vec<u64> = hits.iter().map(|h| h.id).collect();
                let (r, v) = recall_and_check(&ids, gt_row, cli.k);
                recall_sum += r;
                violations += v;
                if let Some(pg) = &parent_gt_filter
                    && let Some(fr) = filtered_parent_recall(&ids, &pg.per_query[qi])
                {
                    filtered_sum += fr;
                    filtered_count += 1;
                }
            }
            let wall = wall_start.elapsed().as_secs_f64();
            reps.push(RepResult {
                recall: recall_sum / nq as f64,
                filtered_recall: if filtered_count > 0 {
                    Some(filtered_sum / filtered_count as f64)
                } else {
                    None
                },
                lat_ms,
                wall_qps: nq as f64 / wall.max(1e-9),
                duplicate_violations: violations,
                stages: None,
                io_read_bytes: None,
                io_rchar_bytes: None,
                io_syscr: None,
            });
        } else {
            let wall_start = Instant::now();
            let next = AtomicUsize::new(0);
            let col_ref = &col;
            let gt_ref = &gt_topk;
            let queries_ref = &queries;
            let parent_ref = parent_gt_filter.as_ref();
            let parts: Vec<(Vec<f64>, f64, usize, f64, usize)> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(cli.concurrency);
                    for _ in 0..cli.concurrency {
                        let next = &next;
                        handles.push(scope.spawn(move || {
                            let mut lat_ms: Vec<f64> = Vec::new();
                            let mut recall_sum = 0.0f64;
                            let mut filtered_sum = 0.0f64;
                            let mut filtered_count = 0usize;
                            let mut violations = 0usize;
                            loop {
                                let qi = next.fetch_add(1, Ordering::Relaxed);
                                if qi >= nq {
                                    break;
                                }
                                let t0 = Instant::now();
                                let qslice = &queries_ref[qi * dim..(qi + 1) * dim];
                                let hits = col_ref.search(qslice, opts, None).expect("bench search");
                                lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                                let ids: Vec<u64> = hits.iter().map(|h| h.id).collect();
                                let (r, v) = recall_and_check(&ids, &gt_ref[qi], cli.k);
                                recall_sum += r;
                                violations += v;
                                if let Some(pg) = parent_ref
                                    && let Some(fr) =
                                        filtered_parent_recall(&ids, &pg.per_query[qi])
                                {
                                    filtered_sum += fr;
                                    filtered_count += 1;
                                }
                            }
                            (lat_ms, recall_sum, violations, filtered_sum, filtered_count)
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("bench worker panicked"))
                        .collect()
                });
            let wall = wall_start.elapsed().as_secs_f64();
            let mut lat_ms: Vec<f64> = Vec::with_capacity(nq);
            let mut recall_sum = 0.0f64;
            let mut filtered_sum = 0.0f64;
            let mut filtered_count = 0usize;
            let mut violations = 0usize;
            for (mut l, r, v, fs, fc) in parts {
                lat_ms.append(&mut l);
                recall_sum += r;
                violations += v;
                filtered_sum += fs;
                filtered_count += fc;
            }
            reps.push(RepResult {
                recall: recall_sum / nq as f64,
                filtered_recall: if filtered_count > 0 {
                    Some(filtered_sum / filtered_count as f64)
                } else {
                    None
                },
                lat_ms,
                wall_qps: nq as f64 / wall.max(1e-9),
                duplicate_violations: violations,
                stages: None,
                io_read_bytes: None,
                io_rchar_bytes: None,
                io_syscr: None,
            });
        }
        let io_after = io_counters();
        if let (Some(before), Some(after), Some(last)) =
            (io_before, io_after, reps.last_mut())
        {
            last.io_read_bytes =
                Some(after.read_bytes.saturating_sub(before.read_bytes));
            last.io_rchar_bytes = Some(after.rchar.saturating_sub(before.rchar));
            last.io_syscr = Some(after.syscr.saturating_sub(before.syscr));
        }
    }

    #[derive(Clone)]
    struct RepStats {
        recall: f64,
        filtered_recall: Option<f64>,
        p50: f64,
        p90: f64,
        p95: f64,
        p99: f64,
        mean: f64,
        min: f64,
        max: f64,
        qps: f64,
        violations: usize,
    }
    let mut stats: Vec<RepStats> = Vec::with_capacity(reps.len());
    for rep in &reps {
        let mut sorted = rep.lat_ms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let mean = if sorted.is_empty() {
            0.0
        } else {
            sorted.iter().sum::<f64>() / sorted.len() as f64
        };
        stats.push(RepStats {
            recall: rep.recall,
            filtered_recall: rep.filtered_recall,
            p50: percentile(&sorted, 50.0),
            p90: percentile(&sorted, 90.0),
            p95: percentile(&sorted, 95.0),
            p99: percentile(&sorted, 99.0),
            mean,
            min: sorted.first().copied().unwrap_or(0.0),
            max: sorted.last().copied().unwrap_or(0.0),
            qps: rep.wall_qps,
            violations: rep.duplicate_violations,
        });
    }
    let agg_recall = median_of(stats.iter().map(|s| s.recall).collect());
    let agg_filtered_recall = if parent_gt_filter.is_some() {
        let values: Vec<f64> = stats.iter().filter_map(|s| s.filtered_recall).collect();
        if values.is_empty() {
            None
        } else {
            Some(median_of(values))
        }
    } else {
        None
    };
    let agg_p50 = median_of(stats.iter().map(|s| s.p50).collect());
    let agg_p90 = median_of(stats.iter().map(|s| s.p90).collect());
    let agg_p95 = median_of(stats.iter().map(|s| s.p95).collect());
    let agg_p99 = median_of(stats.iter().map(|s| s.p99).collect());
    let agg_mean = median_of(stats.iter().map(|s| s.mean).collect());
    let agg_qps = median_of(stats.iter().map(|s| s.qps).collect());
    let steady_stats: Vec<&RepStats> = if stats.len() >= 2 {
        stats[1..].iter().collect()
    } else {
        stats.iter().collect()
    };
    let steady_p50 = median_of(steady_stats.iter().map(|s| s.p50).collect());
    let steady_p99 = median_of(steady_stats.iter().map(|s| s.p99).collect());
    let steady_mean = median_of(steady_stats.iter().map(|s| s.mean).collect());
    let steady_qps = median_of(steady_stats.iter().map(|s| s.qps).collect());
    let total_violations: usize = stats.iter().map(|s| s.violations).sum();
    let p50_min = stats.iter().map(|s| s.p50).fold(f64::INFINITY, f64::min);
    let p50_max = stats.iter().map(|s| s.p50).fold(f64::NEG_INFINITY, f64::max);
    let p50_spread_pct = if agg_p50 > 0.0 {
        (p50_max - p50_min) / agg_p50 * 100.0
    } else {
        0.0
    };
    let (vmrss_mb, vmhwm_mb) = vm_status_mb();

    let mut agg_stages = StagesAgg::default();
    let mut has_stages = false;
    for rep in &reps {
        if let Some(stage) = &rep.stages {
            agg_stages.merge(stage);
            has_stages = true;
        }
    }
    let stages_json = if has_stages {
        stages_avg_json(&agg_stages)
    } else {
        "null".to_string()
    };
    let reps_json: Vec<String> = stats
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let rep_stages_json = reps[i]
                .stages
                .as_ref()
                .map(stages_avg_json)
                .unwrap_or_else(|| "null".to_string());
            let io_read_bytes = reps[i].io_read_bytes;
            let io_read_kib_per_query = io_read_bytes.map(|b| {
                b as f64 / 1024.0 / reps[i].lat_ms.len().max(1) as f64
            });
            format!(
                "{{\"rep\":{i},\"n\":{},\"recall_at_k\":{:.6},\"filtered_parent_gt_recall\":{},\"p50_ms\":{:.6},\"p90_ms\":{:.6},\"p95_ms\":{:.6},\"p99_ms\":{:.6},\"mean_ms\":{:.6},\"min_ms\":{:.6},\"max_ms\":{:.6},\"qps\":{:.3},\"duplicate_violations\":{},\"io_read_bytes\":{},\"io_rchar_bytes\":{},\"io_syscr\":{},\"io_read_kib_per_query\":{},\"stages\":{}}}",
                reps[i].lat_ms.len(),
                s.recall,
                opt_f64_json(s.filtered_recall),
                s.p50,
                s.p90,
                s.p95,
                s.p99,
                s.mean,
                s.min,
                s.max,
                s.qps,
                s.violations,
                opt_u64_json(io_read_bytes),
                opt_u64_json(reps[i].io_rchar_bytes),
                opt_u64_json(reps[i].io_syscr),
                opt_f64_json(io_read_kib_per_query),
                rep_stages_json
            )
        })
        .collect();
    let parent_gt_json = cli
        .parent_gt
        .as_ref()
        .map(|p| format!("\"{}\"", json_escape(&p.display().to_string())))
        .unwrap_or_else(|| "null".to_string());
    let filtered_gt_queries_json =
        opt_usize_json(parent_gt_filter.as_ref().map(|pg| pg.queries_with_docs));
    let json = format!(
        "{{\"db\":\"{}\",\"queries\":\"{}\",\"gt\":\"{}\",\"parent_gt\":{},\"num_shards\":{},\"shard\":{},\"vector_storage_dtype\":\"{}\",\"rabitq_bits\":{},\"direct_io\":{},\"k\":{},\"nprobe\":{},\"beam_width\":{},\"rerank\":{},\"routing_probe_expand\":{},\"centroid_beam_scale\":{},\"max_extra\":{},\"centroid_prune_eps\":{},\"adaptive_probing\":{},\"centroid_graph\":{},\"block_cache_mb\":{},\"warmup\":{},\"reps\":{},\"concurrency\":{},\"max_queries\":{},\"profile_stages\":{},\"nq\":{},\"dim\":{},\"gt_k\":{},\"recall_at_k\":{:.6},\"filtered_parent_gt_recall\":{},\"filtered_parent_gt_queries\":{},\"p50_ms\":{:.6},\"p90_ms\":{:.6},\"p95_ms\":{:.6},\"p99_ms\":{:.6},\"mean_ms\":{:.6},\"p50_spread_pct\":{:.4},\"qps\":{:.3},\"steady_p50_ms\":{:.6},\"steady_p99_ms\":{:.6},\"steady_mean_ms\":{:.6},\"steady_qps\":{:.3},\"duplicate_violations\":{},\"vmrss_mb\":{},\"vmhwm_mb\":{},\"percentile_method\":\"nearest-rank ceil(p/100*n)-1 on sorted per-query ms\",\"stages\":{},\"rep_stats\":[{}]}}\n",
        json_escape(&cli.db.display().to_string()),
        json_escape(&queries_path.display().to_string()),
        json_escape(&gt_path.display().to_string()),
        parent_gt_json,
        opt_u64_json(cli.num_shards),
        opt_u64_json(cli.shard),
        vector_storage_dtype_str(cli.vector_storage_dtype),
        cli.rabitq_bits,
        cli.direct_io,
        cli.k,
        opt_usize_json(cli.nprobe),
        beam_width,
        opt_usize_json(cli.rerank),
        opt_f32_json(cli.routing_probe_expand),
        opt_f32_json(cli.centroid_beam_scale),
        opt_usize_json(cli.max_extra),
        opt_f32_json(cli.centroid_prune_eps),
        cli.adaptive_probing,
        cli.centroid_graph,
        opt_usize_json(cli.block_cache_mb),
        cli.warmup,
        cli.reps,
        cli.concurrency,
        opt_usize_json(cli.max_queries),
        cli.profile_stages,
        nq,
        dim,
        gt_k,
        agg_recall,
        opt_f64_json(agg_filtered_recall),
        filtered_gt_queries_json,
        agg_p50,
        agg_p90,
        agg_p95,
        agg_p99,
        agg_mean,
        p50_spread_pct,
        agg_qps,
        steady_p50,
        steady_p99,
        steady_mean,
        steady_qps,
        total_violations,
        vmrss_mb.map(|v| format!("{v:.1}")).unwrap_or_else(|| "null".to_string()),
        vmhwm_mb.map(|v| format!("{v:.1}")).unwrap_or_else(|| "null".to_string()),
        stages_json,
        reps_json.join(",")
    );

    println!(
        "bench nq={nq} k={} nprobe={} rerank={} recall@{:.4}={:.6} filtered_parent_gt_recall={} p50={:.4}ms p99={:.4}ms steady_p50={:.4}ms steady_p99={:.4}ms mean={:.4}ms qps={:.1} spread={:.2}% dup_violations={}",
        cli.k,
        opt_usize_json(cli.nprobe),
        opt_usize_json(cli.rerank),
        cli.k,
        agg_recall,
        opt_f64_json(agg_filtered_recall),
        agg_p50,
        agg_p99,
        steady_p50,
        steady_p99,
        agg_mean,
        agg_qps,
        p50_spread_pct,
        total_violations
    );
    if let Some(out) = &cli.json_out {
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(out, &json)?;
        eprintln!("wrote bench JSON to {}", out.display());
    } else {
        println!("{json}");
    }
    if total_violations > 0 {
        return Err(format!(
            "duplicate DocIds detected in bench results ({total_violations} violations)"
        )
        .into());
    }
    Ok(())
}

fn main() {
    let cli = parse_cli();
    let result = match cli.command.as_str() {
        "build" => cmd_build(&cli),
        "serve" => cmd_serve(&cli),
        "build-graph" => cmd_build_graph(&cli),
        "shard-parquet" => cmd_shard_parquet(&cli),
        "compute-gt" => cmd_compute_gt(&cli),
        "bench" => cmd_bench(&cli),
        _ => usage(),
    };
    if let Err(e) = result {
        eprintln!("izzydb_runner error: {e}");
        std::process::exit(1);
    }
}
