//! Rust side of the BIGANN benchmark adapter for IzzyDB.
//!
//! Two commands:
//!   * `build`  converts a BIGANN `.fbin`/`.u8bin` file into a Parquet file and
//!     bulk-imports it into an IzzyDB collection, or bulk-imports an
//!     existing Parquet file directly (`--parquet`).
//!   * `serve`  keeps a collection open and answers batched k-NN queries over
//!     stdin/stdout using a small binary protocol.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use arrow_array::builder::{FixedSizeListBuilder, Float32Builder, UInt64Builder};
use arrow_array::RecordBatch;
use arrow_schema::{DataType, Field, Schema};
use izzydb::config::DistanceMetric;
use izzydb::{AnnSearchProfile, Collection, CollectionConfig, SearchOptions, TreeConfig};
use izzydb_bulk::{BulkImportConfig, bulk_import};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;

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
        "usage:\n  izzydb_runner build --db DIR (--input FILE | --parquet FILE) --dim D --dtype f32|u8 --metric l2|cosine|dot [options]\n  izzydb_runner serve --db DIR --dim D --metric l2|cosine|dot [options]\n  izzydb_runner build-graph --db DIR --dim D --metric l2|cosine|dot [--block-cache-mb N]\n  izzydb_runner bench --db DIR --dim D --metric l2|cosine|dot --queries FILE --gt FILE [--k N --nprobe N --beam-width N --rerank N --routing-probe-expand F --centroid-beam-scale F --max-extra N --centroid-prune-eps F --adaptive-probing B --centroid-graph B --block-cache-mb N --warmup N --reps N --concurrency N --max-queries N --profile-stages B --json-out FILE]"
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

struct Cli {
    command: String,
    db: PathBuf,
    input: Option<PathBuf>,
    parquet: Option<PathBuf>,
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
    let mut parquet: Option<PathBuf> = None;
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
            "--parquet" => parquet = Some(PathBuf::from(next())),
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

    Cli {
        command,
        db: db.unwrap_or_else(|| usage()),
        input,
        parquet,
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
    let mut cfg = CollectionConfig::new(tree);
    if let Some(mb) = cli.block_cache_mb {
        cfg = cfg.with_block_cache_bytes(mb * 1024 * 1024);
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
        if p.used_centroid_graph {
            self.used_centroid_graph_count += 1;
        }
        if p.graph_fell_back {
            self.graph_fell_back_count += 1;
        }
        self.count += 1;
    }
}

struct RepResult {
    recall: f64,
    lat_ms: Vec<f64>,
    wall_qps: f64,
    duplicate_violations: usize,
    stages: Option<StagesAgg>,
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
        if cli.profile_stages {
            let wall_start = Instant::now();
            let mut lat_ms = Vec::with_capacity(nq);
            let mut recall_sum = 0.0f64;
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
            }
            let wall = wall_start.elapsed().as_secs_f64();
            reps.push(RepResult {
                recall: recall_sum / nq as f64,
                lat_ms,
                wall_qps: nq as f64 / wall.max(1e-9),
                duplicate_violations: violations,
                stages: Some(stages),
            });
        } else if cli.concurrency == 1 {
            let wall_start = Instant::now();
            let mut lat_ms = Vec::with_capacity(nq);
            let mut recall_sum = 0.0f64;
            let mut violations = 0usize;
            for (qi, gt_row) in gt_topk.iter().enumerate() {
                let t0 = Instant::now();
                let hits = col.search(query_at(qi), opts, None)?;
                lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                let ids: Vec<u64> = hits.iter().map(|h| h.id).collect();
                let (r, v) = recall_and_check(&ids, gt_row, cli.k);
                recall_sum += r;
                violations += v;
            }
            let wall = wall_start.elapsed().as_secs_f64();
            reps.push(RepResult {
                recall: recall_sum / nq as f64,
                lat_ms,
                wall_qps: nq as f64 / wall.max(1e-9),
                duplicate_violations: violations,
                stages: None,
            });
        } else {
            let wall_start = Instant::now();
            let next = AtomicUsize::new(0);
            let col_ref = &col;
            let gt_ref = &gt_topk;
            let queries_ref = &queries;
            let parts: Vec<(Vec<f64>, f64, usize)> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(cli.concurrency);
                for _ in 0..cli.concurrency {
                    let next = &next;
                    handles.push(scope.spawn(move || {
                        let mut lat_ms: Vec<f64> = Vec::new();
                        let mut recall_sum = 0.0f64;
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
                        }
                        (lat_ms, recall_sum, violations)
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
            let mut violations = 0usize;
            for (mut l, r, v) in parts {
                lat_ms.append(&mut l);
                recall_sum += r;
                violations += v;
            }
            reps.push(RepResult {
                recall: recall_sum / nq as f64,
                lat_ms,
                wall_qps: nq as f64 / wall.max(1e-9),
                duplicate_violations: violations,
                stages: None,
            });
        }
    }

    #[derive(Clone)]
    struct RepStats {
        recall: f64,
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
    let agg_p50 = median_of(stats.iter().map(|s| s.p50).collect());
    let agg_p90 = median_of(stats.iter().map(|s| s.p90).collect());
    let agg_p95 = median_of(stats.iter().map(|s| s.p95).collect());
    let agg_p99 = median_of(stats.iter().map(|s| s.p99).collect());
    let agg_mean = median_of(stats.iter().map(|s| s.mean).collect());
    let agg_qps = median_of(stats.iter().map(|s| s.qps).collect());
    let total_violations: usize = stats.iter().map(|s| s.violations).sum();
    let p50_min = stats.iter().map(|s| s.p50).fold(f64::INFINITY, f64::min);
    let p50_max = stats.iter().map(|s| s.p50).fold(f64::NEG_INFINITY, f64::max);
    let p50_spread_pct = if agg_p50 > 0.0 {
        (p50_max - p50_min) / agg_p50 * 100.0
    } else {
        0.0
    };
    let (vmrss_mb, vmhwm_mb) = vm_status_mb();

    let stages_json = match reps.iter().find_map(|r| r.stages.as_ref()) {
        Some(_) => {
            let total_count: usize = reps
                .iter()
                .filter_map(|r| r.stages.as_ref())
                .map(|s| s.count)
                .sum();
            let sum = |f: &dyn Fn(&StagesAgg) -> u64| -> u64 {
                reps.iter()
                    .filter_map(|r| r.stages.as_ref())
                    .map(f)
                    .sum()
            };
            let avg_ns = |total: u64| -> f64 {
                if total_count > 0 { total as f64 / total_count as f64 } else { 0.0 }
            };
            format!(
                "{{\"count\":{total_count},\"routing_ns_avg\":{:.1},\"leaf_io_ns_avg\":{:.1},\"leaf_scan_ns_avg\":{:.1},\"dedup_ns_avg\":{:.1},\"rerank_ns_avg\":{:.1},\"resolve_ns_avg\":{:.1},\"leaves_routed_avg\":{:.2},\"leaves_probed_avg\":{:.2},\"candidates_after_scan_avg\":{:.2},\"candidates_after_dedup_avg\":{:.2},\"exact_vectors_read_avg\":{:.2},\"used_centroid_graph_queries\":{},\"graph_fell_back_queries\":{}}}",
                avg_ns(sum(&|s| s.routing_ns)),
                avg_ns(sum(&|s| s.leaf_io_ns)),
                avg_ns(sum(&|s| s.leaf_scan_ns)),
                avg_ns(sum(&|s| s.dedup_ns)),
                avg_ns(sum(&|s| s.rerank_ns)),
                avg_ns(sum(&|s| s.resolve_ns)),
                if total_count > 0 {
                    reps.iter().filter_map(|r| r.stages.as_ref()).map(|s| s.leaves_routed).sum::<usize>() as f64
                        / total_count as f64
                } else {
                    0.0
                },
                if total_count > 0 {
                    reps.iter().filter_map(|r| r.stages.as_ref()).map(|s| s.leaves_probed).sum::<usize>() as f64
                        / total_count as f64
                } else {
                    0.0
                },
                if total_count > 0 {
                    reps.iter().filter_map(|r| r.stages.as_ref()).map(|s| s.candidates_after_scan).sum::<usize>() as f64
                        / total_count as f64
                } else {
                    0.0
                },
                if total_count > 0 {
                    reps.iter().filter_map(|r| r.stages.as_ref()).map(|s| s.candidates_after_dedup).sum::<usize>() as f64
                        / total_count as f64
                } else {
                    0.0
                },
                if total_count > 0 {
                    reps.iter().filter_map(|r| r.stages.as_ref()).map(|s| s.exact_vectors_read).sum::<usize>() as f64
                        / total_count as f64
                } else {
                    0.0
                },
                reps.iter().filter_map(|r| r.stages.as_ref()).map(|s| s.used_centroid_graph_count).sum::<usize>(),
                reps.iter().filter_map(|r| r.stages.as_ref()).map(|s| s.graph_fell_back_count).sum::<usize>(),
            )
        }
        None => "null".to_string(),
    };
    let reps_json: Vec<String> = stats
        .iter()
        .enumerate()
        .map(|(i, s)| {
            format!(
                "{{\"rep\":{i},\"n\":{},\"recall_at_k\":{:.6},\"p50_ms\":{:.6},\"p90_ms\":{:.6},\"p95_ms\":{:.6},\"p99_ms\":{:.6},\"mean_ms\":{:.6},\"min_ms\":{:.6},\"max_ms\":{:.6},\"qps\":{:.3},\"duplicate_violations\":{}}}",
                reps[i].lat_ms.len(),
                s.recall,
                s.p50,
                s.p90,
                s.p95,
                s.p99,
                s.mean,
                s.min,
                s.max,
                s.qps,
                s.violations
            )
        })
        .collect();
    let json = format!(
        "{{\"db\":\"{}\",\"queries\":\"{}\",\"gt\":\"{}\",\"k\":{},\"nprobe\":{},\"beam_width\":{},\"rerank\":{},\"routing_probe_expand\":{},\"centroid_beam_scale\":{},\"max_extra\":{},\"centroid_prune_eps\":{},\"adaptive_probing\":{},\"centroid_graph\":{},\"block_cache_mb\":{},\"warmup\":{},\"reps\":{},\"concurrency\":{},\"max_queries\":{},\"profile_stages\":{},\"nq\":{},\"dim\":{},\"gt_k\":{},\"recall_at_k\":{:.6},\"p50_ms\":{:.6},\"p90_ms\":{:.6},\"p95_ms\":{:.6},\"p99_ms\":{:.6},\"mean_ms\":{:.6},\"p50_spread_pct\":{:.4},\"qps\":{:.3},\"duplicate_violations\":{},\"vmrss_mb\":{},\"vmhwm_mb\":{},\"percentile_method\":\"nearest-rank ceil(p/100*n)-1 on sorted per-query ms\",\"stages\":{},\"rep_stats\":[{}]}}\n",
        json_escape(&cli.db.display().to_string()),
        json_escape(&queries_path.display().to_string()),
        json_escape(&gt_path.display().to_string()),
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
        agg_p50,
        agg_p90,
        agg_p95,
        agg_p99,
        agg_mean,
        p50_spread_pct,
        agg_qps,
        total_violations,
        vmrss_mb.map(|v| format!("{v:.1}")).unwrap_or_else(|| "null".to_string()),
        vmhwm_mb.map(|v| format!("{v:.1}")).unwrap_or_else(|| "null".to_string()),
        stages_json,
        reps_json.join(",")
    );

    println!(
        "bench nq={nq} k={} nprobe={} rerank={} recall@{:.4}={:.6} p50={:.4}ms p99={:.4}ms mean={:.4}ms qps={:.1} spread={:.2}% dup_violations={}",
        cli.k,
        opt_usize_json(cli.nprobe),
        opt_usize_json(cli.rerank),
        cli.k,
        agg_recall,
        agg_p50,
        agg_p99,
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
        "bench" => cmd_bench(&cli),
        _ => usage(),
    };
    if let Err(e) = result {
        eprintln!("izzydb_runner error: {e}");
        std::process::exit(1);
    }
}
