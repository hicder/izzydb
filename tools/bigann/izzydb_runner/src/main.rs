//! Rust side of the BIGANN benchmark adapter for IzzyDB.
//!
//! Two commands:
//!   * `build`  converts a BIGANN `.fbin`/`.u8bin` file into a Parquet file and
//!              bulk-imports it into an IzzyDB collection, or bulk-imports an
//!              existing Parquet file directly (`--parquet`).
//!   * `serve`  keeps a collection open and answers batched k-NN queries over
//!              stdin/stdout using a small binary protocol.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use arrow_array::builder::{FixedSizeListBuilder, Float32Builder, UInt64Builder};
use arrow_array::RecordBatch;
use arrow_schema::{DataType, Field, Schema};
use izzydb::config::DistanceMetric;
use izzydb::{Collection, CollectionConfig, SearchOptions, TreeConfig};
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
        "usage:\n  izzydb_runner build --db DIR (--input FILE | --parquet FILE) --dim D --dtype f32|u8 --metric l2|cosine|dot [options]\n  izzydb_runner serve --db DIR --dim D --metric l2|cosine|dot [options]"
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
    }
}

fn collection_config(cli: &Cli) -> CollectionConfig {
    let mut tree = TreeConfig::new(cli.dim, cli.metric);
    if let Some(v) = cli.max_leaf_size {
        tree.max_leaf_size = v;
    }
    if let Some(v) = cli.min_leaf_size {
        tree.min_leaf_size = v;
    }
    if let Some(v) = cli.enable_lire {
        tree.enable_lire = v;
    }
    CollectionConfig::new(tree)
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
                    for chunk in row.chunks_exact(4) {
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
    let report = bulk_import(db, &[parquet_path.clone()], cfg, None)?;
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
    let col = Collection::open(&cli.db, collection_config(cli))?;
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
        // Request header: nq u32, k u32, beam_width u32, rerank i32,
        // routing_probe_expand f32 (all little-endian).
        let mut hdr = [0u8; 20];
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

        let mut opts = SearchOptions::new(k, beam_width.max(1));
        if rerank > 0 {
            opts = opts.with_rerank(rerank as usize);
        }
        opts = opts.with_routing_probe_expand(routing_probe_expand);

        let nvals = nq.checked_mul(dim).ok_or("request too large")?;
        let mut raw = vec![0u8; nvals * 4];
        inp.read_exact(&mut raw)?;
        let queries: Vec<f32> = raw
            .chunks_exact(4)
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

fn main() {
    let cli = parse_cli();
    let result = match cli.command.as_str() {
        "build" => cmd_build(&cli),
        "serve" => cmd_serve(&cli),
        _ => usage(),
    };
    if let Err(e) = result {
        eprintln!("izzydb_runner error: {e}");
        std::process::exit(1);
    }
}
