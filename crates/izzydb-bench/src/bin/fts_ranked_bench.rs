//! Full-text match ordered by an integer attribute: top-k documents by `comment_count DESC`
//! among those whose `body` matches a popular and/or rare term.
//!
//! The dataset is a Parquet file that is generated on the first run and reused afterwards.
//! The collection is vectorless and loaded with `bulk_import`.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow_array::builder::{Int64Builder, StringBuilder, UInt64Builder};
use arrow_array::{Array, Int64Array, RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use izzydb::{
    AttributeType, Collection, CollectionConfig, DocId, Filter, FullTextSearchConfig, OrderBySpec,
    ScalarValue,
};
use izzydb_bulk::{BulkImportConfig, bulk_import};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rand::rngs::SmallRng;
use rand::seq::IndexedRandom;
use rand::{Rng, SeedableRng};
use tempfile::TempDir;

const DEFAULT_ROWS: usize = 10_000_000;
const TOP_K: usize = 250;
const SEED: u64 = 42;
const BATCH_ROWS: usize = 65_536;

/// Each of these terms appears in a document independently with probability `POPULAR_FRACTION`.
const POPULAR_TERMS: [&str; 3] = ["popularalpha", "popularbravo", "popularcharlie"];
const POPULAR_FRACTION: f64 = 0.99;
/// Each of these terms appears in a document independently with probability `RARE_FRACTION`.
const RARE_TERMS: [&str; 3] = ["raredelta", "rareecho", "rarefoxtrot"];
const RARE_FRACTION: f64 = 0.01;

const FILLER_VOCAB_SIZE: usize = 20_000;
const MIN_FILLER_WORDS: usize = 50;
const MAX_FILLER_WORDS: usize = 150;

const COMMENT_COUNT_MIN: i64 = -1_000;
const COMMENT_COUNT_MAX: i64 = 1_000;

/// Which of a case's terms a document must contain.
#[derive(Clone, Copy)]
enum Match {
    Any,
    All,
}

struct Case {
    label: &'static str,
    mode: Match,
    terms: &'static [&'static str],
}

const CASES: [Case; 6] = [
    Case {
        label: "popular",
        mode: Match::Any,
        terms: &["popularalpha"],
    },
    Case {
        label: "rare",
        mode: Match::Any,
        terms: &["raredelta"],
    },
    Case {
        label: "popular OR rare",
        mode: Match::Any,
        terms: &["popularalpha", "raredelta"],
    },
    Case {
        label: "popular AND rare",
        mode: Match::All,
        terms: &["popularalpha", "raredelta"],
    },
    Case {
        label: "3 rare OR",
        mode: Match::Any,
        terms: &RARE_TERMS,
    },
    Case {
        label: "3 popular + 3 rare OR",
        mode: Match::Any,
        terms: &[
            "popularalpha",
            "popularbravo",
            "popularcharlie",
            "raredelta",
            "rareecho",
            "rarefoxtrot",
        ],
    },
];

impl Case {
    fn filter(&self) -> Filter {
        let attr = "body".to_string();
        let query = self.terms.join(" ").into();
        match self.mode {
            Match::Any => Filter::ContainsAnyToken {
                attr,
                query,
                last_as_prefix: false,
            },
            Match::All => Filter::ContainsAllTokens {
                attr,
                query,
                last_as_prefix: false,
            },
        }
    }

    /// `present` has one bit per entry of `POPULAR_TERMS` followed by `RARE_TERMS`.
    fn mask(&self) -> u8 {
        self.terms.iter().fold(0, |m, t| {
            let bit = POPULAR_TERMS
                .iter()
                .chain(&RARE_TERMS)
                .position(|x| x == t)
                .expect("case term must be a marker term");
            m | (1 << bit)
        })
    }
}

fn collection_config() -> CollectionConfig {
    CollectionConfig::without_vectors()
        .with_fts_attribute(
            "body",
            AttributeType::String,
            false,
            FullTextSearchConfig::default(),
        )
        .with_attribute("comment_count", AttributeType::Int, true)
}

fn arrow_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new("body", DataType::Utf8, false),
        Field::new("comment_count", DataType::Int64, false),
    ]))
}

/// Writes to a sibling `.tmp` file and renames it, so an interrupted run never leaves a partial
/// file behind to be reused.
fn generate_parquet(path: &Path, rows: usize) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let tmp_path = path.with_extension("parquet.tmp");

    let mut rng = SmallRng::seed_from_u64(SEED);
    let filler: Vec<String> = (0..FILLER_VOCAB_SIZE)
        .map(|i| format!("word{i:05}"))
        .collect();
    let schema = arrow_schema();
    let props = WriterProperties::builder()
        .set_max_row_group_size(BATCH_ROWS)
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(1).unwrap()))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(&tmp_path).unwrap(),
        schema.clone(),
        Some(props),
    )
    .unwrap();

    let mut words: Vec<&str> = Vec::with_capacity(MAX_FILLER_WORDS + 6);
    let mut text = String::new();
    let mut written = 0usize;
    while written < rows {
        let cur = (rows - written).min(BATCH_ROWS);
        let mut id_b = UInt64Builder::with_capacity(cur);
        let mut body_b = StringBuilder::with_capacity(cur, cur * 1_024);
        let mut count_b = Int64Builder::with_capacity(cur);

        for j in 0..cur {
            id_b.append_value((written + j) as u64);

            words.clear();
            let len = rng.random_range(MIN_FILLER_WORDS..=MAX_FILLER_WORDS);
            for _ in 0..len {
                // Squaring skews toward low indexes, so filler term frequencies vary widely.
                let u: f64 = rng.random();
                words.push(&filler[(u * u * FILLER_VOCAB_SIZE as f64) as usize]);
            }
            for (terms, fraction) in [
                (&POPULAR_TERMS, POPULAR_FRACTION),
                (&RARE_TERMS, RARE_FRACTION),
            ] {
                for term in terms {
                    if rng.random_bool(fraction) {
                        let at = rng.random_range(0..=words.len());
                        words.insert(at, term);
                    }
                }
            }
            // Give some documents a term frequency above 1 so BM25 postings are not uniform.
            if rng.random_bool(0.2)
                && let Some(&repeat) = words.choose(&mut rng)
            {
                words.push(repeat);
            }

            text.clear();
            for (i, w) in words.iter().enumerate() {
                if i > 0 {
                    text.push(' ');
                }
                text.push_str(w);
            }
            body_b.append_value(&text);
            count_b.append_value(rng.random_range(COMMENT_COUNT_MIN..=COMMENT_COUNT_MAX));
        }

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(id_b.finish()),
                Arc::new(body_b.finish()),
                Arc::new(count_b.finish()),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        written += cur;
    }
    writer.close().unwrap();
    fs::rename(&tmp_path, path).unwrap();
}

struct GroundTruth {
    /// Number of matching documents per case.
    matches: Vec<u64>,
    /// Expected `(id, comment_count)` hits per case, in result order.
    top: Vec<Vec<(DocId, i64)>>,
}

/// A hit's rank: higher counts sort first, then lower ids. `Reverse` puts the worst retained hit
/// at the root of a `BinaryHeap`.
type WorstFirst = BinaryHeap<Reverse<(i64, Reverse<DocId>)>>;

/// Brute-force the expected results by scanning the Parquet file once.
fn ground_truth(path: &Path) -> GroundTruth {
    let masks: Vec<u8> = CASES.iter().map(Case::mask).collect();
    let mut matches = vec![0u64; CASES.len()];
    let mut heaps: Vec<WorstFirst> = CASES.iter().map(|_| WorstFirst::new()).collect();

    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap())
        .unwrap()
        .with_batch_size(BATCH_ROWS)
        .build()
        .unwrap();
    for batch in reader {
        let batch = batch.unwrap();
        let column = |name: &str| {
            batch
                .column_by_name(name)
                .unwrap_or_else(|| panic!("missing Parquet column {name}"))
                .as_any()
        };
        let ids = column("id").downcast_ref::<UInt64Array>().unwrap();
        let bodies = column("body").downcast_ref::<StringArray>().unwrap();
        let counts = column("comment_count")
            .downcast_ref::<Int64Array>()
            .unwrap();
        for row in 0..ids.len() {
            let mut present = 0u8;
            for word in bodies.value(row).split(' ') {
                if !word.starts_with("word")
                    && let Some(bit) = POPULAR_TERMS
                        .iter()
                        .chain(&RARE_TERMS)
                        .position(|t| *t == word)
                {
                    present |= 1 << bit;
                }
            }
            let key = (counts.value(row), Reverse(ids.value(row)));
            for (c, case) in CASES.iter().enumerate() {
                let hit = match case.mode {
                    Match::Any => present & masks[c] != 0,
                    Match::All => present & masks[c] == masks[c],
                };
                if !hit {
                    continue;
                }
                matches[c] += 1;
                if heaps[c].len() < TOP_K {
                    heaps[c].push(Reverse(key));
                } else if key > heaps[c].peek().unwrap().0 {
                    heaps[c].pop();
                    heaps[c].push(Reverse(key));
                }
            }
        }
    }

    let top = heaps
        .into_iter()
        .map(|h| {
            h.into_sorted_vec()
                .into_iter()
                .map(|Reverse((count, Reverse(id)))| (id, count))
                .collect()
        })
        .collect();
    GroundTruth { matches, top }
}

fn parquet_rows(path: &Path) -> usize {
    ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap())
        .unwrap()
        .metadata()
        .file_metadata()
        .num_rows() as usize
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    entries
        .flatten()
        .map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => dir_size_bytes(&e.path()),
            Ok(m) => m.len(),
            Err(_) => 0,
        })
        .sum()
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// Sends a command to `perf record --control fifo:<ctl>,<ack>` when `PERF_CTL_FIFO` is set, so
/// profiles cover only the timed search loops (not data generation, import, or ground truth).
fn perf_ctl(cmd: &str) {
    use std::io::{Read, Write};
    let Ok(ctl) = std::env::var("PERF_CTL_FIFO") else {
        return;
    };
    let mut f = fs::OpenOptions::new().write(true).open(&ctl).unwrap();
    f.write_all(format!("{cmd}\n").as_bytes()).unwrap();
    if let Ok(ack) = std::env::var("PERF_ACK_FIFO") {
        let mut buf = [0u8; 5];
        let _ = fs::File::open(ack).unwrap().read(&mut buf);
    }
}

fn run_case(col: &Collection, case: &Case, runs: usize, matches: u64, expected: &[(DocId, i64)]) {
    let order = [OrderBySpec::desc("comment_count")];
    let filter = case.filter();
    let search = || col.query_ordered(&order, Some(&filter), TOP_K).unwrap();

    let t_first = Instant::now();
    let first = search();
    let first_ms = t_first.elapsed().as_secs_f64() * 1e3;
    let got: Vec<(DocId, i64)> = first
        .iter()
        .map(|hit| match hit.sort_values.first() {
            Some(ScalarValue::Int(v)) => (hit.id, *v),
            other => panic!("unexpected sort value {other:?}"),
        })
        .collect();
    assert_eq!(
        got, expected,
        "[{}] results differ from the Parquet ground truth",
        case.label
    );

    let mut latencies: Vec<Duration> = Vec::with_capacity(runs);
    perf_ctl("enable");
    let t_total = Instant::now();
    for _ in 0..runs {
        let t0 = Instant::now();
        let res = search();
        latencies.push(t0.elapsed());
        std::hint::black_box(&res);
    }
    let total_s = t_total.elapsed().as_secs_f64();
    perf_ctl("disable");
    latencies.sort_unstable();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let avg_ms = latencies.iter().copied().map(ms).sum::<f64>() / runs as f64;
    let pct = |p: usize| ms(latencies[(runs - 1) * p / 100]);

    println!(
        "  {:22} matches={matches:>8}  first={first_ms:8.2}ms  avg={avg_ms:8.2}ms  p50={:8.2}ms  p95={:8.2}ms  min={:8.2}ms  qps={:7.1}  hits={} count={}..{}",
        case.label,
        pct(50),
        pct(95),
        ms(latencies[0]),
        runs as f64 / total_s,
        got.len(),
        got.first().map_or(0, |h| h.1),
        got.last().map_or(0, |h| h.1),
    );
}

fn main() {
    let mut rows = DEFAULT_ROWS;
    let mut runs = 50usize;
    let mut parquet_arg = None;
    let mut db_dir_arg = None;
    let mut only_case: Option<String> = None;

    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .unwrap_or_else(|| panic!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--rows" => rows = value().parse().expect("invalid --rows integer"),
            "--runs" => runs = value().parse().expect("invalid --runs integer"),
            "--parquet" => parquet_arg = Some(PathBuf::from(value())),
            "--db-dir" => db_dir_arg = Some(PathBuf::from(value())),
            "--case" => only_case = Some(value()),
            other => panic!("unknown argument: {other}"),
        }
    }
    assert!(runs > 0, "--runs must be > 0");

    let parquet_path = parquet_arg
        .unwrap_or_else(|| PathBuf::from(format!("target/bench-data/fts_ranked_{rows}.parquet")));
    if parquet_path.is_file() {
        println!("Reusing Parquet: {}", parquet_path.display());
    } else {
        println!("Generating Parquet: {}", parquet_path.display());
        let t0 = Instant::now();
        generate_parquet(&parquet_path, rows);
        println!("  generated in {:.1}s", t0.elapsed().as_secs_f64());
    }
    let file_rows = parquet_rows(&parquet_path);
    assert_eq!(
        file_rows,
        rows,
        "{} has {file_rows} rows but --rows is {rows}",
        parquet_path.display()
    );
    println!(
        "  rows={rows}, size={:.2} GiB",
        gib(fs::metadata(&parquet_path).unwrap().len())
    );

    // The default database lives next to the Parquet file: the system temp directory is often
    // RAM-backed, which would hide storage costs.
    let temp_dir;
    let db_dir = match db_dir_arg {
        Some(path) => path,
        None => {
            let parent = match parquet_path.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            temp_dir = TempDir::new_in(parent).unwrap();
            temp_dir.path().join("db")
        }
    };
    let cfg = collection_config();
    if db_dir.join("CURRENT").is_file() {
        println!("Reusing collection at {}", db_dir.display());
    } else {
        println!("Bulk importing into {}", db_dir.display());
        let work_dir = db_dir.with_extension("import-work");
        let bcfg = BulkImportConfig::new_vectorless(cfg.clone(), "id", &work_dir);
        let t0 = Instant::now();
        let report = bulk_import(&db_dir, std::slice::from_ref(&parquet_path), bcfg, None).unwrap();
        let secs = t0.elapsed().as_secs_f64();
        let _ = fs::remove_dir_all(&work_dir);
        println!(
            "  bulk_import: {secs:.1}s ({:.0} docs/s), docs={}, segments={}, terms={}, sst_files={}",
            report.docs_imported as f64 / secs,
            report.docs_imported,
            report.segments_created,
            report.terms,
            report.sst_files,
        );
        for (phase, dur) in &report.phase_timings {
            println!("    {phase}: {:.1}s", dur.as_secs_f64());
        }
    }
    println!("  db size={:.2} GiB", gib(dir_size_bytes(&db_dir)));

    let t_truth = Instant::now();
    let truth = ground_truth(&parquet_path);
    println!(
        "Computed ground truth from Parquet in {:.1}s",
        t_truth.elapsed().as_secs_f64()
    );

    let col = Collection::open(&db_dir, cfg).unwrap();
    assert_eq!(
        col.len(),
        rows as u64,
        "collection at {} does not match --rows",
        db_dir.display()
    );

    println!("\n[n={rows}, top_k={TOP_K}, order=comment_count DESC, runs={runs}]");
    for (i, case) in CASES.iter().enumerate() {
        if only_case.as_deref().is_some_and(|c| c != case.label) {
            continue;
        }
        run_case(&col, case, runs, truth.matches[i], &truth.top[i]);
    }
}
