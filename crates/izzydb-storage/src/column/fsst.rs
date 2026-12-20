//! Chunk-scoped FSST (Fast Static Symbol Table) codec for `cf_columns` string blocks.
//!
//! Binary format (version 1), owned by IzzyDB independent of the `fsst` crate internals:
//! ```text
//! [version: u8 = 1]
//! [n_symbols: u8]               // 0..=255
//! [reserved: u16 = 0]
//! [lengths: n_symbols * u8]     // each in 1..=8, in FSST code order
//! [symbols: n_symbols * u64 LE] // little-endian padded 8-byte symbols
//! ```
//!
//! A table is immutable once written: unseen bytes on in-place updates fall back to the
//! `0xFF` escape code, so the RocksDB merge operator never needs to read a table.

use std::fmt;
use std::sync::OnceLock;

use fsst::{Compressor, Symbol};
use izzydb_core::error::{Result, TreeError};

/// Version byte stored at the start of every `ColumnFsstTable` blob.
pub const COLUMN_FSST_VERSION: u8 = 1;
/// Header length of a serialized [`ColumnFsstTable`] (version, count, reserved).
const FSST_HEADER_LEN: usize = 4;
/// Maximum number of symbols in an FSST table (code `255` is the escape code).
pub const MAX_FSST_SYMBOLS: usize = 255;

/// Immutable chunk FSST symbol table shared by up to 256 `String` blocks (65,536 rows).
///
/// ```text
/// let table = ColumnFsstTable::train(&[b"https://example.com/a/b/c".as_slice(), b"https://example.com/a/b/d".as_slice()]);
/// let compressed = table.compress(b"https://example.com/a/b/c");
/// let mut scratch = Vec::new();
/// assert_eq!(table.decompress_into(&compressed, &mut scratch)?, "https://example.com/a/b/c");
/// let parsed = ColumnFsstTable::parse(&table.encode())?;
/// assert_eq!(parsed.n_symbols(), table.n_symbols());
/// ```
pub struct ColumnFsstTable {
    /// Symbol payloads indexed by FSST code; only the first `n_symbols` are populated.
    symbols: [Symbol; 255],
    /// Length (`1..=8`) of each populated symbol, indexed by FSST code.
    lengths: [u8; 255],
    /// Number of populated symbols (`0..=255`); code `255` is always the escape code.
    n_symbols: u8,
    /// Lazily rebuilt compressor for encoding (point updates and compressed-literal
    /// equality probes). Decompression only needs `symbols`/`lengths`, so tables loaded
    /// purely for reads do not pay for the compressor lookup structures.
    compressor: OnceLock<Compressor>,
}

impl fmt::Debug for ColumnFsstTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColumnFsstTable")
            .field("n_symbols", &self.n_symbols)
            .finish_non_exhaustive()
    }
}

fn fsst_corrupt(msg: impl Into<String>) -> TreeError {
    TreeError::CorruptedData(format!("ColumnFsstTable {}", msg.into()))
}

/// Validate FSST symbol-length ordering exactly as `fsst::Compressor::rebuild_from`
/// requires (multi-byte symbols in non-decreasing length order, then 1-byte symbols),
/// so parsing a malformed blob returns an error instead of panicking downstream.
fn validate_symbol_order(lengths: &[u8]) -> Result<()> {
    let mut expected = 2u8;
    let mut seen_one = false;
    for &len in lengths {
        if seen_one {
            if len != 1 {
                return Err(fsst_corrupt("symbol lengths break FSST code ordering"));
            }
        } else if len == 1 {
            seen_one = true;
        } else {
            if len < expected {
                return Err(fsst_corrupt("symbol lengths break FSST code ordering"));
            }
            expected = len;
        }
    }
    Ok(())
}

impl ColumnFsstTable {
    /// Train a table on `samples` (deterministic given the same sample set).
    pub fn train(samples: &[&[u8]]) -> Self {
        let owned: Vec<&[u8]> = samples.to_vec();
        let compressor = Compressor::train(&owned);
        let n = compressor.n_symbols();
        let mut symbols = [Symbol::ZERO; 255];
        let mut lengths = [0u8; 255];
        symbols[..n].copy_from_slice(compressor.symbol_table());
        lengths[..n].copy_from_slice(compressor.symbol_lengths());
        let cell = OnceLock::new();
        let _ = cell.set(compressor);
        Self {
            symbols,
            lengths,
            n_symbols: n as u8,
            compressor: cell,
        }
    }

    /// Parse and validate a serialized table. Rejects bad versions, truncated or trailing
    /// bytes, symbol lengths outside `1..=8`, non-zero symbol padding, duplicate symbols,
    /// and length orderings the `fsst` crate would reject with a panic.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < FSST_HEADER_LEN {
            return Err(fsst_corrupt("header truncated"));
        }
        if bytes[0] != COLUMN_FSST_VERSION {
            return Err(fsst_corrupt(format!("unsupported version: {}", bytes[0])));
        }
        let reserved = u16::from_le_bytes([bytes[2], bytes[3]]);
        if reserved != 0 {
            return Err(fsst_corrupt("reserved bytes non-zero"));
        }
        let n = bytes[1] as usize;
        let expected_len = FSST_HEADER_LEN + n + n * 8;
        if bytes.len() != expected_len {
            return Err(fsst_corrupt(format!(
                "length {} != expected {expected_len} for {n} symbols",
                bytes.len()
            )));
        }
        let lengths_slice = &bytes[FSST_HEADER_LEN..FSST_HEADER_LEN + n];
        let mut lengths = [0u8; 255];
        lengths[..n].copy_from_slice(lengths_slice);
        for &len in lengths_slice {
            if !(1..=8).contains(&len) {
                return Err(fsst_corrupt(format!("symbol length {len} outside 1..=8")));
            }
        }
        validate_symbol_order(lengths_slice)?;
        let mut symbols = [Symbol::ZERO; 255];
        let mut seen = std::collections::HashSet::with_capacity(n);
        for code in 0..n {
            let off = FSST_HEADER_LEN + n + code * 8;
            let raw = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
            let len = lengths[code] as usize;
            let raw_bytes = raw.to_le_bytes();
            if raw_bytes[len..].iter().any(|&b| b != 0) {
                return Err(fsst_corrupt(format!(
                    "symbol {code} has non-zero padding beyond its length"
                )));
            }
            if !seen.insert((raw, len)) {
                return Err(fsst_corrupt(format!("duplicate symbol at code {code}")));
            }
            symbols[code] = Symbol::from_slice(&raw_bytes);
        }
        Ok(Self {
            symbols,
            lengths,
            n_symbols: n as u8,
            compressor: OnceLock::new(),
        })
    }

    /// Serialize this table into its binary representation.
    pub fn encode(&self) -> Vec<u8> {
        let n = self.n_symbols as usize;
        let mut buf = Vec::with_capacity(FSST_HEADER_LEN + n + n * 8);
        buf.push(COLUMN_FSST_VERSION);
        buf.push(self.n_symbols);
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&self.lengths[..n]);
        for &sym in &self.symbols[..n] {
            buf.extend_from_slice(&sym.to_u64().to_le_bytes());
        }
        buf
    }

    /// Number of populated symbols (excluding the escape code).
    #[inline]
    pub fn n_symbols(&self) -> usize {
        self.n_symbols as usize
    }

    /// Approximate in-memory footprint in bytes (used by the bounded cache). Includes an
    /// allowance for the compressor lookup structures once they have been built.
    pub fn byte_size(&self) -> usize {
        let n = self.n_symbols as usize;
        let base = FSST_HEADER_LEN + n + n * 8 + 255 * 8 + 255;
        let compressor = if self.compressor.get().is_some() {
            // `codes_two_byte` (65,536 codes) plus the lossy perfect-hash table.
            256 * 1024
        } else {
            0
        };
        base + compressor
    }

    fn compressor(&self) -> &Compressor {
        self.compressor.get_or_init(|| {
            Compressor::rebuild_from(
                &self.symbols[..self.n_symbols as usize],
                &self.lengths[..self.n_symbols as usize],
            )
        })
    }

    /// Compress `input`, returning the FSST code bytes. Unseen substrings fall back to
    /// escape codes; the table is never modified.
    pub fn compress(&self, input: &[u8]) -> Vec<u8> {
        self.compressor().compress(input)
    }

    /// Compress `input` into `out`, clearing `out` first.
    pub fn compress_into(&self, input: &[u8], out: &mut Vec<u8>) {
        out.clear();
        if input.is_empty() {
            return;
        }
        // Worst case is all escapes (2 bytes per input byte); `+ 7` covers the
        // compressor's speculative two-byte write at the tail.
        let needed = input.len().saturating_mul(2).saturating_add(7);
        if out.capacity() < needed {
            out.reserve(needed);
        }
        // SAFETY: `out` has at least `needed` spare capacity at `input.len() * 2 + 7`,
        // which bounds the compressed output.
        let written = unsafe { self.compressor().compress_into(input, out.spare_capacity_mut()) };
        // SAFETY: `written` bytes of `out` were just initialized by the compressor.
        unsafe { out.set_len(written) };
    }

    /// Decode `compressed` into the caller-owned `scratch` buffer and return it as `&str`.
    ///
    /// Validates every code and the escape structure while decoding, and validates
    /// the result as UTF-8.
    pub fn decompress_into<'s>(
        &self,
        compressed: &[u8],
        scratch: &'s mut Vec<u8>,
    ) -> Result<&'s str> {
        let bytes = self.decompress_bytes_into(compressed, scratch)?;
        std::str::from_utf8(bytes)
            .map_err(|e| fsst_corrupt(format!("decompressed bytes invalid utf8: {e}")))
    }

    /// Decode `compressed` into `scratch` without UTF-8 validation, returning the
    /// decoded bytes. Validates every code and the escape structure while decoding.
    pub fn decompress_bytes_into<'s>(
        &self,
        compressed: &[u8],
        scratch: &'s mut Vec<u8>,
    ) -> Result<&'s [u8]> {
        self.decode_into_scratch(compressed, scratch)?;
        Ok(scratch.as_slice())
    }

    /// Compare the decompression of `compressed` against `target` lexicographically,
    /// without materializing the decompression.
    ///
    /// Equality must be against the decoded bytes, so this walks `compressed` symbol
    /// by symbol in registers and returns at the first differing byte; a mismatch is
    /// an ordering result, while corruption (an out-of-range code or truncated
    /// escape) encountered *before* that first difference is an error. As with the
    /// raw `ColumnBlockView::get_str` comparisons, UTF-8 is not validated, and codes
    /// after the first difference are never inspected.
    #[inline]
    pub fn cmp_compressed_to_bytes(
        &self,
        compressed: &[u8],
        target: &[u8],
    ) -> Result<std::cmp::Ordering> {
        use std::cmp::Ordering;
        let n = self.n_symbols as usize;
        let mut pos = 0usize;
        let mut i = 0usize;
        while i < compressed.len() {
            let code = compressed[i];
            if code == 255 {
                if i + 1 >= compressed.len() {
                    return Err(fsst_corrupt("truncated escape code in compressed bytes"));
                }
                if pos >= target.len() {
                    return Ok(Ordering::Greater);
                }
                let lit = compressed[i + 1];
                match lit.cmp(&target[pos]) {
                    Ordering::Equal => {}
                    ord => return Ok(ord),
                }
                pos += 1;
                i += 2;
                continue;
            }
            if (code as usize) >= n {
                return Err(fsst_corrupt(format!(
                    "compressed code {code} out of range for {n} symbols"
                )));
            }
            if pos >= target.len() {
                return Ok(Ordering::Greater);
            }
            // SAFETY: `code < n <= 255 <= symbols/lengths length`, checked above;
            // populated lengths are in `1..=8` by `parse`/`train` construction.
            let (len, sym) = unsafe {
                (
                    *self.lengths.get_unchecked(code as usize) as usize,
                    self.symbols.get_unchecked(code as usize).to_u64(),
                )
            };
            let rem = target.len() - pos;
            if rem >= 8 {
                // SAFETY: `rem >= 8`, so the 8-byte read stays inside `target`.
                let tgt = unsafe {
                    std::ptr::read_unaligned(target.as_ptr().add(pos) as *const u64)
                };
                let mask = u64::MAX >> ((8 - len) * 8);
                let s_masked = sym & mask;
                let t_masked = tgt & mask;
                if s_masked != t_masked {
                    return Ok(s_masked.to_be().cmp(&t_masked.to_be()));
                }
            } else {
                let sym_bytes = sym.to_le_bytes();
                let cmp_len = len.min(rem);
                match sym_bytes[..cmp_len].cmp(&target[pos..pos + cmp_len]) {
                    Ordering::Equal => {}
                    ord => return Ok(ord),
                }
                if cmp_len < len {
                    // Target exhausted inside this symbol; more decoded bytes remain.
                    return Ok(Ordering::Greater);
                }
            }
            pos += len;
            i += 1;
        }
        Ok(pos.cmp(&target.len()))
    }

    /// Single-pass validated decode of `compressed` into `scratch`.
    ///
    /// Unlike the `fsst` crate's decoder (which panics on out-of-range codes), this
    /// checks every code as it goes and leaves `scratch` empty on error. Capacity is
    /// reserved for the worst case (`8 * compressed.len() + 8` bytes: every code is
    /// an 8-byte symbol, plus room for the final full-width store).
    fn decode_into_scratch(&self, compressed: &[u8], scratch: &mut Vec<u8>) -> Result<usize> {
        scratch.clear();
        if compressed.is_empty() {
            return Ok(0);
        }
        let needed = compressed.len().saturating_mul(8).saturating_add(8);
        if scratch.capacity() < needed {
            scratch.reserve(needed);
        }
        let n = self.n_symbols as usize;
        let mut i = 0usize;
        // SAFETY: `scratch` has at least `needed` spare capacity (see above). Each
        // symbol store writes 8 bytes at `out_ptr`; before the last code at most
        // `8 * (compressed.len() - 1)` bytes have been advanced past, so the store
        // stays inside the reservation. `scratch.len()` is set only on success, so
        // error returns leave it empty at length 0.
        unsafe {
            let spare = scratch.spare_capacity_mut();
            let out_begin = spare.as_mut_ptr().cast::<u8>();
            let mut out_ptr = out_begin;
            while i < compressed.len() {
                let code = compressed[i];
                if code == 255 {
                    if i + 1 >= compressed.len() {
                        return Err(fsst_corrupt("truncated escape code in compressed bytes"));
                    }
                    out_ptr.write(compressed[i + 1]);
                    out_ptr = out_ptr.add(1);
                    i += 2;
                } else if (code as usize) >= n {
                    return Err(fsst_corrupt(format!(
                        "compressed code {code} out of range for {n} symbols"
                    )));
                } else {
                    // SAFETY: `code < n <= 255`, checked just above.
                    let sym = self.symbols.get_unchecked(code as usize).to_u64();
                    let len = *self.lengths.get_unchecked(code as usize) as usize;
                    out_ptr.cast::<u64>().write_unaligned(sym);
                    out_ptr = out_ptr.add(len);
                    i += 1;
                }
            }
            let written = out_ptr as usize - out_begin as usize;
            scratch.set_len(written);
            Ok(written)
        }
    }

    /// Decode `compressed` into a fresh byte vector (validating codes first, no UTF-8
    /// requirement on the result).
    pub fn decompress_to_vec(&self, compressed: &[u8]) -> Result<Vec<u8>> {
        let mut scratch = Vec::new();
        self.decode_into_scratch(compressed, &mut scratch)?;
        Ok(scratch)
    }

    /// Decode `compressed` into an owned `String` (validating codes and UTF-8 first).
    pub fn decompress_string(&self, compressed: &[u8]) -> Result<String> {
        let mut scratch = Vec::new();
        Ok(self.decompress_into(compressed, &mut scratch)?.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_table() -> ColumnFsstTable {
        let owned: Vec<String> = (0..50)
            .map(|i| format!("https://example.com/users/{i}/documents/report-final.pdf"))
            .collect();
        let samples: Vec<&[u8]> = owned.iter().map(|s| s.as_bytes()).collect();
        ColumnFsstTable::train(&samples)
    }

    #[test]
    fn fsst_table_roundtrip_and_parse() {
        let table = sample_table();
        assert!(table.n_symbols() > 0);
        for s in [
            "https://example.com/users/7/documents/report-final.pdf",
            "",
            "a",
            "completely unseen \\u{1f600} bytes here",
            "https://example.com/users/7/documents/report-final.pdf",
        ] {
            let compressed = table.compress(s.as_bytes());
            let mut scratch = Vec::new();
            assert_eq!(table.decompress_into(&compressed, &mut scratch).unwrap(), s);
            assert_eq!(table.decompress_string(&compressed).unwrap(), s);
        }
        // Deterministic: compressing the same literal twice yields identical bytes,
        // which is what makes compressed-byte equality pushdown valid.
        let a = table.compress(b"https://example.com/users/7/documents/report-final.pdf");
        let b = table.compress(b"https://example.com/users/7/documents/report-final.pdf");
        assert_eq!(a, b);

        let bytes = table.encode();
        assert!(bytes.len() <= 4 + 255 + 255 * 8);
        let parsed = ColumnFsstTable::parse(&bytes).unwrap();
        assert_eq!(parsed.n_symbols(), table.n_symbols());
        assert_eq!(parsed.encode(), bytes);
        let compressed = parsed.compress(b"https://example.com/users/3/documents/x.pdf");
        assert_eq!(
            parsed.decompress_string(&compressed).unwrap(),
            "https://example.com/users/3/documents/x.pdf"
        );
    }

    #[test]
    fn fsst_table_rejects_corruption() {
        let table = sample_table();
        let good = table.encode();
        assert!(ColumnFsstTable::parse(&[]).is_err());
        let mut bad = good.clone();
        bad[0] = 9;
        assert!(ColumnFsstTable::parse(&bad).is_err());
        let mut bad = good.clone();
        bad[2] = 1;
        assert!(ColumnFsstTable::parse(&bad).is_err());
        let mut bad = good.clone();
        bad.pop();
        assert!(ColumnFsstTable::parse(&bad).is_err());
        let mut bad = good.clone();
        bad.push(0);
        assert!(ColumnFsstTable::parse(&bad).is_err());
        if table.n_symbols() > 0 {
            let mut bad = good.clone();
            bad[4] = 9; // first symbol length out of 1..=8
            assert!(ColumnFsstTable::parse(&bad).is_err());
            let mut bad = good.clone();
            bad[4] = 0;
            assert!(ColumnFsstTable::parse(&bad).is_err());
        }
        // Truncated escape and out-of-range code must error, not panic.
        assert!(table.decompress_to_vec(&[255]).is_err());
        assert!(table.decompress_to_vec(&[254]).is_err());
    }

    #[test]
    fn fsst_table_empty_and_escape_heavy() {
        let empty = ColumnFsstTable::train(&[]);
        let compressed = empty.compress(b"hello");
        assert_eq!(empty.decompress_string(&compressed).unwrap(), "hello");
        let parsed = ColumnFsstTable::parse(&empty.encode()).unwrap();
        assert_eq!(
            parsed
                .decompress_string(&parsed.compress(b"hello"))
                .unwrap(),
            "hello"
        );

        // Random-ish bytes against a table trained on unrelated text exercise escapes.
        let table = sample_table();
        let raw: Vec<u8> = (0u8..=255).collect();
        let compressed = table.compress(&raw);
        // Not asserted equal as text (raw is not valid UTF-8); bytes must round-trip.
        assert_eq!(table.decompress_to_vec(&compressed).unwrap(), raw);
    }

    #[test]
    fn fsst_cmp_compressed_matches_decompressed_cmp() {
        let tables = [sample_table(), ColumnFsstTable::train(&[])];
        let strings: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"a".to_vec(),
            b"ab".to_vec(),
            b"abc".to_vec(),
            b"abcd".to_vec(),
            b"abcde".to_vec(),
            b"abcdefg".to_vec(),
            b"abcdefgh".to_vec(),
            b"abcdefghi".to_vec(),
            b"https://example.com/users/7/documents/report-final.pdf".to_vec(),
            "ωμέγα-🚀-café".as_bytes().to_vec(),
            vec![0u8, 1, 0xFF, b'x'],
            (0u8..=255).collect(),
        ];
        for table in &tables {
            for s in &strings {
                let compressed = table.compress(s);
                // compress_into / decompress_bytes_into agree with compress/decompress.
                let mut buf = vec![9u8; 3];
                table.compress_into(s, &mut buf);
                assert_eq!(&buf, &compressed);
                let mut scratch = Vec::new();
                assert_eq!(
                    table.decompress_bytes_into(&compressed, &mut scratch).unwrap(),
                    s.as_slice()
                );
                let mut decoded_scratch = Vec::new();
                let _ = table.decode_into_scratch(&[], &mut decoded_scratch).unwrap();
                assert!(decoded_scratch.is_empty());

                // Candidate targets probe lengths around the 8-byte masked-compare
                // tail, prefixes, extensions, and first-difference positions.
                let mut targets: Vec<Vec<u8>> = vec![
                    b"".to_vec(),
                    b"a".to_vec(),
                    b"ab".to_vec(),
                    b"abc".to_vec(),
                    b"abd".to_vec(),
                    b"abcd".to_vec(),
                    b"abcde".to_vec(),
                    b"abcdef".to_vec(),
                    b"abcdefg".to_vec(),
                    b"abcdefgh".to_vec(),
                    b"abcdefghi".to_vec(),
                    b"abcdefghx".to_vec(),
                    b"https://example.com/users/7/documents/report-final.pdf".to_vec(),
                    b"https://example.com/users/7/documents/report-final.pd".to_vec(),
                    b"https://example.com/users/7/documents/report-final.pdx".to_vec(),
                    b"https://example.com/users/8/documents/report-final.pdf".to_vec(),
                    "ωμέγα-🚀-café".as_bytes().to_vec(),
                    "ωμέγα-🚀-caf".as_bytes().to_vec(),
                    "ωμέγα-🚀-cafX".as_bytes().to_vec(),
                    vec![0u8, 1, 0xFF, b'x'],
                    vec![0u8, 1, 0xFF, b'y'],
                    vec![0u8, 1],
                    vec![1u8],
                    (0u8..=255).collect(),
                ];
                // Also probe every strict prefix and one-byte extension of `s`.
                for cut in 0..=s.len() {
                    targets.push(s[..cut].to_vec());
                }
                if let Some((&last, head)) = s.split_last() {
                    let mut ext = head.to_vec();
                    ext.push(last ^ 1);
                    targets.push(ext);
                    let mut longer = s.clone();
                    longer.push(b'!');
                    targets.push(longer);
                }
                for target in &targets {
                    let got = table.cmp_compressed_to_bytes(&compressed, target).unwrap();
                    let want = s.as_slice().cmp(target.as_slice());
                    assert_eq!(
                        got, want,
                        "cmp mismatch for s={s:?} target={target:?} compressed={compressed:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn fsst_cmp_compressed_rejects_corruption() {
        // Empty table: every non-escape code is out of range, escapes are the only
        // valid codes — ideal for crafting corrupt streams.
        let table = ColumnFsstTable::train(&[]);
        assert_eq!(table.n_symbols(), 0);
        // Out-of-range code and truncated escape error instead of panicking.
        assert!(table.cmp_compressed_to_bytes(&[0], b"").is_err());
        assert!(table.cmp_compressed_to_bytes(&[254], b"a").is_err());
        assert!(table.cmp_compressed_to_bytes(&[255], b"a").is_err());
        assert!(table.cmp_compressed_to_bytes(&[255], b"").is_err());
        // Corruption after a matching prefix is still reached and reported.
        assert!(table.cmp_compressed_to_bytes(&[255, b'a', 0], b"a").is_err());
        assert!(table.cmp_compressed_to_bytes(&[255, b'a', 255], b"a").is_err());
        // Single-pass decode agrees.
        assert!(table.decompress_bytes_into(&[0], &mut Vec::new()).is_err());
        assert!(table.decompress_bytes_into(&[255], &mut Vec::new()).is_err());
        let mut scratch = vec![1u8, 2, 3];
        assert!(table.decompress_into(&[255, b'a', 0], &mut scratch).is_err());
        assert!(scratch.is_empty(), "scratch must stay empty on decode error");
        // compress_into on empty input clears the output.
        let mut out = vec![1u8, 2];
        table.compress_into(b"", &mut out);
        assert!(out.is_empty());
    }
}
