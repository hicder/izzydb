//! Little-endian f32/u32/u64 slice codecs.

use std::borrow::Cow;
use izzydb_core::config::VectorStorageDtype;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::simd::{f16_bits_to_f32, f32_to_f16_bits};


/// Encode `vals` as raw little-endian `f32` bytes (no header).
pub fn encode_f32_slice(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    write_f32_le(vals, &mut out);
    out
}

/// Encode `vals` as raw little-endian IEEE-754 binary16 (`f16`) bytes (no header).
pub fn encode_f16_slice(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    write_f16_le(vals, &mut out);
    out
}

/// Decode `dim` little-endian `f32` values from `bytes`.
pub fn decode_f32_slice(bytes: &[u8], dim: usize) -> Result<Vec<f32>> {
    read_f32_le(bytes, dim)
}

/// Decode `dim` little-endian IEEE-754 binary16 (`f16`) values from `bytes` into `f32`.
pub fn decode_f16_slice(bytes: &[u8], dim: usize) -> Result<Vec<f32>> {
    let expected = dim * 2;
    if bytes.len() != expected {
        return Err(TreeError::CorruptedData(format!(
            "f16 slice expected {expected} bytes, got {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(dim);
    for chunk in bytes.as_chunks::<2>().0 {
        out.push(f16_bits_to_f32(u16::from_le_bytes(*chunk)));
    }
    Ok(out)
}

/// Decode little-endian `f32` values from `bytes` directly into `dst`.
#[inline]
pub fn decode_f32_into(bytes: &[u8], dst: &mut [f32]) -> Result<()> {
    let expected = dst.len() * 4;
    if bytes.len() != expected {
        return Err(TreeError::CorruptedData(format!(
            "f32 slice expected {expected} bytes, got {}",
            bytes.len()
        )));
    }
    #[cfg(target_endian = "little")]
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
        dst.copy_from_slice(slice);
        return Ok(());
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    for (out, &chunk) in dst.iter_mut().zip(chunks.iter()) {
        *out = f32::from_le_bytes(chunk);
    }
    Ok(())
}

/// Decode little-endian IEEE-754 binary16 (`f16`) values from `bytes` into `f32` `dst`.
#[inline]
pub fn decode_f16_into(bytes: &[u8], dst: &mut [f32]) -> Result<()> {
    let expected = dst.len() * 2;
    if bytes.len() != expected {
        return Err(TreeError::CorruptedData(format!(
            "f16 slice expected {expected} bytes, got {}",
            bytes.len()
        )));
    }
    for (out, chunk) in dst.iter_mut().zip(bytes.as_chunks::<2>().0.iter()) {
        *out = f16_bits_to_f32(u16::from_le_bytes(*chunk));
    }
    Ok(())
}

/// Decode `dim` little-endian stored vector components in `dtype` encoding into `f32`.
#[inline]
pub fn decode_vector_storage_slice(
    bytes: &[u8],
    dtype: VectorStorageDtype,
    dim: usize,
) -> Result<Vec<f32>> {
    match dtype {
        VectorStorageDtype::F32 => decode_f32_slice(bytes, dim),
        VectorStorageDtype::F16 => decode_f16_slice(bytes, dim),
    }
}

/// Decode a little-endian stored vector in `dtype` encoding directly into `f32` `dst`.
#[inline]
pub fn decode_vector_storage_into(
    bytes: &[u8],
    dtype: VectorStorageDtype,
    dst: &mut [f32],
) -> Result<()> {
    match dtype {
        VectorStorageDtype::F32 => decode_f32_into(bytes, dst),
        VectorStorageDtype::F16 => decode_f16_into(bytes, dst),
    }
}

/// Decode one leaf factor (`f32` when `f32_mode`, else `f16`) at `slot` from a padded
/// little-endian byte slice.
#[inline]
pub fn read_leaf_factor(bytes: &[u8], f32_mode: bool, slot: usize) -> f32 {
    if f32_mode {
        let off = slot * 4;
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
    } else {
        let off = slot * 2;
        f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
    }
}

/// Borrow `bytes` directly as `&[f32]` on little-endian hosts when 4-byte aligned,
/// falling back to decoding into an owned `Vec<f32>`.
#[inline]
pub fn borrow_f32_slice<'a>(bytes: &'a [u8], dim: usize) -> Result<Cow<'a, [f32]>> {
    let expected = dim * 4;
    if bytes.len() != expected {
        return Err(TreeError::CorruptedData(format!(
            "vector payload expected {expected} bytes, got {}",
            bytes.len()
        )));
    }
    #[cfg(target_endian = "little")]
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
        return Ok(Cow::Borrowed(slice));
    }
    Ok(Cow::Owned(read_f32_le(bytes, dim)?))
}

#[inline]
pub(super) fn write_f16_le(slice: &[f32], out: &mut Vec<u8>) {
    out.reserve(slice.len() * 2);
    for &v in slice {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
}

#[inline]
pub(super) fn write_f32_le(slice: &[f32], out: &mut Vec<u8>) {
    #[cfg(target_endian = "little")]
    {
        out.extend_from_slice(bytemuck::cast_slice(slice));
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in slice {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

#[inline]
pub(super) fn write_u32_le(slice: &[u32], out: &mut Vec<u8>) {
    #[cfg(target_endian = "little")]
    {
        out.extend_from_slice(bytemuck::cast_slice(slice));
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in slice {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

#[inline]
pub(super) fn write_u64_le(slice: &[u64], out: &mut Vec<u8>) {
    #[cfg(target_endian = "little")]
    {
        out.extend_from_slice(bytemuck::cast_slice(slice));
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in slice {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

#[inline]
pub(super) fn read_f32_le(bytes: &[u8], len: usize) -> Result<Vec<f32>> {
    let expected = len * 4;
    if bytes.len() != expected {
        return Err(TreeError::CorruptedData(format!(
            "f32 slice expected {expected} bytes, got {}",
            bytes.len()
        )));
    }
    #[cfg(target_endian = "little")]
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
        return Ok(slice.to_vec());
    }
    let mut out = Vec::with_capacity(len);
    let (chunks, _) = bytes.as_chunks::<4>();
    for &chunk in chunks {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

#[inline]
pub(super) fn read_u32_le(bytes: &[u8], len: usize) -> Result<Vec<u32>> {
    let expected = len * 4;
    if bytes.len() != expected {
        return Err(TreeError::CorruptedData(format!(
            "u32 slice expected {expected} bytes, got {}",
            bytes.len()
        )));
    }
    #[cfg(target_endian = "little")]
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, u32>(bytes) {
        return Ok(slice.to_vec());
    }
    let mut out = Vec::with_capacity(len);
    let (chunks, _) = bytes.as_chunks::<4>();
    for &chunk in chunks {
        out.push(u32::from_le_bytes(chunk));
    }
    Ok(out)
}

#[inline]
pub(super) fn read_u64_le(bytes: &[u8], len: usize) -> Result<Vec<u64>> {
    let expected = len * 8;
    if bytes.len() != expected {
        return Err(TreeError::CorruptedData(format!(
            "u64 slice expected {expected} bytes, got {}",
            bytes.len()
        )));
    }
    #[cfg(target_endian = "little")]
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, u64>(bytes) {
        return Ok(slice.to_vec());
    }
    let mut out = Vec::with_capacity(len);
    let (chunks, _) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        out.push(u64::from_le_bytes(chunk));
    }
    Ok(out)
}
