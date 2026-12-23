/// Squared Euclidean distance `sum((a[i] - b[i])^2)` using runtime-dispatched SIMD.
#[inline]
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "l2_squared requires equally sized slices"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            // Safety: checked `avx512f` at runtime; slices have equal length.
            return unsafe { l2_squared_avx512(a, b) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // Safety: checked `avx2` + `fma` at runtime; slices have equal length.
            return unsafe { l2_squared_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon") {
            // Safety: checked `neon` at compile/runtime; slices have equal length.
            return unsafe { l2_squared_neon(a, b) };
        }
    }
    l2_squared_scalar(a, b)
}

/// Inner product `sum(a[i] * b[i])` using runtime-dispatched SIMD.
#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "dot_product requires equally sized slices"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            // Safety: checked `avx512f` at runtime; slices have equal length.
            return unsafe { dot_product_avx512(a, b) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // Safety: checked `avx2` + `fma` at runtime; slices have equal length.
            return unsafe { dot_product_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon") {
            // Safety: checked `neon` at compile/runtime; slices have equal length.
            return unsafe { dot_product_neon(a, b) };
        }
    }
    dot_product_scalar(a, b)
}

/// Squared Euclidean distance between `a` and a little-endian `f32` byte slice `b_bytes`
/// without requiring 4-byte alignment on `b_bytes`.
#[inline]
pub fn l2_squared_bytes(a: &[f32], b_bytes: &[u8]) -> f32 {
    assert_eq!(
        a.len(),
        b_bytes.len() / 4,
        "l2_squared_bytes requires b_bytes to hold exactly one f32 per a element"
    );
    assert!(
        b_bytes.len().is_multiple_of(4),
        "l2_squared_bytes requires a multiple-of-four byte length"
    );
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx512f") {
            // Safety: checked `avx512f` at runtime; `b_bytes.len() == a.len() * 4` and unaligned loads are used.
            return unsafe { l2_squared_bytes_avx512(a, b_bytes) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // Safety: checked `avx2` + `fma` at runtime; `b_bytes.len() == a.len() * 4` and unaligned loads are used.
            return unsafe { l2_squared_bytes_avx2(a, b_bytes) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon") {
            // Safety: checked `neon` at compile/runtime; `b_bytes.len() == a.len() * 4` and unaligned `vld1q_u8` loads are used.
            return unsafe { l2_squared_bytes_neon(a, b_bytes) };
        }
    }
    #[cfg(target_endian = "little")]
    if let Ok(b) = bytemuck::try_cast_slice::<u8, f32>(b_bytes) {
        return l2_squared_scalar(a, b);
    }
    let mut sum = 0.0f32;
    for (&x, &chunk) in a.iter().zip(b_bytes.as_chunks::<4>().0.iter()) {
        let y = f32::from_le_bytes(chunk);
        let d = x - y;
        sum += d * d;
    }
    sum
}

/// Inner product between `a` and a little-endian `f32` byte slice `b_bytes`
/// without requiring 4-byte alignment on `b_bytes`.
#[inline]
pub fn dot_product_bytes(a: &[f32], b_bytes: &[u8]) -> f32 {
    assert_eq!(
        a.len(),
        b_bytes.len() / 4,
        "dot_product_bytes requires b_bytes to hold exactly one f32 per a element"
    );
    assert!(
        b_bytes.len().is_multiple_of(4),
        "dot_product_bytes requires a multiple-of-four byte length"
    );
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx512f") {
            // Safety: checked `avx512f` at runtime; `b_bytes.len() == a.len() * 4` and unaligned loads are used.
            return unsafe { dot_product_bytes_avx512(a, b_bytes) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // Safety: checked `avx2` + `fma` at runtime; `b_bytes.len() == a.len() * 4` and unaligned loads are used.
            return unsafe { dot_product_bytes_avx2(a, b_bytes) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon") {
            // Safety: checked `neon` at compile/runtime; `b_bytes.len() == a.len() * 4` and unaligned `vld1q_u8` loads are used.
            return unsafe { dot_product_bytes_neon(a, b_bytes) };
        }
    }
    #[cfg(target_endian = "little")]
    if let Ok(b) = bytemuck::try_cast_slice::<u8, f32>(b_bytes) {
        return dot_product_scalar(a, b);
    }
    let mut sum = 0.0f32;
    for (&x, &chunk) in a.iter().zip(b_bytes.as_chunks::<4>().0.iter()) {
        let y = f32::from_le_bytes(chunk);
        sum += x * y;
    }
    sum
}

/// Squared Euclidean distance from `a` to each of `count` contiguous `dim`-float vectors in
/// `bs`, writing `count` results into `out`.
///
/// Runtime CPU-feature dispatch happens once per call (not once per centroid), and the AVX-512
/// path evaluates four centroids at a time while reusing the query registers.
#[inline]
pub fn l2_squared_batch(a: &[f32], bs: &[f32], dim: usize, out: &mut [f32]) {
    if dim == 0 || out.is_empty() {
        out.fill(0.0);
        return;
    }
    assert!(
        a.len() >= dim,
        "l2_squared_batch query length {} < dim {dim}",
        a.len()
    );
    let expected = out
        .len()
        .checked_mul(dim)
        .expect("l2_squared_batch output length overflow");
    assert_eq!(
        bs.len(),
        expected,
        "l2_squared_batch requires bs.len() == out.len() * dim"
    );
    // The SIMD kernels read exactly `dim` query elements; ignore any padded tail.
    let a = &a[..dim];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            // Safety: runtime-checked `avx512f`; `bs.len() == out.len() * dim`.
            unsafe { l2_squared_batch_avx512(a, bs, dim, out) };
            return;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            for (dst, b) in out.iter_mut().zip(bs.chunks_exact(dim)) {
                // Safety: runtime-checked `avx2` + `fma`; slices have equal length.
                *dst = unsafe { l2_squared_avx2(a, b) };
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon") {
            for (dst, b) in out.iter_mut().zip(bs.chunks_exact(dim)) {
                // Safety: checked `neon` at compile/runtime; slices have equal length.
                *dst = unsafe { l2_squared_neon(a, b) };
            }
            return;
        }
    }
    for (dst, b) in out.iter_mut().zip(bs.chunks_exact(dim)) {
        *dst = l2_squared_scalar(a, b);
    }
}

/// Inner product of `a` with each of `count` contiguous `dim`-float vectors in `bs`.
#[inline]
pub fn dot_product_batch(a: &[f32], bs: &[f32], dim: usize, out: &mut [f32]) {
    if dim == 0 || out.is_empty() {
        out.fill(0.0);
        return;
    }
    assert!(
        a.len() >= dim,
        "dot_product_batch query length {} < dim {dim}",
        a.len()
    );
    let expected = out
        .len()
        .checked_mul(dim)
        .expect("dot_product_batch output length overflow");
    assert_eq!(
        bs.len(),
        expected,
        "dot_product_batch requires bs.len() == out.len() * dim"
    );
    // The SIMD kernels read exactly `dim` query elements; ignore any padded tail.
    let a = &a[..dim];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            // Safety: runtime-checked `avx512f`; `bs.len() == out.len() * dim`.
            unsafe { dot_product_batch_avx512(a, bs, dim, out) };
            return;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            for (dst, b) in out.iter_mut().zip(bs.chunks_exact(dim)) {
                // Safety: runtime-checked `avx2` + `fma`; slices have equal length.
                *dst = unsafe { dot_product_avx2(a, b) };
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon") {
            for (dst, b) in out.iter_mut().zip(bs.chunks_exact(dim)) {
                // Safety: checked `neon` at compile/runtime; slices have equal length.
                *dst = unsafe { dot_product_neon(a, b) };
            }
            return;
        }
    }
    for (dst, b) in out.iter_mut().zip(bs.chunks_exact(dim)) {
        *dst = dot_product_scalar(a, b);
    }
}

/// Convert an `f32` to IEEE-754 binary16 bits (round-to-nearest-even; finite
/// overflow saturates to the largest finite binary16, matching centroid ranges).
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp_raw = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp_raw == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp_raw - 112; // binary16 biased exponent for normal results
    if e >= 31 {
        return sign | 0x7BFF;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        // Subnormal: include the implicit leading bit and shift into place.
        let m = mant | 0x800000;
        let shift = (126 - exp_raw) as u32;
        let half = 1u32 << (shift - 1);
        let lsb = (m >> shift) & 1;
        return sign | (((m + half - 1 + lsb) >> shift) as u16);
    }
    let rounded = (mant + 0x0FFF + ((mant >> 13) & 1)) >> 13;
    let exp16 = (e as u16) + ((rounded >> 10) as u16);
    if exp16 >= 31 {
        return sign | 0x7BFF;
    }
    sign | (exp16 << 10) | ((rounded as u16) & 0x3FF)
}

/// Convert a non-negative finite `f32` to binary16 bits, rounding **up** when needed so
/// `f16_bits_to_f32(result) >= x` (used for conservative `f_error` factors).
///
/// ```text
/// for x in [0.0f32, 1.0, 0.1, 1234.5] {
///     let h = f32_to_f16_bits_ceil(x);
///     assert!(f16_bits_to_f32(h) >= x);
/// }
/// ```
pub fn f32_to_f16_bits_ceil(x: f32) -> u16 {
    let h = f32_to_f16_bits(x);
    if !x.is_finite() || x <= 0.0 {
        return h;
    }
    if f16_bits_to_f32(h) < x && h < 0x7BFF {
        h + 1
    } else {
        h
    }
}

/// Convert IEEE-754 binary16 bits back to `f32` (exact for all finite values).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalize the mantissa.
        let mut e: i32 = 1;
        let mut m = mant;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        return f32::from_bits(sign | (((e + 112) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// Squared Euclidean distance between `a` and a little-endian IEEE-754 binary16 (`f16`)
/// byte slice `b_bytes` without requiring alignment; `b_bytes.len() == a.len() * 2`.
///
/// ```text
/// let a = [1.0f32, 2.0, 3.0, 4.0];
/// let b: Vec<u8> = [1.0f32, 2.0, 3.0, 5.0]
///     .iter()
///     .flat_map(|x| f32_to_f16_bits(*x).to_le_bytes())
///     .collect();
/// assert!((l2_squared_f16_bytes(&a, &b) - 1.0).abs() < 1e-3);
/// ```
#[inline]
pub fn l2_squared_f16_bytes(a: &[f32], b_bytes: &[u8]) -> f32 {
    assert_eq!(
        a.len(),
        b_bytes.len() / 2,
        "l2_squared_f16_bytes requires b_bytes to hold exactly one f16 per a element"
    );
    assert!(
        b_bytes.len().is_multiple_of(2),
        "l2_squared_f16_bytes requires an even byte length"
    );
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx512f") {
            // Safety: checked `avx512f` at runtime; b_bytes holds 2 B per a element.
            return unsafe { l2_squared_f16_bytes_avx512(a, b_bytes) };
        }
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            // Safety: checked `avx2` + `fma` + `f16c` at runtime; lengths match.
            return unsafe { l2_squared_f16_bytes_avx2(a, b_bytes) };
        }
    }
    let mut sum = 0.0f32;
    for (&x, chunk) in a.iter().zip(b_bytes.as_chunks::<2>().0) {
        let y = f16_bits_to_f32(u16::from_le_bytes(*chunk));
        let d = x - y;
        sum += d * d;
    }
    sum
}

/// Inner product between `a` and a little-endian IEEE-754 binary16 (`f16`) byte slice
/// `b_bytes` without requiring alignment; `b_bytes.len() == a.len() * 2`.
#[inline]
pub fn dot_product_f16_bytes(a: &[f32], b_bytes: &[u8]) -> f32 {
    assert_eq!(
        a.len(),
        b_bytes.len() / 2,
        "dot_product_f16_bytes requires b_bytes to hold exactly one f16 per a element"
    );
    assert!(
        b_bytes.len().is_multiple_of(2),
        "dot_product_f16_bytes requires an even byte length"
    );
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx512f") {
            // Safety: checked `avx512f` at runtime; b_bytes holds 2 B per a element.
            return unsafe { dot_product_f16_bytes_avx512(a, b_bytes) };
        }
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            // Safety: checked `avx2` + `fma` + `f16c` at runtime; lengths match.
            return unsafe { dot_product_f16_bytes_avx2(a, b_bytes) };
        }
    }
    let mut sum = 0.0f32;
    for (&x, chunk) in a.iter().zip(b_bytes.as_chunks::<2>().0) {
        sum += x * f16_bits_to_f32(u16::from_le_bytes(*chunk));
    }
    sum
}

/// Squared Euclidean distance from `a` to each of `count` contiguous `dim`-element `f16`
/// centroids in `bs_f16` (IEEE-754 binary16 bits), writing `count` results into `out`.
///
/// Dispatches SIMD CPU features once per call: AVX-512F evaluates four centroids at a time
/// with `vcvtph2ps`, AVX2+FMA+F16C uses 8-wide conversions, and other targets fall back to
/// scalar decoding.
#[inline]
pub fn l2_squared_batch_f16(a: &[f32], bs_f16: &[u16], dim: usize, out: &mut [f32]) {
    if dim == 0 || out.is_empty() {
        out.fill(0.0);
        return;
    }
    assert!(
        a.len() >= dim,
        "l2_squared_batch_f16 query length {} < dim {dim}",
        a.len()
    );
    let expected = out
        .len()
        .checked_mul(dim)
        .expect("l2_squared_batch_f16 output length overflow");
    assert_eq!(
        bs_f16.len(),
        expected,
        "l2_squared_batch_f16 requires bs_f16.len() == out.len() * dim"
    );
    let a = &a[..dim];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            // Safety: runtime-checked `avx512f`; `bs_f16.len() == out.len() * dim`.
            unsafe { l2_squared_batch_f16_avx512(a, bs_f16, dim, out) };
            return;
        }
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            // Safety: runtime-checked `avx2` + `fma` + `f16c`; lengths match.
            unsafe { l2_squared_batch_f16_avx2(a, bs_f16, dim, out) };
            return;
        }
    }
    for (dst, b) in out.iter_mut().zip(bs_f16.chunks_exact(dim)) {
        let mut sum = 0.0f32;
        for (&x, &h) in a.iter().zip(b.iter()) {
            let d = x - f16_bits_to_f32(h);
            sum += d * d;
        }
        *dst = sum;
    }
}

/// Inner product of `a` with each of `count` contiguous `dim`-element `f16` centroids in
/// `bs_f16` (IEEE-754 binary16 bits), writing `count` results into `out`.
#[inline]
pub fn dot_product_batch_f16(a: &[f32], bs_f16: &[u16], dim: usize, out: &mut [f32]) {
    if dim == 0 || out.is_empty() {
        out.fill(0.0);
        return;
    }
    assert!(
        a.len() >= dim,
        "dot_product_batch_f16 query length {} < dim {dim}",
        a.len()
    );
    let expected = out
        .len()
        .checked_mul(dim)
        .expect("dot_product_batch_f16 output length overflow");
    assert_eq!(
        bs_f16.len(),
        expected,
        "dot_product_batch_f16 requires bs_f16.len() == out.len() * dim"
    );
    let a = &a[..dim];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            // Safety: runtime-checked `avx512f`; `bs_f16.len() == out.len() * dim`.
            unsafe { dot_product_batch_f16_avx512(a, bs_f16, dim, out) };
            return;
        }
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            // Safety: runtime-checked `avx2` + `fma` + `f16c`; lengths match.
            unsafe { dot_product_batch_f16_avx2(a, bs_f16, dim, out) };
            return;
        }
    }
    for (dst, b) in out.iter_mut().zip(bs_f16.chunks_exact(dim)) {
        let mut sum = 0.0f32;
        for (&x, &h) in a.iter().zip(b.iter()) {
            sum += x * f16_bits_to_f32(h);
        }
        *dst = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_batch_f16_avx512(a: &[f32], bs_f16: &[u16], dim: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let count = out.len();
    let ap = a.as_ptr();
    let bp = bs_f16.as_ptr();
    let mut c = 0usize;
    while c + 4 <= count {
        let b0 = unsafe { bp.add(c * dim) };
        let b1 = unsafe { bp.add((c + 1) * dim) };
        let b2 = unsafe { bp.add((c + 2) * dim) };
        let b3 = unsafe { bp.add((c + 3) * dim) };
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= dim {
            unsafe {
                let va = _mm512_loadu_ps(ap.add(i));
                let d0 = _mm512_sub_ps(
                    va,
                    _mm512_cvtph_ps(_mm256_loadu_si256(b0.add(i) as *const __m256i)),
                );
                let d1 = _mm512_sub_ps(
                    va,
                    _mm512_cvtph_ps(_mm256_loadu_si256(b1.add(i) as *const __m256i)),
                );
                let d2 = _mm512_sub_ps(
                    va,
                    _mm512_cvtph_ps(_mm256_loadu_si256(b2.add(i) as *const __m256i)),
                );
                let d3 = _mm512_sub_ps(
                    va,
                    _mm512_cvtph_ps(_mm256_loadu_si256(b3.add(i) as *const __m256i)),
                );
                acc0 = _mm512_fmadd_ps(d0, d0, acc0);
                acc1 = _mm512_fmadd_ps(d1, d1, acc1);
                acc2 = _mm512_fmadd_ps(d2, d2, acc2);
                acc3 = _mm512_fmadd_ps(d3, d3, acc3);
            }
            i += 16;
        }
        let mut s0 = _mm512_reduce_add_ps(acc0);
        let mut s1 = _mm512_reduce_add_ps(acc1);
        let mut s2 = _mm512_reduce_add_ps(acc2);
        let mut s3 = _mm512_reduce_add_ps(acc3);
        while i < dim {
            unsafe {
                let x = *ap.add(i);
                let d0 = x - f16_bits_to_f32(*b0.add(i));
                let d1 = x - f16_bits_to_f32(*b1.add(i));
                let d2 = x - f16_bits_to_f32(*b2.add(i));
                let d3 = x - f16_bits_to_f32(*b3.add(i));
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
            }
            i += 1;
        }
        out[c] = s0;
        out[c + 1] = s1;
        out[c + 2] = s2;
        out[c + 3] = s3;
        c += 4;
    }
    while c < count {
        let b = bs_f16[c * dim..(c + 1) * dim].as_ptr();
        let mut acc = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= dim {
            unsafe {
                let va = _mm512_loadu_ps(ap.add(i));
                let vb = _mm512_cvtph_ps(_mm256_loadu_si256(b.add(i) as *const __m256i));
                let d = _mm512_sub_ps(va, vb);
                acc = _mm512_fmadd_ps(d, d, acc);
            }
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(acc);
        while i < dim {
            unsafe {
                let d = *ap.add(i) - f16_bits_to_f32(*b.add(i));
                sum += d * d;
            }
            i += 1;
        }
        out[c] = sum;
        c += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_product_batch_f16_avx512(a: &[f32], bs_f16: &[u16], dim: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let count = out.len();
    let ap = a.as_ptr();
    let bp = bs_f16.as_ptr();
    let mut c = 0usize;
    while c + 4 <= count {
        let b0 = unsafe { bp.add(c * dim) };
        let b1 = unsafe { bp.add((c + 1) * dim) };
        let b2 = unsafe { bp.add((c + 2) * dim) };
        let b3 = unsafe { bp.add((c + 3) * dim) };
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= dim {
            unsafe {
                let va = _mm512_loadu_ps(ap.add(i));
                acc0 = _mm512_fmadd_ps(
                    va,
                    _mm512_cvtph_ps(_mm256_loadu_si256(b0.add(i) as *const __m256i)),
                    acc0,
                );
                acc1 = _mm512_fmadd_ps(
                    va,
                    _mm512_cvtph_ps(_mm256_loadu_si256(b1.add(i) as *const __m256i)),
                    acc1,
                );
                acc2 = _mm512_fmadd_ps(
                    va,
                    _mm512_cvtph_ps(_mm256_loadu_si256(b2.add(i) as *const __m256i)),
                    acc2,
                );
                acc3 = _mm512_fmadd_ps(
                    va,
                    _mm512_cvtph_ps(_mm256_loadu_si256(b3.add(i) as *const __m256i)),
                    acc3,
                );
            }
            i += 16;
        }
        let mut s0 = _mm512_reduce_add_ps(acc0);
        let mut s1 = _mm512_reduce_add_ps(acc1);
        let mut s2 = _mm512_reduce_add_ps(acc2);
        let mut s3 = _mm512_reduce_add_ps(acc3);
        while i < dim {
            unsafe {
                let x = *ap.add(i);
                s0 += x * f16_bits_to_f32(*b0.add(i));
                s1 += x * f16_bits_to_f32(*b1.add(i));
                s2 += x * f16_bits_to_f32(*b2.add(i));
                s3 += x * f16_bits_to_f32(*b3.add(i));
            }
            i += 1;
        }
        out[c] = s0;
        out[c + 1] = s1;
        out[c + 2] = s2;
        out[c + 3] = s3;
        c += 4;
    }
    while c < count {
        let b = bs_f16[c * dim..(c + 1) * dim].as_ptr();
        let mut acc = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= dim {
            unsafe {
                let va = _mm512_loadu_ps(ap.add(i));
                let vb = _mm512_cvtph_ps(_mm256_loadu_si256(b.add(i) as *const __m256i));
                acc = _mm512_fmadd_ps(va, vb, acc);
            }
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(acc);
        while i < dim {
            unsafe {
                sum += *ap.add(i) * f16_bits_to_f32(*b.add(i));
            }
            i += 1;
        }
        out[c] = sum;
        c += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn l2_squared_batch_f16_avx2(a: &[f32], bs_f16: &[u16], dim: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let count = out.len();
    let ap = a.as_ptr();
    let bp = bs_f16.as_ptr();
    let mut c = 0usize;
    while c + 4 <= count {
        let b0 = unsafe { bp.add(c * dim) };
        let b1 = unsafe { bp.add((c + 1) * dim) };
        let b2 = unsafe { bp.add((c + 2) * dim) };
        let b3 = unsafe { bp.add((c + 3) * dim) };
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= dim {
            unsafe {
                let va = _mm256_loadu_ps(ap.add(i));
                let d0 = _mm256_sub_ps(
                    va,
                    _mm256_cvtph_ps(_mm_loadu_si128(b0.add(i) as *const __m128i)),
                );
                let d1 = _mm256_sub_ps(
                    va,
                    _mm256_cvtph_ps(_mm_loadu_si128(b1.add(i) as *const __m128i)),
                );
                let d2 = _mm256_sub_ps(
                    va,
                    _mm256_cvtph_ps(_mm_loadu_si128(b2.add(i) as *const __m128i)),
                );
                let d3 = _mm256_sub_ps(
                    va,
                    _mm256_cvtph_ps(_mm_loadu_si128(b3.add(i) as *const __m128i)),
                );
                acc0 = _mm256_fmadd_ps(d0, d0, acc0);
                acc1 = _mm256_fmadd_ps(d1, d1, acc1);
                acc2 = _mm256_fmadd_ps(d2, d2, acc2);
                acc3 = _mm256_fmadd_ps(d3, d3, acc3);
            }
            i += 8;
        }
        let mut s0 = unsafe { hsum_avx2(acc0) };
        let mut s1 = unsafe { hsum_avx2(acc1) };
        let mut s2 = unsafe { hsum_avx2(acc2) };
        let mut s3 = unsafe { hsum_avx2(acc3) };
        while i < dim {
            unsafe {
                let x = *ap.add(i);
                let d0 = x - f16_bits_to_f32(*b0.add(i));
                let d1 = x - f16_bits_to_f32(*b1.add(i));
                let d2 = x - f16_bits_to_f32(*b2.add(i));
                let d3 = x - f16_bits_to_f32(*b3.add(i));
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
            }
            i += 1;
        }
        out[c] = s0;
        out[c + 1] = s1;
        out[c + 2] = s2;
        out[c + 3] = s3;
        c += 4;
    }
    while c < count {
        let b = bs_f16[c * dim..(c + 1) * dim].as_ptr();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= dim {
            unsafe {
                let va = _mm256_loadu_ps(ap.add(i));
                let vb = _mm256_cvtph_ps(_mm_loadu_si128(b.add(i) as *const __m128i));
                let d = _mm256_sub_ps(va, vb);
                acc = _mm256_fmadd_ps(d, d, acc);
            }
            i += 8;
        }
        let mut sum = unsafe { hsum_avx2(acc) };
        while i < dim {
            unsafe {
                let d = *ap.add(i) - f16_bits_to_f32(*b.add(i));
                sum += d * d;
            }
            i += 1;
        }
        out[c] = sum;
        c += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_product_batch_f16_avx2(a: &[f32], bs_f16: &[u16], dim: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let count = out.len();
    let ap = a.as_ptr();
    let bp = bs_f16.as_ptr();
    let mut c = 0usize;
    while c + 4 <= count {
        let b0 = unsafe { bp.add(c * dim) };
        let b1 = unsafe { bp.add((c + 1) * dim) };
        let b2 = unsafe { bp.add((c + 2) * dim) };
        let b3 = unsafe { bp.add((c + 3) * dim) };
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= dim {
            unsafe {
                let va = _mm256_loadu_ps(ap.add(i));
                acc0 = _mm256_fmadd_ps(
                    va,
                    _mm256_cvtph_ps(_mm_loadu_si128(b0.add(i) as *const __m128i)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    va,
                    _mm256_cvtph_ps(_mm_loadu_si128(b1.add(i) as *const __m128i)),
                    acc1,
                );
                acc2 = _mm256_fmadd_ps(
                    va,
                    _mm256_cvtph_ps(_mm_loadu_si128(b2.add(i) as *const __m128i)),
                    acc2,
                );
                acc3 = _mm256_fmadd_ps(
                    va,
                    _mm256_cvtph_ps(_mm_loadu_si128(b3.add(i) as *const __m128i)),
                    acc3,
                );
            }
            i += 8;
        }
        let mut s0 = unsafe { hsum_avx2(acc0) };
        let mut s1 = unsafe { hsum_avx2(acc1) };
        let mut s2 = unsafe { hsum_avx2(acc2) };
        let mut s3 = unsafe { hsum_avx2(acc3) };
        while i < dim {
            unsafe {
                let x = *ap.add(i);
                s0 += x * f16_bits_to_f32(*b0.add(i));
                s1 += x * f16_bits_to_f32(*b1.add(i));
                s2 += x * f16_bits_to_f32(*b2.add(i));
                s3 += x * f16_bits_to_f32(*b3.add(i));
            }
            i += 1;
        }
        out[c] = s0;
        out[c + 1] = s1;
        out[c + 2] = s2;
        out[c + 3] = s3;
        c += 4;
    }
    while c < count {
        let b = bs_f16[c * dim..(c + 1) * dim].as_ptr();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= dim {
            unsafe {
                let va = _mm256_loadu_ps(ap.add(i));
                let vb = _mm256_cvtph_ps(_mm_loadu_si128(b.add(i) as *const __m128i));
                acc = _mm256_fmadd_ps(va, vb, acc);
            }
            i += 8;
        }
        let mut sum = unsafe { hsum_avx2(acc) };
        while i < dim {
            unsafe {
                sum += *ap.add(i) * f16_bits_to_f32(*b.add(i));
            }
            i += 1;
        }
        out[c] = sum;
        c += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_batch_avx512(a: &[f32], bs: &[f32], dim: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let count = out.len();
    let ap = a.as_ptr();
    let bp = bs.as_ptr();
    let mut c = 0usize;
    while c + 4 <= count {
        let b0 = unsafe { bp.add(c * dim) };
        let b1 = unsafe { bp.add((c + 1) * dim) };
        let b2 = unsafe { bp.add((c + 2) * dim) };
        let b3 = unsafe { bp.add((c + 3) * dim) };
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= dim {
            unsafe {
                let va = _mm512_loadu_ps(ap.add(i));
                let d0 = _mm512_sub_ps(va, _mm512_loadu_ps(b0.add(i)));
                let d1 = _mm512_sub_ps(va, _mm512_loadu_ps(b1.add(i)));
                let d2 = _mm512_sub_ps(va, _mm512_loadu_ps(b2.add(i)));
                let d3 = _mm512_sub_ps(va, _mm512_loadu_ps(b3.add(i)));
                acc0 = _mm512_fmadd_ps(d0, d0, acc0);
                acc1 = _mm512_fmadd_ps(d1, d1, acc1);
                acc2 = _mm512_fmadd_ps(d2, d2, acc2);
                acc3 = _mm512_fmadd_ps(d3, d3, acc3);
            }
            i += 16;
        }
        let mut s0 = _mm512_reduce_add_ps(acc0);
        let mut s1 = _mm512_reduce_add_ps(acc1);
        let mut s2 = _mm512_reduce_add_ps(acc2);
        let mut s3 = _mm512_reduce_add_ps(acc3);
        while i < dim {
            unsafe {
                let x = *ap.add(i);
                let d0 = x - *b0.add(i);
                let d1 = x - *b1.add(i);
                let d2 = x - *b2.add(i);
                let d3 = x - *b3.add(i);
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
            }
            i += 1;
        }
        out[c] = s0;
        out[c + 1] = s1;
        out[c + 2] = s2;
        out[c + 3] = s3;
        c += 4;
    }
    while c < count {
        let b = bs[c * dim..(c + 1) * dim].as_ptr();
        let mut acc = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= dim {
            unsafe {
                let va = _mm512_loadu_ps(ap.add(i));
                let d = _mm512_sub_ps(va, _mm512_loadu_ps(b.add(i)));
                acc = _mm512_fmadd_ps(d, d, acc);
            }
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(acc);
        while i < dim {
            unsafe {
                let d = *ap.add(i) - *b.add(i);
                sum += d * d;
            }
            i += 1;
        }
        out[c] = sum;
        c += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_product_batch_avx512(a: &[f32], bs: &[f32], dim: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let count = out.len();
    let ap = a.as_ptr();
    let bp = bs.as_ptr();
    let mut c = 0usize;
    while c + 4 <= count {
        let b0 = unsafe { bp.add(c * dim) };
        let b1 = unsafe { bp.add((c + 1) * dim) };
        let b2 = unsafe { bp.add((c + 2) * dim) };
        let b3 = unsafe { bp.add((c + 3) * dim) };
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= dim {
            unsafe {
                let va = _mm512_loadu_ps(ap.add(i));
                acc0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b0.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b1.add(i)), acc1);
                acc2 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b2.add(i)), acc2);
                acc3 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b3.add(i)), acc3);
            }
            i += 16;
        }
        let mut s0 = _mm512_reduce_add_ps(acc0);
        let mut s1 = _mm512_reduce_add_ps(acc1);
        let mut s2 = _mm512_reduce_add_ps(acc2);
        let mut s3 = _mm512_reduce_add_ps(acc3);
        while i < dim {
            unsafe {
                let x = *ap.add(i);
                s0 += x * *b0.add(i);
                s1 += x * *b1.add(i);
                s2 += x * *b2.add(i);
                s3 += x * *b3.add(i);
            }
            i += 1;
        }
        out[c] = s0;
        out[c + 1] = s1;
        out[c + 2] = s2;
        out[c + 3] = s3;
        c += 4;
    }
    while c < count {
        let b = bs[c * dim..(c + 1) * dim].as_ptr();
        let mut acc = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= dim {
            unsafe {
                let va = _mm512_loadu_ps(ap.add(i));
                acc = _mm512_fmadd_ps(va, _mm512_loadu_ps(b.add(i)), acc);
            }
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(acc);
        while i < dim {
            unsafe {
                sum += *ap.add(i) * *b.add(i);
            }
            i += 1;
        }
        out[c] = sum;
        c += 1;
    }
}

#[inline]
fn l2_squared_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();

    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        let d0 = ca[0] - cb[0];
        let d1 = ca[1] - cb[1];
        let d2 = ca[2] - cb[2];
        let d3 = ca[3] - cb[3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }

    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        let d = x - y;
        sum += d * d;
    }
    sum
}

#[inline]
fn dot_product_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();

    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }

    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        sum += x * y;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm512_setzero_ps();
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    while i + 16 <= len {
        unsafe {
            let va = _mm512_loadu_ps(ap.add(i));
            let vb = _mm512_loadu_ps(bp.add(i));
            let d = _mm512_sub_ps(va, vb);
            acc = _mm512_fmadd_ps(d, d, acc);
        }
        i += 16;
    }

    let mut sum = _mm512_reduce_add_ps(acc);
    while i < len {
        unsafe {
            let d = *ap.add(i) - *bp.add(i);
            sum += d * d;
        }
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_product_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm512_setzero_ps();
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    while i + 16 <= len {
        unsafe {
            let va = _mm512_loadu_ps(ap.add(i));
            let vb = _mm512_loadu_ps(bp.add(i));
            acc = _mm512_fmadd_ps(va, vb, acc);
        }
        i += 16;
    }

    let mut sum = _mm512_reduce_add_ps(acc);
    while i < len {
        unsafe {
            sum += *ap.add(i) * *bp.add(i);
        }
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_squared_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    while i + 8 <= len {
        unsafe {
            let va = _mm256_loadu_ps(ap.add(i));
            let vb = _mm256_loadu_ps(bp.add(i));
            let d = _mm256_sub_ps(va, vb);
            acc = _mm256_fmadd_ps(d, d, acc);
        }
        i += 8;
    }

    let mut sum = unsafe { hsum_avx2(acc) };
    while i < len {
        unsafe {
            let d = *ap.add(i) - *bp.add(i);
            sum += d * d;
        }
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_product_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    while i + 8 <= len {
        unsafe {
            let va = _mm256_loadu_ps(ap.add(i));
            let vb = _mm256_loadu_ps(bp.add(i));
            acc = _mm256_fmadd_ps(va, vb, acc);
        }
        i += 8;
    }

    let mut sum = unsafe { hsum_avx2(acc) };
    while i < len {
        unsafe {
            sum += *ap.add(i) * *bp.add(i);
        }
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_f16_bytes_avx512(a: &[f32], b_bytes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm512_setzero_ps();
    let ap = a.as_ptr();
    let bp = b_bytes.as_ptr();
    while i + 16 <= len {
        unsafe {
            let va = _mm512_loadu_ps(ap.add(i));
            let vb = _mm512_cvtph_ps(_mm256_loadu_si256(bp.add(i * 2) as *const __m256i));
            let d = _mm512_sub_ps(va, vb);
            acc = _mm512_fmadd_ps(d, d, acc);
        }
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < len {
        let y = f16_bits_to_f32(u16::from_le_bytes(
            b_bytes[i * 2..i * 2 + 2].try_into().unwrap(),
        ));
        let d = unsafe { *ap.add(i) } - y;
        sum += d * d;
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_product_f16_bytes_avx512(a: &[f32], b_bytes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm512_setzero_ps();
    let ap = a.as_ptr();
    let bp = b_bytes.as_ptr();
    while i + 16 <= len {
        unsafe {
            let va = _mm512_loadu_ps(ap.add(i));
            let vb = _mm512_cvtph_ps(_mm256_loadu_si256(bp.add(i * 2) as *const __m256i));
            acc = _mm512_fmadd_ps(va, vb, acc);
        }
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < len {
        let y = f16_bits_to_f32(u16::from_le_bytes(
            b_bytes[i * 2..i * 2 + 2].try_into().unwrap(),
        ));
        sum += unsafe { *ap.add(i) } * y;
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn l2_squared_f16_bytes_avx2(a: &[f32], b_bytes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    let ap = a.as_ptr();
    let bp = b_bytes.as_ptr();
    while i + 8 <= len {
        unsafe {
            let va = _mm256_loadu_ps(ap.add(i));
            let vb = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i * 2) as *const __m128i));
            let d = _mm256_sub_ps(va, vb);
            acc = _mm256_fmadd_ps(d, d, acc);
        }
        i += 8;
    }
    let mut sum = unsafe { hsum_avx2(acc) };
    while i < len {
        let y = f16_bits_to_f32(u16::from_le_bytes(
            b_bytes[i * 2..i * 2 + 2].try_into().unwrap(),
        ));
        let d = unsafe { *ap.add(i) } - y;
        sum += d * d;
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_product_f16_bytes_avx2(a: &[f32], b_bytes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    let ap = a.as_ptr();
    let bp = b_bytes.as_ptr();
    while i + 8 <= len {
        unsafe {
            let va = _mm256_loadu_ps(ap.add(i));
            let vb = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i * 2) as *const __m128i));
            acc = _mm256_fmadd_ps(va, vb, acc);
        }
        i += 8;
    }
    let mut sum = unsafe { hsum_avx2(acc) };
    while i < len {
        let y = f16_bits_to_f32(u16::from_le_bytes(
            b_bytes[i * 2..i * 2 + 2].try_into().unwrap(),
        ));
        sum += unsafe { *ap.add(i) } * y;
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_bytes_avx512(a: &[f32], b_bytes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm512_setzero_ps();
    let ap = a.as_ptr();
    let bp = b_bytes.as_ptr() as *const f32;

    while i + 16 <= len {
        unsafe {
            let va = _mm512_loadu_ps(ap.add(i));
            let vb = _mm512_loadu_ps(bp.add(i));
            let d = _mm512_sub_ps(va, vb);
            acc = _mm512_fmadd_ps(d, d, acc);
        }
        i += 16;
    }

    let mut sum = _mm512_reduce_add_ps(acc);
    while i < len {
        let y = f32::from_le_bytes(b_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
        let d = unsafe { *ap.add(i) } - y;
        sum += d * d;
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_product_bytes_avx512(a: &[f32], b_bytes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm512_setzero_ps();
    let ap = a.as_ptr();
    let bp = b_bytes.as_ptr() as *const f32;

    while i + 16 <= len {
        unsafe {
            let va = _mm512_loadu_ps(ap.add(i));
            let vb = _mm512_loadu_ps(bp.add(i));
            acc = _mm512_fmadd_ps(va, vb, acc);
        }
        i += 16;
    }

    let mut sum = _mm512_reduce_add_ps(acc);
    while i < len {
        let y = f32::from_le_bytes(b_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
        sum += unsafe { *ap.add(i) } * y;
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_squared_bytes_avx2(a: &[f32], b_bytes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    let ap = a.as_ptr();
    let bp = b_bytes.as_ptr() as *const f32;

    while i + 8 <= len {
        unsafe {
            let va = _mm256_loadu_ps(ap.add(i));
            let vb = _mm256_loadu_ps(bp.add(i));
            let d = _mm256_sub_ps(va, vb);
            acc = _mm256_fmadd_ps(d, d, acc);
        }
        i += 8;
    }

    let mut sum = unsafe { hsum_avx2(acc) };
    while i < len {
        let y = f32::from_le_bytes(b_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
        let d = unsafe { *ap.add(i) } - y;
        sum += d * d;
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_product_bytes_avx2(a: &[f32], b_bytes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    let ap = a.as_ptr();
    let bp = b_bytes.as_ptr() as *const f32;

    while i + 8 <= len {
        unsafe {
            let va = _mm256_loadu_ps(ap.add(i));
            let vb = _mm256_loadu_ps(bp.add(i));
            acc = _mm256_fmadd_ps(va, vb, acc);
        }
        i += 8;
    }

    let mut sum = unsafe { hsum_avx2(acc) };
    while i < len {
        let y = f32::from_le_bytes(b_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
        sum += unsafe { *ap.add(i) } * y;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn l2_squared_neon(a: &[f32], b: &[f32]) -> f32 {
    unsafe { neon_reduce_f32::<true, false>(a, b.as_ptr() as *const u8) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn dot_product_neon(a: &[f32], b: &[f32]) -> f32 {
    unsafe { neon_reduce_f32::<false, false>(a, b.as_ptr() as *const u8) }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn l2_squared_bytes_neon(a: &[f32], b_bytes: &[u8]) -> f32 {
    unsafe { neon_reduce_f32::<true, true>(a, b_bytes.as_ptr()) }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn dot_product_bytes_neon(a: &[f32], b_bytes: &[u8]) -> f32 {
    unsafe { neon_reduce_f32::<false, true>(a, b_bytes.as_ptr()) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_reduce_f32<const IS_L2: bool, const UNALIGNED_BYTES: bool>(
    a: &[f32],
    b_ptr: *const u8,
) -> f32 {
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn load_b<const UNALIGNED: bool>(b_ptr: *const u8, idx: usize) -> float32x4_t {
        unsafe {
            if UNALIGNED {
                vreinterpretq_f32_u8(vld1q_u8(b_ptr.add(idx * 4)))
            } else {
                vld1q_f32((b_ptr as *const f32).add(idx))
            }
        }
    }

    #[inline(always)]
    unsafe fn step<const L2: bool>(
        acc: float32x4_t,
        va: float32x4_t,
        vb: float32x4_t,
    ) -> float32x4_t {
        unsafe {
            if L2 {
                let d = vsubq_f32(va, vb);
                vfmaq_f32(acc, d, d)
            } else {
                vfmaq_f32(acc, va, vb)
            }
        }
    }

    let len = a.len();
    let ap = a.as_ptr();
    let mut i = 0usize;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    while i + 16 <= len {
        unsafe {
            acc0 = step::<IS_L2>(
                acc0,
                vld1q_f32(ap.add(i)),
                load_b::<UNALIGNED_BYTES>(b_ptr, i),
            );
            acc1 = step::<IS_L2>(
                acc1,
                vld1q_f32(ap.add(i + 4)),
                load_b::<UNALIGNED_BYTES>(b_ptr, i + 4),
            );
            acc2 = step::<IS_L2>(
                acc2,
                vld1q_f32(ap.add(i + 8)),
                load_b::<UNALIGNED_BYTES>(b_ptr, i + 8),
            );
            acc3 = step::<IS_L2>(
                acc3,
                vld1q_f32(ap.add(i + 12)),
                load_b::<UNALIGNED_BYTES>(b_ptr, i + 12),
            );
        }
        i += 16;
    }

    let mut acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    while i + 4 <= len {
        unsafe {
            acc = step::<IS_L2>(
                acc,
                vld1q_f32(ap.add(i)),
                load_b::<UNALIGNED_BYTES>(b_ptr, i),
            );
        }
        i += 4;
    }

    let mut sum = vaddvq_f32(acc);
    while i < len {
        let x = unsafe { *ap.add(i) };
        let y = if UNALIGNED_BYTES {
            let bytes = unsafe { *(b_ptr.add(i * 4) as *const [u8; 4]) };
            f32::from_le_bytes(bytes)
        } else {
            unsafe { *(b_ptr as *const f32).add(i) }
        };
        if IS_L2 {
            let d = x - y;
            sum += d * d;
        } else {
            sum += x * y;
        }
        i += 1;
    }
    sum
}

/// Evaluate `RankBy::Saturate` across up to 256 contiguous values (`present_mask` bit indicates
/// whether each slot holds a finite numeric value; absent slots write `missing`).
#[inline]
pub fn batch_eval_saturate(
    vals: &[f64],
    present_mask: &[u64; 4],
    midpoint: f64,
    exponent: f64,
    missing: f32,
    out: &mut [f32],
) {
    let n = vals.len().min(out.len()).min(256);
    if exponent == 1.0 {
        for (i, (&x, dst)) in vals[..n].iter().zip(&mut out[..n]).enumerate() {
            let present = ((present_mask[i >> 6] >> (i & 63)) & 1) != 0;
            *dst = if !present {
                missing
            } else {
                crate::rank::eval_saturate(x, midpoint, 1.0)
            };
        }
    } else {
        for (i, (&x, dst)) in vals[..n].iter().zip(&mut out[..n]).enumerate() {
            let present = ((present_mask[i >> 6] >> (i & 63)) & 1) != 0;
            *dst = if !present {
                missing
            } else {
                crate::rank::eval_saturate(x, midpoint, exponent)
            };
        }
    }
}

/// Evaluate `RankBy::Decay` across up to 256 contiguous values (`present_mask` bit indicates
/// whether each slot holds a finite numeric value; absent slots write `missing`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn batch_eval_decay(
    vals: &[f64],
    present_mask: &[u64; 4],
    origin: f64,
    midpoint: f64,
    exponent: f64,
    mode: crate::rank::DecayMode,
    missing: f32,
    out: &mut [f32],
) {
    let n = vals.len().min(out.len()).min(256);
    for (i, (&x, dst)) in vals[..n].iter().zip(&mut out[..n]).enumerate() {
        let present = ((present_mask[i >> 6] >> (i & 63)) & 1) != 0;
        *dst = if !present {
            missing
        } else {
            crate::rank::eval_decay(x, origin, midpoint, exponent, mode)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_f32(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 32) as u32) as f32 / (u32::MAX as f32);
        bits * 2.0 - 1.0
    }

    #[test]
    fn test_simd_distances_match_scalar_across_lengths_and_unaligned_offsets() {
        let mut rng = 0x1234_5678_9abc_def0u64;
        for len in [
            0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 64, 128, 384, 1536,
        ] {
            let a: Vec<f32> = (0..len).map(|_| next_f32(&mut rng)).collect();
            let b: Vec<f32> = (0..len).map(|_| next_f32(&mut rng)).collect();

            let ref_l2 = l2_squared_scalar(&a, &b);
            let ref_dot = dot_product_scalar(&a, &b);

            let got_l2 = l2_squared(&a, &b);
            let got_dot = dot_product(&a, &b);

            let tol = 1e-4f32.max(ref_l2.abs() * 1e-5);
            assert!(
                (got_l2 - ref_l2).abs() <= tol,
                "l2_squared len={len}: got={got_l2} vs ref={ref_l2}"
            );
            let dot_tol = 1e-4f32.max(ref_dot.abs() * 1e-5);
            assert!(
                (got_dot - ref_dot).abs() <= dot_tol,
                "dot_product len={len}: got={got_dot} vs ref={ref_dot}"
            );

            // Test unaligned byte offsets (0..=3 byte shift)
            let b_raw: Vec<u8> = b.iter().flat_map(|x| x.to_le_bytes()).collect();
            for offset in 0..4 {
                let mut padded = vec![0xA5u8; offset + b_raw.len() + 4];
                padded[offset..offset + b_raw.len()].copy_from_slice(&b_raw);
                let b_bytes = &padded[offset..offset + b_raw.len()];

                let got_l2_b = l2_squared_bytes(&a, b_bytes);
                let got_dot_b = dot_product_bytes(&a, b_bytes);
                assert!(
                    (got_l2_b - ref_l2).abs() <= tol,
                    "l2_squared_bytes len={len} offset={offset}: got={got_l2_b} vs ref={ref_l2}"
                );
                assert!(
                    (got_dot_b - ref_dot).abs() <= dot_tol,
                    "dot_product_bytes len={len} offset={offset}: got={got_dot_b} vs ref={ref_dot}"
                );
            }
        }
    }

    #[test]
    fn test_batch_distances_match_scalar_across_counts() {
        let mut rng = 0xdead_beef_cafe_babeu64;
        for dim in [1usize, 7, 16, 17, 64, 128, 384] {
            for count in [1usize, 2, 3, 4, 5, 8, 9] {
                let a: Vec<f32> = (0..dim).map(|_| next_f32(&mut rng)).collect();
                let flat: Vec<f32> = (0..count * dim).map(|_| next_f32(&mut rng)).collect();
                let mut l2 = vec![0.0f32; count];
                let mut dot = vec![0.0f32; count];
                l2_squared_batch(&a, &flat, dim, &mut l2);
                dot_product_batch(&a, &flat, dim, &mut dot);
                for (idx, chunk) in flat.chunks_exact(dim).enumerate() {
                    let ref_l2 = l2_squared_scalar(&a, chunk);
                    let ref_dot = dot_product_scalar(&a, chunk);
                    let l2_tol = 1e-4f32.max(ref_l2.abs() * 1e-5);
                    let dot_tol = 1e-4f32.max(ref_dot.abs() * 1e-5);
                    assert!(
                        (l2[idx] - ref_l2).abs() <= l2_tol,
                        "batch l2 dim={dim} count={count} idx={idx}: got={} vs ref={ref_l2}",
                        l2[idx]
                    );
                    assert!(
                        (dot[idx] - ref_dot).abs() <= dot_tol,
                        "batch dot dim={dim} count={count} idx={idx}: got={} vs ref={ref_dot}",
                        dot[idx]
                    );
                }
            }
        }
    }

    #[test]
    fn test_f16_batch_distances_match_scalar_across_lengths_and_counts() {
        let mut rng = 0x0123_4567_89ab_cdefu64;
        for dim in [1usize, 7, 16, 64, 96, 100, 128] {
            for count in [1usize, 3, 4, 5, 17] {
                let a: Vec<f32> = (0..dim).map(|_| next_f32(&mut rng) * 10.0).collect();
                let flat_f32: Vec<f32> = (0..count * dim)
                    .map(|_| next_f32(&mut rng) * 10.0)
                    .collect();
                let flat_f16: Vec<u16> = flat_f32.iter().map(|&x| f32_to_f16_bits(x)).collect();
                let mut l2 = vec![0.0f32; count];
                let mut dot = vec![0.0f32; count];
                l2_squared_batch_f16(&a, &flat_f16, dim, &mut l2);
                dot_product_batch_f16(&a, &flat_f16, dim, &mut dot);
                for (idx, chunk) in flat_f16.chunks_exact(dim).enumerate() {
                    let decoded: Vec<f32> = chunk.iter().map(|&h| f16_bits_to_f32(h)).collect();
                    let ref_l2 = l2_squared_scalar(&a, &decoded);
                    let ref_dot = dot_product_scalar(&a, &decoded);
                    let l2_tol = 1e-2f32.max(ref_l2.abs() * 1e-4);
                    let dot_tol = 1e-2f32.max(ref_dot.abs() * 1e-4);
                    assert!(
                        (l2[idx] - ref_l2).abs() <= l2_tol,
                        "f16 batch l2 dim={dim} count={count} idx={idx}: got={} vs ref={ref_l2}",
                        l2[idx]
                    );
                    assert!(
                        (dot[idx] - ref_dot).abs() <= dot_tol,
                        "f16 batch dot dim={dim} count={count} idx={idx}: got={} vs ref={ref_dot}",
                        dot[idx]
                    );
                }
            }
        }
    }

    #[test]
    fn test_f16_single_bytes_match_scalar_across_dims_and_alignments() {
        let mut rng = 0x55aa_1234_9876_fedcu64;
        for dim in [0usize, 1, 7, 8, 15, 16, 96, 128, 384] {
            let a: Vec<f32> = (0..dim).map(|_| next_f32(&mut rng) * 8.0).collect();
            let b: Vec<f32> = (0..dim).map(|_| next_f32(&mut rng) * 8.0).collect();
            let decoded: Vec<f32> = b.iter().map(|&x| f16_bits_to_f32(f32_to_f16_bits(x))).collect();
            let ref_l2 = l2_squared_scalar(&a, &decoded);
            let ref_dot = dot_product_scalar(&a, &decoded);
            let raw: Vec<u8> = b
                .iter()
                .flat_map(|&x| f32_to_f16_bits(x).to_le_bytes())
                .collect();
            for offset in 0..4 {
                let mut padded = vec![0xA5u8; offset + raw.len() + 4];
                padded[offset..offset + raw.len()].copy_from_slice(&raw);
                let bytes = &padded[offset..offset + raw.len()];
                let got_l2 = l2_squared_f16_bytes(&a, bytes);
                let got_dot = dot_product_f16_bytes(&a, bytes);
                let tol = 1e-2f32.max(ref_l2.abs() * 1e-4);
                let dot_tol = 1e-2f32.max(ref_dot.abs() * 1e-4);
                assert!(
                    (got_l2 - ref_l2).abs() <= tol,
                    "l2_squared_f16_bytes dim={dim} offset={offset}: got={got_l2} ref={ref_l2}"
                );
                assert!(
                    (got_dot - ref_dot).abs() <= dot_tol,
                    "dot_product_f16_bytes dim={dim} offset={offset}: got={got_dot} ref={ref_dot}"
                );
            }
        }
    }

    #[test]
    fn test_f32_to_f16_bits_ceil_is_conservative() {
        let values = [
            0.0f32,
            1e-7,
            1e-5,
            0.1,
            0.33333334,
            1.0,
            1.0 + 1.0 / 1024.0,
            std::f32::consts::PI,
            100.0,
            1024.5,
            65504.0,
            f32::MIN_POSITIVE,
        ];
        for x in values {
            let h = f32_to_f16_bits_ceil(x);
            let back = f16_bits_to_f32(h);
            assert!(back >= x, "ceil({x}) = {back} < {x}");
            let nearest = f32_to_f16_bits(x);
            assert!(
                h == nearest || h == nearest + 1,
                "ceil({x}) must round at most one step up"
            );
        }
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..2000 {
            let x = next_f32(&mut state).abs() * 1000.0;
            let back = f16_bits_to_f32(f32_to_f16_bits_ceil(x));
            assert!(
                back >= x || x > 65504.0,
                "ceil({x}) = {back} under-shoots"
            );
        }
    }

    #[test]
    fn batch_functions_ignore_a_padded_query_tail() {
        let dim = 8usize;
        let mut a: Vec<f32> = (0..dim).map(|i| i as f32 + 1.0).collect();
        a.extend_from_slice(&[999.0; 8]);
        let flat: Vec<f32> = (0..3 * dim).map(|i| (i % 7) as f32 - 2.0).collect();
        let mut l2 = vec![0.0f32; 3];
        let mut dot = vec![0.0f32; 3];
        l2_squared_batch(&a, &flat, dim, &mut l2);
        dot_product_batch(&a, &flat, dim, &mut dot);
        for (idx, chunk) in flat.chunks_exact(dim).enumerate() {
            assert_eq!(l2[idx], l2_squared_scalar(&a[..dim], chunk));
            assert_eq!(dot[idx], dot_product_scalar(&a[..dim], chunk));
        }
    }
}
