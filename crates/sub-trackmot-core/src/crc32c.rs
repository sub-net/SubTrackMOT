//! Pure-Rust Castagnoli CRC32C (`0x82F6_3B78` reflected polynomial).

const CRC32C_POLY: u32 = 0x82F6_3B78;

const fn make_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

static CRC32C_TABLE: [u32; 256] = make_table();

/// Scalar CRC32C reference used by parity tests and `no_std` fallbacks.
#[inline]
pub fn crc32c_scalar(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

/// Compute CRC32C over `bytes`.
#[inline]
pub fn crc32c(bytes: &[u8]) -> u32 {
    #[cfg(feature = "simd")]
    {
        crate::simd::crc32c_dispatch(bytes)
    }
    #[cfg(not(feature = "simd"))]
    {
        crc32c_scalar(bytes)
    }
}
