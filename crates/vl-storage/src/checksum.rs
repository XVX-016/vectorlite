//! CRC32 checksum helpers using `crc32fast`.

use crate::StorageError;

/// Compute the CRC-32/ISO-HDLC checksum of `data`.
#[inline]
pub fn crc32_digest(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

/// Verify that `crc32_digest(data) == expected`, returning `StorageError::ChecksumMismatch` at `offset` if not.
#[inline]
pub fn verify_crc32(data: &[u8], expected: u32, offset: u64) -> Result<(), StorageError> {
    let actual = crc32_digest(data);
    if actual != expected {
        return Err(StorageError::ChecksumMismatch { offset });
    }
    Ok(())
}
