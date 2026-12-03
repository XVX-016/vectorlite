//! vl-storage: durability layer.
//!
//! This crate owns the write-ahead log (WAL), immutable segment files,
//! memory-mapped loading, manifest management, and crash recovery.

#[cfg(target_endian = "big")]
compile_error!("VectorLite requires a little-endian target");

pub mod checksum;
pub mod collection;
pub mod manifest;
pub mod segment;
pub mod wal;

use std::fs::File;
use std::io::{self, Read, Seek, Write};
use std::time::Duration;

/// Verification mode when opening a collection or segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyMode {
    /// Verify only header and footer CRCs (fast open for large segments).
    ///
    /// Note: `Headers` mode cannot detect bit rot inside vector payloads.
    /// Use `VerifyMode::Full` (or `vl-cli verify`) for full payload integrity.
    Headers,
    /// Verify every section's CRC32 checksum.
    Full,
}

/// Fsync policy for WAL writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsyncPolicy {
    /// Call `sync_all` after every WAL append.
    Always,
    /// Call `sync_all` periodically on a background interval.
    Interval(Duration),
    /// Never call `sync_all` (OS page cache only).
    Never,
}

/// Abstraction over a writable/syncable file so `test-util` can inject `LossyFile`.
pub trait StorageFile: Read + Write + Seek + Send + Sync {
    /// Flush all OS-buffered data and metadata to disk.
    fn sync_all(&self) -> io::Result<()>;
    /// Truncate or extend the file to `size` bytes.
    fn set_len(&self, size: u64) -> io::Result<()>;
}

impl StorageFile for File {
    fn sync_all(&self) -> io::Result<()> {
        File::sync_all(self)
    }

    fn set_len(&self, size: u64) -> io::Result<()> {
        File::set_len(self, size)
    }
}

/// Error type for storage operations.
#[derive(Debug, thiserror::Error)]
pub enum StorageError {
    /// A WAL record checksum did not match; the tail may be torn.
    #[error("checksum mismatch in WAL record at offset {offset}")]
    ChecksumMismatch {
        /// Byte offset of the offending record.
        offset: u64,
    },
    /// Mid-file WAL corruption (bad record followed by more data).
    #[error("corrupt WAL record at offset {offset}: {reason}")]
    CorruptWal {
        /// Byte offset of the offending record.
        offset: u64,
        /// Description of the corruption.
        reason: String,
    },
    /// Segment file corruption detected.
    #[error("corrupt segment {segment_id} in section '{section}'")]
    CorruptSegment {
        /// Segment identifier.
        segment_id: u64,
        /// Section name where corruption was detected.
        section: &'static str,
    },
    /// Manifest is missing or corrupt.
    #[error("manifest is corrupt: {0}")]
    ManifestCorrupt(String),
    /// A segment listed in the manifest is missing on disk.
    #[error("missing segment file for segment {segment_id}")]
    MissingSegment {
        /// Segment identifier.
        segment_id: u64,
    },
    /// Format version mismatch.
    #[error("unsupported format version {found} (expected {expected})")]
    VersionMismatch {
        /// Version found on disk.
        found: u16,
        /// Expected version.
        expected: u16,
    },
    /// Dimension mismatch between collection/WAL/segment and input.
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch {
        /// Expected dimension.
        expected: usize,
        /// Actual dimension.
        got: usize,
    },
    /// Metric mismatch between collection and WAL/segment.
    #[error("metric mismatch: expected {expected:?}, got {got:?}")]
    MetricMismatch {
        /// Expected metric.
        expected: vl_core::DistanceKind,
        /// Actual metric.
        got: vl_core::DistanceKind,
    },
    /// Collection is locked by another process.
    #[error("collection directory is locked by another process")]
    Locked,
    /// Collection is poisoned after a WAL write or fsync failure.
    #[error("collection is poisoned due to a prior I/O or fsync error")]
    Poisoned,
    /// Core validation error.
    #[error("core error: {0}")]
    Core(#[from] vl_core::CoreError),
    /// Index error.
    #[error("index error: {0}")]
    Index(#[from] vl_index::IndexError),
    /// An underlying I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}
