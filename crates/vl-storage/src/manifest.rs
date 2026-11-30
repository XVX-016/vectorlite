//! Collection manifest management.
//!
//! The manifest records the current set of sealed segments, the oldest
//! unsealed WAL generation (`wal_generation`), and collection metadata
//! (`dim`, `metric`).
//!
//! # Atomic Commit Protocol
//! 1. Serialize manifest JSON (computing `crc32` over the canonical payload
//!    with `crc32 = 0` or a separate payload struct).
//! 2. Write to `manifest.tmp` and `sync_all()`.
//! 3. `fs::rename("manifest.tmp", "manifest")` — **sole commit point**.
//! 4. On Unix, `fsync` the parent directory fd.
//!
//! On `open()`, any leftover `manifest.tmp` is deleted (never promoted).

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use vl_core::DistanceKind;

use crate::checksum::crc32_digest;
use crate::StorageError;

/// Current manifest format version.
pub const MANIFEST_VERSION: u32 = 1;

/// Metadata for a single sealed segment listed in the manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestSegment {
    /// Monotonic segment identifier.
    pub id: u64,
    /// Filename relative to the collection directory (e.g. `segment-1.seg`).
    pub filename: String,
    /// Highest WAL sequence number covered by this segment.
    pub max_seq: u64,
    /// Number of internal nodes in this segment.
    pub count: u32,
}

/// Serializable distance metric representation in the manifest JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ManifestMetric {
    /// Squared Euclidean distance.
    L2,
    /// Cosine distance.
    Cosine,
    /// Inner product distance.
    InnerProduct,
}

impl From<DistanceKind> for ManifestMetric {
    fn from(kind: DistanceKind) -> Self {
        match kind {
            DistanceKind::L2 => ManifestMetric::L2,
            DistanceKind::Cosine => ManifestMetric::Cosine,
            DistanceKind::InnerProduct => ManifestMetric::InnerProduct,
        }
    }
}

impl From<ManifestMetric> for DistanceKind {
    fn from(m: ManifestMetric) -> Self {
        match m {
            ManifestMetric::L2 => DistanceKind::L2,
            ManifestMetric::Cosine => DistanceKind::Cosine,
            ManifestMetric::InnerProduct => DistanceKind::InnerProduct,
        }
    }
}

/// Canonical payload (all fields except `crc32`) used for deterministic CRC32 calculation.
#[derive(Serialize)]
struct ManifestPayload<'a> {
    version: u32,
    generation: u64,
    wal_generation: u64,
    dim: u32,
    metric: ManifestMetric,
    segments: &'a [ManifestSegment],
}

/// Collection manifest persisted as `<dir>/manifest`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// Format version (must equal [`MANIFEST_VERSION`]).
    pub version: u32,
    /// Monotonically increasing manifest generation number.
    pub generation: u64,
    /// Oldest WAL generation not yet covered by `segments`.
    pub wal_generation: u64,
    /// Vector dimensionality.
    pub dim: u32,
    /// Distance metric.
    pub metric: ManifestMetric,
    /// Ordered list of immutable sealed segments.
    pub segments: Vec<ManifestSegment>,
    /// CRC32 of the canonical JSON payload (all fields except `crc32`).
    pub crc32: u32,
}

impl Manifest {
    /// Create a new empty manifest for a collection with `dim` and `metric`.
    pub fn new(dim: u32, metric: DistanceKind) -> Self {
        let mut m = Self {
            version: MANIFEST_VERSION,
            generation: 0,
            wal_generation: 1,
            dim,
            metric: metric.into(),
            segments: Vec::new(),
            crc32: 0,
        };
        m.crc32 = m.compute_crc();
        m
    }

    /// Compute the CRC32 over the canonical payload (all fields except `crc32`).
    pub fn compute_crc(&self) -> u32 {
        let payload = ManifestPayload {
            version: self.version,
            generation: self.generation,
            wal_generation: self.wal_generation,
            dim: self.dim,
            metric: self.metric,
            segments: &self.segments,
        };
        let bytes = serde_json::to_vec(&payload).unwrap_or_default();
        crc32_digest(&bytes)
    }

    /// Refresh `self.crc32` and atomically write `<dir>/manifest` via `manifest.tmp`.
    ///
    /// Steps:
    /// 1. Write JSON to `manifest.tmp`.
    /// 2. `sync_all()` on `manifest.tmp`.
    /// 3. `fs::rename("manifest.tmp", "manifest")`.
    /// 4. On Unix, `sync_all()` on the parent directory fd.
    pub fn write_atomic(&mut self, dir: &Path) -> Result<(), StorageError> {
        self.crc32 = self.compute_crc();
        let json = serde_json::to_vec_pretty(self)
            .map_err(|e| StorageError::ManifestCorrupt(format!("serialize error: {e}")))?;

        let tmp_path = dir.join("manifest.tmp");
        let final_path = dir.join("manifest");

        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&json)?;
            file.sync_all()?;
        }

        fs::rename(&tmp_path, &final_path)?;

        #[cfg(unix)]
        {
            let dir_file = File::open(dir)?;
            dir_file.sync_all()?;
        }

        Ok(())
    }

    /// Read and validate `<dir>/manifest`.
    ///
    /// - Deletes any leftover `manifest.tmp` before reading.
    /// - If `<dir>/manifest` does not exist, returns `Ok(None)`.
    /// - If present, parses JSON, checks `version`, verifies `crc32`, and verifies
    ///   that every listed segment file exists on disk.
    pub fn read(dir: &Path) -> Result<Option<Self>, StorageError> {
        let tmp_path = dir.join("manifest.tmp");
        match fs::remove_file(&tmp_path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(StorageError::Io(e)),
        }

        let final_path = dir.join("manifest");
        let bytes = match fs::read(&final_path) {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(StorageError::Io(e)),
        };

        let manifest: Self = serde_json::from_slice(&bytes)
            .map_err(|e| StorageError::ManifestCorrupt(format!("invalid JSON: {e}")))?;

        if manifest.version != MANIFEST_VERSION {
            return Err(StorageError::VersionMismatch {
                found: manifest.version as u16,
                expected: MANIFEST_VERSION as u16,
            });
        }

        let expected_crc = manifest.compute_crc();
        if manifest.crc32 != expected_crc {
            return Err(StorageError::ManifestCorrupt(format!(
                "CRC mismatch: stored {:#010x}, computed {:#010x}",
                manifest.crc32, expected_crc
            )));
        }

        for seg in &manifest.segments {
            if !dir.join(&seg.filename).exists() {
                return Err(StorageError::MissingSegment { segment_id: seg.id });
            }
        }

        Ok(Some(manifest))
    }

    /// Read `<dir>/manifest` or initialize a fresh empty manifest if none exists.
    pub fn read_or_init(dir: &Path, dim: u32, metric: DistanceKind) -> Result<Self, StorageError> {
        match Self::read(dir)? {
            Some(m) => {
                if m.dim != dim {
                    return Err(StorageError::DimensionMismatch {
                        expected: dim as usize,
                        got: m.dim as usize,
                    });
                }
                let m_metric: DistanceKind = m.metric.into();
                if m_metric != metric {
                    return Err(StorageError::MetricMismatch {
                        expected: metric,
                        got: m_metric,
                    });
                }
                Ok(m)
            }
            None => Ok(Self::new(dim, metric)),
        }
    }
}
