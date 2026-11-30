//! Write-Ahead Log (WAL) writer and reader.
//!
//! File layout (`wal-<gen>.log`):
//! - Header (24 bytes): `magic(4)="VLWA"`, `version(2)=1`, `metric(1)`, `_reserved(1)`,
//!   `dim(4)`, `start_seq(8)`, `header_crc(4)`.
//! - Records: `[payload_len: u32][seq: u64][kind: u8][reserved: 3B][ext_id: u64][data][record_crc: u32]`.
//!   `record_crc` covers `[payload_len .. data_end]`.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use vl_core::{DistanceKind, VectorId};

use crate::checksum::{crc32_digest, verify_crc32};
use crate::{FsyncPolicy, StorageError, StorageFile};

const WAL_MAGIC: &[u8; 4] = b"VLWA";
const WAL_VERSION: u16 = 1;
const HEADER_SIZE: usize = 24;
const RECORD_META_SIZE: usize = 20; // seq(8) + kind(1) + reserved(3) + ext_id(8)
const KIND_UPSERT: u8 = 0x01;
const KIND_DELETE: u8 = 0x02;

fn metric_to_u8(m: DistanceKind) -> u8 {
    match m {
        DistanceKind::L2 => 0,
        DistanceKind::Cosine => 1,
        DistanceKind::InnerProduct => 2,
    }
}

fn u8_to_metric(b: u8) -> Result<DistanceKind, StorageError> {
    match b {
        0 => Ok(DistanceKind::L2),
        1 => Ok(DistanceKind::Cosine),
        2 => Ok(DistanceKind::InnerProduct),
        _ => Err(StorageError::CorruptWal {
            offset: 6,
            reason: format!("invalid metric byte {b}"),
        }),
    }
}

/// Parsed WAL file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalHeader {
    /// Format version.
    pub version: u16,
    /// Distance metric.
    pub metric: DistanceKind,
    /// Vector dimensionality.
    pub dim: u32,
    /// Starting global sequence number for this WAL.
    pub start_seq: u64,
}

impl WalHeader {
    /// Encode header to 24 bytes including `header_crc`.
    pub fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..4].copy_from_slice(WAL_MAGIC);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6] = metric_to_u8(self.metric);
        buf[7] = 0;
        buf[8..12].copy_from_slice(&self.dim.to_le_bytes());
        buf[12..20].copy_from_slice(&self.start_seq.to_le_bytes());
        let crc = crc32_digest(&buf[0..20]);
        buf[20..24].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    /// Decode and verify header from 24 bytes.
    pub fn from_bytes(buf: &[u8; HEADER_SIZE]) -> Result<Self, StorageError> {
        if &buf[0..4] != WAL_MAGIC {
            return Err(StorageError::CorruptWal {
                offset: 0,
                reason: "invalid WAL magic".into(),
            });
        }
        let expected_crc = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
        verify_crc32(&buf[0..20], expected_crc, 0).map_err(|_| StorageError::CorruptWal {
            offset: 0,
            reason: "WAL header CRC mismatch".into(),
        })?;
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != WAL_VERSION {
            return Err(StorageError::VersionMismatch {
                found: version,
                expected: WAL_VERSION,
            });
        }
        let metric = u8_to_metric(buf[6])?;
        let dim = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let start_seq = u64::from_le_bytes([
            buf[12], buf[13], buf[14], buf[15], buf[16], buf[17], buf[18], buf[19],
        ]);
        Ok(Self {
            version,
            metric,
            dim,
            start_seq,
        })
    }
}

/// A single WAL record.
#[derive(Debug, Clone, PartialEq)]
pub enum WalRecord {
    /// Insert or update a vector.
    Upsert {
        /// Global sequence number.
        seq: u64,
        /// External vector ID.
        id: VectorId,
        /// Vector data.
        vector: Vec<f32>,
    },
    /// Delete a vector by ID.
    Delete {
        /// Global sequence number.
        seq: u64,
        /// External vector ID.
        id: VectorId,
    },
}

impl WalRecord {
    /// Return the global sequence number of this record.
    pub fn seq(&self) -> u64 {
        match self {
            WalRecord::Upsert { seq, .. } | WalRecord::Delete { seq, .. } => *seq,
        }
    }
}

struct WalInner<F: StorageFile> {
    writer: BufWriter<F>,
    bytes_written: u64,
}

/// Thread-safe WAL writer generic over `StorageFile`.
pub struct WalWriter<F: StorageFile = File> {
    inner: Mutex<WalInner<F>>,
    dim: usize,
    policy: FsyncPolicy,
    stop_flag: Arc<AtomicBool>,
    sync_thread: Mutex<Option<JoinHandle<()>>>,
}

impl WalWriter<File> {
    /// Create or open a WAL file at `path` with the given header and fsync policy.
    pub fn create(
        path: &Path,
        dim: usize,
        metric: DistanceKind,
        start_seq: u64,
        policy: FsyncPolicy,
    ) -> Result<Self, StorageError> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        let header = WalHeader {
            version: WAL_VERSION,
            metric,
            dim: dim as u32,
            start_seq,
        };
        Self::from_file(file, header, 0, policy, true)
    }

    /// Open an existing WAL file for appending at `current_len`.
    pub fn open_append(path: &Path, dim: usize, policy: FsyncPolicy) -> Result<Self, StorageError> {
        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
        let len = file.seek(SeekFrom::End(0))?;
        let dummy_header = WalHeader {
            version: WAL_VERSION,
            metric: DistanceKind::L2,
            dim: dim as u32,
            start_seq: 0,
        };
        Self::from_file(file, dummy_header, len, policy, false)
    }
}

impl<F: StorageFile + 'static> WalWriter<F> {
    /// Construct a `WalWriter` from an already-opened `StorageFile`.
    pub fn from_file(
        mut file: F,
        header: WalHeader,
        initial_len: u64,
        policy: FsyncPolicy,
        write_header: bool,
    ) -> Result<Self, StorageError> {
        let mut bytes_written = initial_len;
        if write_header {
            let hdr = header.to_bytes();
            file.write_all(&hdr)?;
            file.flush()?;
            if matches!(policy, FsyncPolicy::Always) {
                file.sync_all()?;
            }
            bytes_written = HEADER_SIZE as u64;
        }
        let inner = Mutex::new(WalInner {
            writer: BufWriter::new(file),
            bytes_written,
        });
        let stop_flag = Arc::new(AtomicBool::new(false));
        Ok(Self {
            inner,
            dim: header.dim as usize,
            policy,
            stop_flag,
            sync_thread: Mutex::new(None),
        })
    }

    /// Current file size in bytes.
    pub fn bytes_written(&self) -> u64 {
        self.inner.lock().map(|g| g.bytes_written).unwrap_or(0)
    }

    /// Append an `Upsert` record with the given global `seq`.
    pub fn append_upsert(
        &self,
        seq: u64,
        id: VectorId,
        vector: &[f32],
    ) -> Result<u64, StorageError> {
        if vector.len() != self.dim {
            return Err(StorageError::DimensionMismatch {
                expected: self.dim,
                got: vector.len(),
            });
        }
        let payload_len = (RECORD_META_SIZE + self.dim * 4) as u32;
        let mut buf = Vec::with_capacity(4 + payload_len as usize + 4);
        buf.extend_from_slice(&payload_len.to_le_bytes());
        buf.extend_from_slice(&seq.to_le_bytes());
        buf.push(KIND_UPSERT);
        buf.extend_from_slice(&[0u8; 3]);
        buf.extend_from_slice(&id.0.to_le_bytes());
        for &v in vector {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let crc = crc32_digest(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        self.write_raw(&buf)
    }

    /// Append a `Delete` record with the given global `seq`.
    pub fn append_delete(&self, seq: u64, id: VectorId) -> Result<u64, StorageError> {
        let payload_len = RECORD_META_SIZE as u32;
        let mut buf = Vec::with_capacity(4 + payload_len as usize + 4);
        buf.extend_from_slice(&payload_len.to_le_bytes());
        buf.extend_from_slice(&seq.to_le_bytes());
        buf.push(KIND_DELETE);
        buf.extend_from_slice(&[0u8; 3]);
        buf.extend_from_slice(&id.0.to_le_bytes());
        let crc = crc32_digest(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        self.write_raw(&buf)
    }

    fn write_raw(&self, buf: &[u8]) -> Result<u64, StorageError> {
        let mut guard = self.inner.lock().map_err(|_| StorageError::Poisoned)?;
        guard.writer.write_all(buf)?;
        guard.writer.flush()?;
        if matches!(self.policy, FsyncPolicy::Always) {
            guard.writer.get_ref().sync_all()?;
        }
        guard.bytes_written += buf.len() as u64;
        Ok(guard.bytes_written)
    }

    /// Flush and `sync_all` the underlying WAL file.
    pub fn sync(&self) -> Result<(), StorageError> {
        let mut guard = self.inner.lock().map_err(|_| StorageError::Poisoned)?;
        guard.writer.flush()?;
        guard.writer.get_ref().sync_all()?;
        Ok(())
    }

    /// Close the WAL writer, stopping any background sync thread.
    pub fn close(&self) -> Result<(), StorageError> {
        self.stop_flag.store(true, Ordering::Release);
        if let Ok(mut th) = self.sync_thread.lock() {
            if let Some(handle) = th.take() {
                let _ = handle.join();
            }
        }
        self.sync()
    }
}

impl WalWriter<File> {
    /// Start background interval fsync thread if `FsyncPolicy::Interval` is configured.
    pub fn start_interval_sync(self: &Arc<Self>) {
        if let FsyncPolicy::Interval(dur) = self.policy {
            let weak = Arc::downgrade(self);
            let stop = Arc::clone(&self.stop_flag);
            let handle = std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    std::thread::sleep(dur.min(Duration::from_millis(50)));
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    if let Some(w) = weak.upgrade() {
                        let _ = w.sync();
                    } else {
                        break;
                    }
                }
            });
            if let Ok(mut th) = self.sync_thread.lock() {
                *th = Some(handle);
            }
        }
    }
}

/// WAL reader with strict torn-tail and bounds checking.
pub struct WalReader;

impl WalReader {
    /// Replay records from `path`, verifying `expected_dim` and `expected_metric`.
    ///
    /// - `repair`: if `false`, a bad CRC with trailing bytes returns `StorageError::CorruptWal`.
    ///   If `true` (or if the bad record is the last record at EOF), truncates at the bad record.
    pub fn replay(
        path: &Path,
        expected_dim: usize,
        expected_metric: DistanceKind,
        repair: bool,
    ) -> Result<(WalHeader, Vec<WalRecord>, u64), StorageError> {
        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
        let file_len = file.seek(SeekFrom::End(0))?;
        file.seek(SeekFrom::Start(0))?;

        if file_len < HEADER_SIZE as u64 {
            return Err(StorageError::CorruptWal {
                offset: 0,
                reason: "WAL file shorter than header".into(),
            });
        }

        let mut hdr_buf = [0u8; HEADER_SIZE];
        file.read_exact(&mut hdr_buf)?;
        let header = WalHeader::from_bytes(&hdr_buf)?;
        if header.dim as usize != expected_dim {
            return Err(StorageError::DimensionMismatch {
                expected: expected_dim,
                got: header.dim as usize,
            });
        }
        if header.metric != expected_metric {
            return Err(StorageError::MetricMismatch {
                expected: expected_metric,
                got: header.metric,
            });
        }

        let mut records = Vec::new();
        let mut offset = HEADER_SIZE as u64;
        let mut truncate_to: Option<u64> = None;

        while offset < file_len {
            let remaining = file_len - offset;
            if remaining < 4 + RECORD_META_SIZE as u64 + 4 {
                // Partial record header at EOF -> torn tail.
                truncate_to = Some(offset);
                break;
            }

            let mut len_buf = [0u8; 4];
            file.read_exact(&mut len_buf)?;
            let payload_len = u32::from_le_bytes(len_buf) as u64;

            // Bounds check payload_len against remaining file bytes before allocating.
            if payload_len < RECORD_META_SIZE as u64 || 4 + payload_len + 4 > remaining {
                // If this is the last bytes in the file, treat as torn tail; otherwise corrupt.
                if repair || 4 + payload_len + 4 > remaining {
                    truncate_to = Some(offset);
                    break;
                }
            }

            let mut frame = vec![0u8; 4 + payload_len as usize];
            frame[0..4].copy_from_slice(&len_buf);
            file.read_exact(&mut frame[4..])?;

            let mut crc_buf = [0u8; 4];
            file.read_exact(&mut crc_buf)?;
            let expected_crc = u32::from_le_bytes(crc_buf);
            let actual_crc = crc32_digest(&frame);

            let record_end = offset + 4 + payload_len + 4;
            if actual_crc != expected_crc {
                if record_end == file_len || repair {
                    truncate_to = Some(offset);
                    break;
                } else {
                    return Err(StorageError::CorruptWal {
                        offset,
                        reason: "record CRC mismatch followed by more data".into(),
                    });
                }
            }

            let seq = u64::from_le_bytes(frame[4..12].try_into().unwrap_or([0; 8]));
            let kind = frame[12];
            let ext_id = VectorId(u64::from_le_bytes(
                frame[16..24].try_into().unwrap_or([0; 8]),
            ));
            let data = &frame[24..];

            match kind {
                KIND_UPSERT => {
                    let expected_bytes = expected_dim * 4;
                    if data.len() != expected_bytes {
                        if record_end == file_len || repair {
                            truncate_to = Some(offset);
                            break;
                        }
                        return Err(StorageError::CorruptWal {
                            offset,
                            reason: format!(
                                "upsert data len {} != expected {}",
                                data.len(),
                                expected_bytes
                            ),
                        });
                    }
                    let mut vector = Vec::with_capacity(expected_dim);
                    for chunk in data.chunks_exact(4) {
                        vector.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    }
                    records.push(WalRecord::Upsert {
                        seq,
                        id: ext_id,
                        vector,
                    });
                }
                KIND_DELETE => {
                    if !data.is_empty() {
                        if record_end == file_len || repair {
                            truncate_to = Some(offset);
                            break;
                        }
                        return Err(StorageError::CorruptWal {
                            offset,
                            reason: "delete record has non-empty payload".into(),
                        });
                    }
                    records.push(WalRecord::Delete { seq, id: ext_id });
                }
                _ => {
                    if record_end == file_len || repair {
                        truncate_to = Some(offset);
                        break;
                    }
                    return Err(StorageError::CorruptWal {
                        offset,
                        reason: format!("unknown record kind {kind}"),
                    });
                }
            }

            offset = record_end;
        }

        let final_len = if let Some(trunc) = truncate_to {
            file.set_len(trunc)?;
            file.sync_all()?;
            trunc
        } else {
            file_len
        };

        Ok((header, records, final_len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn wal_roundtrip_and_torn_tail() {
        let dir = std::env::temp_dir().join("vl_wal_test_torn");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("wal-1.log");

        {
            let w = WalWriter::create(&path, 3, DistanceKind::L2, 1, FsyncPolicy::Always).unwrap();
            for i in 1..=10u64 {
                w.append_upsert(i, VectorId(i), &[i as f32, 0.0, 1.0])
                    .unwrap();
            }
            w.append_delete(11, VectorId(5)).unwrap();
            w.close().unwrap();
        }

        // Append torn tail bytes at EOF
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(&[0x10, 0x00, 0x00, 0x00, 0xDE, 0xAD]).unwrap();
        }

        let (hdr, recs, _) = WalReader::replay(&path, 3, DistanceKind::L2, false).unwrap();
        assert_eq!(hdr.start_seq, 1);
        assert_eq!(recs.len(), 11);
        assert_eq!(
            recs[10],
            WalRecord::Delete {
                seq: 11,
                id: VectorId(5)
            }
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_mid_file_corruption_errors_unless_repair() {
        let dir = std::env::temp_dir().join("vl_wal_test_mid_corrupt");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("wal-1.log");

        {
            let w = WalWriter::create(&path, 2, DistanceKind::L2, 1, FsyncPolicy::Never).unwrap();
            w.append_upsert(1, VectorId(1), &[1.0, 2.0]).unwrap();
            w.append_upsert(2, VectorId(2), &[3.0, 4.0]).unwrap();
            w.close().unwrap();
        }

        // Flip a byte in the first record's payload (after 24-byte header)
        {
            let mut data = std::fs::read(&path).unwrap();
            data[30] ^= 0xFF;
            std::fs::write(&path, &data).unwrap();
        }

        let err = WalReader::replay(&path, 2, DistanceKind::L2, false).unwrap_err();
        assert!(matches!(err, StorageError::CorruptWal { .. }));

        // With repair = true, it truncates at the bad record
        let (_, recs, _) = WalReader::replay(&path, 2, DistanceKind::L2, true).unwrap();
        assert!(recs.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
