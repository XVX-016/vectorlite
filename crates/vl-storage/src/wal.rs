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
    poisoned: AtomicBool,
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
            poisoned: AtomicBool::new(false),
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
        if self.poisoned.load(Ordering::Acquire) {
            return Err(StorageError::Poisoned);
        }
        let mut guard = self.inner.lock().map_err(|_| StorageError::Poisoned)?;
        if let Err(e) = guard.writer.write_all(buf) {
            self.poisoned.store(true, Ordering::Release);
            return Err(StorageError::Io(e));
        }
        if let Err(e) = guard.writer.flush() {
            self.poisoned.store(true, Ordering::Release);
            return Err(StorageError::Io(e));
        }
        if matches!(self.policy, FsyncPolicy::Always) {
            if let Err(e) = guard.writer.get_ref().sync_all() {
                self.poisoned.store(true, Ordering::Release);
                return Err(StorageError::Io(e));
            }
        }
        guard.bytes_written += buf.len() as u64;
        Ok(guard.bytes_written)
    }

    /// Flush and `sync_all` the underlying WAL file.
    pub fn sync(&self) -> Result<(), StorageError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(StorageError::Poisoned);
        }
        let mut guard = self.inner.lock().map_err(|_| StorageError::Poisoned)?;
        if let Err(e) = guard.writer.flush() {
            self.poisoned.store(true, Ordering::Release);
            return Err(StorageError::Io(e));
        }
        if let Err(e) = guard.writer.get_ref().sync_all() {
            self.poisoned.store(true, Ordering::Release);
            return Err(StorageError::Io(e));
        }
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
            let total_record_len = 4u64.saturating_add(payload_len).saturating_add(4);
            if payload_len < RECORD_META_SIZE as u64 || total_record_len > remaining {
                if repair {
                    truncate_to = Some(offset);
                    break;
                }
                return Err(StorageError::CorruptWal {
                    offset,
                    reason: format!(
                        "invalid payload_len {payload_len} (remaining {remaining} bytes)"
                    ),
                });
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
    use proptest::prelude::*;
    use std::io::{self, Cursor, Write};
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    fn temp_wal_path(name: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("vl_wal_test_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("wal-1.log");
        (dir, path)
    }

    struct MockStorageFile {
        inner: Cursor<Vec<u8>>,
        sync_count: Arc<AtomicUsize>,
        fail_write: Arc<AtomicBool>,
        fail_sync: Arc<AtomicBool>,
    }

    impl MockStorageFile {
        fn new(
            sync_count: Arc<AtomicUsize>,
            fail_write: Arc<AtomicBool>,
            fail_sync: Arc<AtomicBool>,
        ) -> Self {
            Self {
                inner: Cursor::new(Vec::new()),
                sync_count,
                fail_write,
                fail_sync,
            }
        }
    }

    impl Read for MockStorageFile {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.inner.read(buf)
        }
    }

    impl Write for MockStorageFile {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.fail_write.load(AtomicOrdering::Acquire) {
                return Err(io::Error::other("injected write error"));
            }
            self.inner.write(buf)
        }

        fn flush(&mut self) -> io::Result<()> {
            if self.fail_write.load(AtomicOrdering::Acquire) {
                return Err(io::Error::other("injected flush error"));
            }
            self.inner.flush()
        }
    }

    impl Seek for MockStorageFile {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    impl StorageFile for MockStorageFile {
        fn sync_all(&self) -> io::Result<()> {
            if self.fail_sync.load(AtomicOrdering::Acquire) {
                return Err(io::Error::other("injected sync error"));
            }
            self.sync_count.fetch_add(1, AtomicOrdering::AcqRel);
            Ok(())
        }

        fn set_len(&self, _size: u64) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn wal_roundtrip_100_mixed_records() {
        let (dir, path) = temp_wal_path("roundtrip_100");
        let mut expected = Vec::new();
        {
            let w = WalWriter::create(&path, 4, DistanceKind::L2, 10, FsyncPolicy::Always).unwrap();
            for i in 0..100u64 {
                let seq = 10 + i;
                if i % 3 == 0 {
                    w.append_delete(seq, VectorId(i)).unwrap();
                    expected.push(WalRecord::Delete {
                        seq,
                        id: VectorId(i),
                    });
                } else {
                    let v = vec![i as f32, (i + 1) as f32, 0.5, -1.0];
                    w.append_upsert(seq, VectorId(i), &v).unwrap();
                    expected.push(WalRecord::Upsert {
                        seq,
                        id: VectorId(i),
                        vector: v,
                    });
                }
            }
            w.close().unwrap();
        }
        let (hdr, recs, _) = WalReader::replay(&path, 4, DistanceKind::L2, false).unwrap();
        assert_eq!(hdr.start_seq, 10);
        assert_eq!(recs, expected);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_torn_tail_every_byte_offset() {
        let (dir, path) = temp_wal_path("torn_every_offset");
        {
            let w = WalWriter::create(&path, 3, DistanceKind::L2, 1, FsyncPolicy::Never).unwrap();
            w.append_upsert(1, VectorId(1), &[1.0, 2.0, 3.0]).unwrap();
            w.append_upsert(2, VectorId(2), &[4.0, 5.0, 6.0]).unwrap();
            w.close().unwrap();
        }
        let full = std::fs::read(&path).unwrap();
        let rec_len = 4 + RECORD_META_SIZE + 3 * 4 + 4; // 40 bytes
        let first_end = HEADER_SIZE + rec_len;

        for cut in (first_end + 1)..full.len() {
            std::fs::write(&path, &full[..cut]).unwrap();
            let (_, recs, final_len) = WalReader::replay(&path, 3, DistanceKind::L2, true).unwrap();
            assert_eq!(recs.len(), 1, "cut={cut}");
            assert_eq!(recs[0].seq(), 1);
            assert_eq!(final_len, first_end as u64);
            assert_eq!(std::fs::metadata(&path).unwrap().len(), first_end as u64);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_mid_file_corruption_errors_unless_repair() {
        let (dir, path) = temp_wal_path("mid_corrupt");
        {
            let w = WalWriter::create(&path, 2, DistanceKind::L2, 1, FsyncPolicy::Never).unwrap();
            w.append_upsert(1, VectorId(1), &[1.0, 2.0]).unwrap();
            w.append_upsert(2, VectorId(2), &[3.0, 4.0]).unwrap();
            w.close().unwrap();
        }
        {
            let mut data = std::fs::read(&path).unwrap();
            data[30] ^= 0xFF;
            std::fs::write(&path, &data).unwrap();
        }
        let err = WalReader::replay(&path, 2, DistanceKind::L2, false).unwrap_err();
        assert!(matches!(err, StorageError::CorruptWal { .. }));

        let (_, recs, _) = WalReader::replay(&path, 2, DistanceKind::L2, true).unwrap();
        assert!(recs.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_exhaustive_single_byte_flip() {
        let (dir, path) = temp_wal_path("exhaustive_flip");
        let mut expected = Vec::new();
        {
            let w = WalWriter::create(&path, 2, DistanceKind::L2, 1, FsyncPolicy::Never).unwrap();
            for i in 1..=10u64 {
                if i % 4 == 0 {
                    w.append_delete(i, VectorId(i)).unwrap();
                    expected.push(WalRecord::Delete {
                        seq: i,
                        id: VectorId(i),
                    });
                } else {
                    let v = vec![i as f32, -(i as f32)];
                    w.append_upsert(i, VectorId(i), &v).unwrap();
                    expected.push(WalRecord::Upsert {
                        seq: i,
                        id: VectorId(i),
                        vector: v,
                    });
                }
            }
            w.close().unwrap();
        }
        let orig = std::fs::read(&path).unwrap();
        for pos in 0..orig.len() {
            let mut corrupted = orig.clone();
            corrupted[pos] ^= 0x01;
            std::fs::write(&path, &corrupted).unwrap();
            let res = WalReader::replay(&path, 2, DistanceKind::L2, false);
            if pos < HEADER_SIZE {
                assert!(
                    res.is_err(),
                    "header flip at byte {pos} must return an error"
                );
            } else {
                match res {
                    Ok((_, recs, _)) => {
                        assert!(recs.len() <= expected.len());
                        assert_eq!(&recs[..], &expected[..recs.len()]);
                    }
                    Err(StorageError::CorruptWal { .. })
                    | Err(StorageError::ChecksumMismatch { .. })
                    | Err(StorageError::VersionMismatch { .. })
                    | Err(StorageError::DimensionMismatch { .. })
                    | Err(StorageError::MetricMismatch { .. }) => {}
                    Err(other) => panic!("unexpected error at pos {pos}: {other:?}"),
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_bounds_and_invalid_lengths_and_kind() {
        let (dir, path) = temp_wal_path("bounds");
        let hdr = WalHeader {
            version: WAL_VERSION,
            metric: DistanceKind::L2,
            dim: 2,
            start_seq: 1,
        };

        // 1. payload_len = u32::MAX (must not allocate)
        {
            let mut buf = hdr.to_bytes().to_vec();
            buf.extend_from_slice(&u32::MAX.to_le_bytes());
            buf.extend_from_slice(&[0u8; 32]);
            std::fs::write(&path, &buf).unwrap();
            assert!(matches!(
                WalReader::replay(&path, 2, DistanceKind::L2, false),
                Err(StorageError::CorruptWal { .. })
            ));
        }

        // 2. payload_len = 0
        {
            let mut buf = hdr.to_bytes().to_vec();
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&[0u8; 32]);
            std::fs::write(&path, &buf).unwrap();
            assert!(matches!(
                WalReader::replay(&path, 2, DistanceKind::L2, false),
                Err(StorageError::CorruptWal { .. })
            ));
        }

        // 3. payload_len too small (< 20)
        {
            let mut buf = hdr.to_bytes().to_vec();
            buf.extend_from_slice(&10u32.to_le_bytes());
            buf.extend_from_slice(&[0u8; 32]);
            std::fs::write(&path, &buf).unwrap();
            assert!(matches!(
                WalReader::replay(&path, 2, DistanceKind::L2, false),
                Err(StorageError::CorruptWal { .. })
            ));
        }

        // 4. Unknown kind byte with valid CRC
        {
            let mut buf = hdr.to_bytes().to_vec();
            let mut frame = Vec::new();
            frame.extend_from_slice(&(RECORD_META_SIZE as u32).to_le_bytes());
            frame.extend_from_slice(&1u64.to_le_bytes());
            frame.push(0x99); // unknown kind
            frame.extend_from_slice(&[0u8; 3]);
            frame.extend_from_slice(&1u64.to_le_bytes());
            let crc = crc32_digest(&frame);
            buf.extend_from_slice(&frame);
            buf.extend_from_slice(&crc.to_le_bytes());
            buf.push(0);
            std::fs::write(&path, &buf).unwrap();
            assert!(matches!(
                WalReader::replay(&path, 2, DistanceKind::L2, false),
                Err(StorageError::CorruptWal { .. })
            ));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_header_validation_and_dim_mismatch() {
        let (dir, path) = temp_wal_path("header_val");
        let hdr = WalHeader {
            version: WAL_VERSION,
            metric: DistanceKind::L2,
            dim: 3,
            start_seq: 1,
        };
        let valid_hdr = hdr.to_bytes();

        // Bad magic
        let mut bad_magic = valid_hdr;
        bad_magic[0] = b'X';
        std::fs::write(&path, bad_magic).unwrap();
        assert!(matches!(
            WalReader::replay(&path, 3, DistanceKind::L2, false),
            Err(StorageError::CorruptWal { .. })
        ));

        // Bad header CRC
        let mut bad_crc = valid_hdr;
        bad_crc[23] ^= 1;
        std::fs::write(&path, bad_crc).unwrap();
        assert!(matches!(
            WalReader::replay(&path, 3, DistanceKind::L2, false),
            Err(StorageError::CorruptWal { .. })
        ));

        // Wrong version (with valid CRC)
        let mut wrong_ver = valid_hdr;
        wrong_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
        let crc = crc32_digest(&wrong_ver[0..20]);
        wrong_ver[20..24].copy_from_slice(&crc.to_le_bytes());
        std::fs::write(&path, wrong_ver).unwrap();
        assert!(matches!(
            WalReader::replay(&path, 3, DistanceKind::L2, false),
            Err(StorageError::VersionMismatch {
                found: 99,
                expected: 1
            })
        ));

        // Dim mismatch against expected
        std::fs::write(&path, valid_hdr).unwrap();
        assert!(matches!(
            WalReader::replay(&path, 4, DistanceKind::L2, false),
            Err(StorageError::DimensionMismatch {
                expected: 4,
                got: 3
            })
        ));

        // Record data length disagrees with header dim
        let mut buf = valid_hdr.to_vec();
        let mut frame = Vec::new();
        frame.extend_from_slice(&((RECORD_META_SIZE + 4) as u32).to_le_bytes());
        frame.extend_from_slice(&1u64.to_le_bytes());
        frame.push(KIND_UPSERT);
        frame.extend_from_slice(&[0u8; 3]);
        frame.extend_from_slice(&1u64.to_le_bytes());
        frame.extend_from_slice(&1.0f32.to_le_bytes());
        let rcrc = crc32_digest(&frame);
        buf.extend_from_slice(&frame);
        buf.extend_from_slice(&rcrc.to_le_bytes());
        buf.push(0);
        std::fs::write(&path, &buf).unwrap();
        assert!(matches!(
            WalReader::replay(&path, 3, DistanceKind::L2, false),
            Err(StorageError::CorruptWal { .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_reopen_and_append_after_torn_tail() {
        let (dir, path) = temp_wal_path("reopen_append");
        {
            let w = WalWriter::create(&path, 2, DistanceKind::L2, 1, FsyncPolicy::Always).unwrap();
            w.append_upsert(1, VectorId(1), &[1.0, 2.0]).unwrap();
            w.append_upsert(2, VectorId(2), &[3.0, 4.0]).unwrap();
            w.close().unwrap();
        }
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(&[0x12, 0x00, 0x00, 0x00, 0xAA]).unwrap();
        }
        let (_, recs, _) = WalReader::replay(&path, 2, DistanceKind::L2, true).unwrap();
        assert_eq!(recs.len(), 2);

        {
            let w = WalWriter::open_append(&path, 2, FsyncPolicy::Always).unwrap();
            w.append_upsert(3, VectorId(3), &[5.0, 6.0]).unwrap();
            w.close().unwrap();
        }
        let (_, recs2, _) = WalReader::replay(&path, 2, DistanceKind::L2, false).unwrap();
        assert_eq!(recs2.len(), 3);
        assert_eq!(recs2[2].seq(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_record_crc_covers_payload_len() {
        let (dir, path) = temp_wal_path("crc_payload_len");
        {
            let w = WalWriter::create(&path, 2, DistanceKind::L2, 1, FsyncPolicy::Never).unwrap();
            w.append_upsert(1, VectorId(1), &[1.0, 2.0]).unwrap();
            w.close().unwrap();
        }
        let data = std::fs::read(&path).unwrap();
        let rec = &data[HEADER_SIZE..];
        let stored_crc = u32::from_le_bytes(rec[rec.len() - 4..].try_into().unwrap());
        let expected_crc = crc32_digest(&rec[..rec.len() - 4]);
        assert_eq!(
            stored_crc, expected_crc,
            "record_crc must cover payload_len as well as payload"
        );
        let mut bad = data;
        bad[HEADER_SIZE] ^= 0x01;
        std::fs::write(&path, &bad).unwrap();
        assert!(WalReader::replay(&path, 2, DistanceKind::L2, false).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_fsync_policies_and_interval_shutdown() {
        let hdr = WalHeader {
            version: WAL_VERSION,
            metric: DistanceKind::L2,
            dim: 2,
            start_seq: 1,
        };

        let syncs_always = Arc::new(AtomicUsize::new(0));
        let mock_a = MockStorageFile::new(
            Arc::clone(&syncs_always),
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let w_a = WalWriter::from_file(mock_a, hdr, 0, FsyncPolicy::Always, true).unwrap();
        assert_eq!(syncs_always.load(AtomicOrdering::Acquire), 1);
        w_a.append_upsert(1, VectorId(1), &[1.0, 2.0]).unwrap();
        w_a.append_delete(2, VectorId(1)).unwrap();
        assert_eq!(syncs_always.load(AtomicOrdering::Acquire), 3);

        let syncs_never = Arc::new(AtomicUsize::new(0));
        let mock_n = MockStorageFile::new(
            Arc::clone(&syncs_never),
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let w_n = WalWriter::from_file(mock_n, hdr, 0, FsyncPolicy::Never, true).unwrap();
        w_n.append_upsert(1, VectorId(1), &[1.0, 2.0]).unwrap();
        assert_eq!(syncs_never.load(AtomicOrdering::Acquire), 0);

        let (dir, path) = temp_wal_path("interval_sync");
        let w_i = Arc::new(
            WalWriter::create(
                &path,
                2,
                DistanceKind::L2,
                1,
                FsyncPolicy::Interval(Duration::from_millis(10)),
            )
            .unwrap(),
        );
        w_i.start_interval_sync();
        w_i.append_upsert(1, VectorId(1), &[1.0, 2.0]).unwrap();
        std::thread::sleep(Duration::from_millis(30));
        w_i.close().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_error_injection_poisons_writer() {
        let hdr = WalHeader {
            version: WAL_VERSION,
            metric: DistanceKind::L2,
            dim: 2,
            start_seq: 1,
        };

        let fail_write = Arc::new(AtomicBool::new(false));
        let mock_w = MockStorageFile::new(
            Arc::new(AtomicUsize::new(0)),
            Arc::clone(&fail_write),
            Arc::new(AtomicBool::new(false)),
        );
        let writer = WalWriter::from_file(mock_w, hdr, 0, FsyncPolicy::Always, true).unwrap();
        fail_write.store(true, AtomicOrdering::Release);
        assert!(writer.append_upsert(1, VectorId(1), &[1.0, 2.0]).is_err());
        fail_write.store(false, AtomicOrdering::Release);
        assert!(matches!(
            writer.append_upsert(2, VectorId(2), &[1.0, 2.0]),
            Err(StorageError::Poisoned)
        ));

        let fail_sync = Arc::new(AtomicBool::new(false));
        let mock_s = MockStorageFile::new(
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&fail_sync),
        );
        let writer_s = WalWriter::from_file(mock_s, hdr, 0, FsyncPolicy::Always, true).unwrap();
        fail_sync.store(true, AtomicOrdering::Release);
        assert!(writer_s.append_delete(1, VectorId(1)).is_err());
        fail_sync.store(false, AtomicOrdering::Release);
        assert!(matches!(
            writer_s.append_delete(2, VectorId(2)),
            Err(StorageError::Poisoned)
        ));
    }

    #[test]
    fn wal_concurrency_8_threads_1000_records_each() {
        let (dir, path) = temp_wal_path("concurrency_8t");
        let w =
            Arc::new(WalWriter::create(&path, 2, DistanceKind::L2, 1, FsyncPolicy::Never).unwrap());
        let next_seq = Arc::new(std::sync::atomic::AtomicU64::new(1));
        let mut handles = Vec::new();
        for t in 0..8u64 {
            let w_c = Arc::clone(&w);
            let seq_c = Arc::clone(&next_seq);
            handles.push(std::thread::spawn(move || {
                for i in 0..1000u64 {
                    let seq = seq_c.fetch_add(1, AtomicOrdering::AcqRel);
                    let id = VectorId(t * 1000 + i);
                    w_c.append_upsert(seq, id, &[t as f32, i as f32]).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        w.close().unwrap();

        let (_, recs, _) = WalReader::replay(&path, 2, DistanceKind::L2, false).unwrap();
        assert_eq!(recs.len(), 8000);
        let mut seqs: Vec<u64> = recs.iter().map(|r| r.seq()).collect();
        seqs.sort_unstable();
        seqs.dedup();
        assert_eq!(seqs.len(), 8000);
        let _ = std::fs::remove_dir_all(&dir);
    }

    proptest! {
        #[test]
        fn prop_wal_roundtrip(ops in proptest::collection::vec(
            (proptest::bool::ANY, 0u64..10000, proptest::collection::vec(-100.0f32..100.0f32, 4)),
            0..50
        )) {
            let (dir, path) = temp_wal_path("proptest");
            let mut expected = Vec::new();
            {
                let w = WalWriter::create(&path, 4, DistanceKind::L2, 1, FsyncPolicy::Never).unwrap();
                for (idx, (is_del, id, vec)) in ops.into_iter().enumerate() {
                    let seq = (idx + 1) as u64;
                    if is_del {
                        w.append_delete(seq, VectorId(id)).unwrap();
                        expected.push(WalRecord::Delete { seq, id: VectorId(id) });
                    } else {
                        w.append_upsert(seq, VectorId(id), &vec).unwrap();
                        expected.push(WalRecord::Upsert { seq, id: VectorId(id), vector: vec });
                    }
                }
                w.close().unwrap();
            }
            let (_, recs, _) = WalReader::replay(&path, 4, DistanceKind::L2, false).unwrap();
            prop_assert_eq!(recs, expected);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
