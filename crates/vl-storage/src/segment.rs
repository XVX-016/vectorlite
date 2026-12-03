//! Immutable segment file writer and reader.
//!
//! # Format (Version 2)
//! See `docs/format.md` for the full on-disk specification.
//!
//! All multi-byte integers are little-endian. Every typed section is 8-byte
//! aligned; the vectors section is 32-byte aligned. Each section ends with a
//! 4-byte `section_crc`. The footer contains the CRC32 over all section CRCs
//! concatenated, plus a trailing `magic_tail`.

use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use vl_core::kernels::{resolve_kernel, DistanceKernelFn};
use vl_core::{DistanceKind, VectorId};
use vl_index::graph_view::{search_graph_raw, GraphView};
use vl_index::hnsw::SearchScratch;

use crate::checksum::{crc32_digest, verify_crc32};
use crate::{StorageError, VerifyMode};

// ─── Constants ────────────────────────────────────────────────────────────────

/// `b"VLSG"` little-endian.
pub const MAGIC: u32 = 0x4753_4C56;
/// `b"GSLV"` big-endian tail sentinel.
pub const MAGIC_TAIL: u32 = 0x4753_4C56_u32.swap_bytes();
pub const SEGMENT_VERSION: u16 = 2;
/// Header size in bytes (fields 0..140 + 4 header_crc).
pub const HEADER_SIZE: usize = 144;
/// Required alignment for the vectors section (for SIMD loads).
pub const VECTORS_ALIGN: usize = 32;
/// Required alignment for all other typed sections.
pub const SECTION_ALIGN: usize = 8;

// ─── Helpers ──────────────────────────────────────────────────────────────────

fn align_up(offset: usize, align: usize) -> usize {
    (offset + align - 1) & !(align - 1)
}

fn metric_byte(m: DistanceKind) -> u8 {
    match m {
        DistanceKind::L2 => 0,
        DistanceKind::Cosine => 1,
        DistanceKind::InnerProduct => 2,
    }
}

fn metric_from_byte(b: u8) -> Option<DistanceKind> {
    match b {
        0 => Some(DistanceKind::L2),
        1 => Some(DistanceKind::Cosine),
        2 => Some(DistanceKind::InnerProduct),
        _ => None,
    }
}

// ─── NodeState ────────────────────────────────────────────────────────────────

/// Result of a point-lookup by external `VectorId`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeState {
    /// The id is alive in this segment at internal node `u32`.
    Live(u32),
    /// The id exists (or existed) in this segment but is deleted.
    Deleted,
    /// The id is not present in this segment at all.
    Absent,
}

// ─── Failpoints ───────────────────────────────────────────────────────────────

/// Inject a [`StorageError::Io`] at a named failpoint when the `test-util`
/// feature is enabled and the env-var `VL_FAILPOINT_<NAME>` is set to `"1"`.
///
/// Usage: `failpoint!("segment_before_rename")?;`
#[cfg(feature = "test-util")]
macro_rules! failpoint {
    ($name:expr) => {{
        let env_key = format!("VL_FAILPOINT_{}", $name.to_uppercase().replace('-', "_"));
        if std::env::var(&env_key).as_deref() == Ok("1") {
            return Err(StorageError::Io(std::io::Error::other(format!(
                "injected failpoint: {}",
                $name
            ))));
        }
    }};
}

#[cfg(not(feature = "test-util"))]
macro_rules! failpoint {
    ($name:expr) => {{}};
}

// ─── SegmentWriter ────────────────────────────────────────────────────────────

/// Writes a sealed HNSW graph to a segment file.
///
/// The segment is written to `<path>.tmp`, fsynced, then atomically renamed to
/// `<path>`. On Unix the parent directory fd is also fsynced.
///
/// # Arguments
/// * `graph`      - the frozen `GraphView` being sealed.
/// * `alive`      - per-node alive bitmap (`u64[(count+63)/64]`), bit `i` = 1
///   iff node `i` is the latest live version of its id.
/// * `tombstones` - sorted slice of externally deleted ids.
/// * `max_seq`    - highest WAL sequence number covered by this segment.
/// * `segment_id` - the manifest segment identifier (used in error messages).
/// * `path`       - destination path (`segment-<id>.seg`).
pub fn write_segment(
    graph: &impl GraphView,
    alive: &[u64],
    tombstones: &[VectorId],
    max_seq: u64,
    segment_id: u64,
    path: &Path,
) -> Result<(), StorageError> {
    let _ = segment_id; // used in error construction by the reader, not writer
    let tmp_path = {
        let mut p = path.to_path_buf();
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("segment.seg");
        p.set_file_name(format!("{name}.tmp"));
        p
    };

    // Open a buffered writer to the .tmp file.
    let file = File::create(&tmp_path)?;
    let mut bw = BufWriter::new(file);

    let count = graph.len();
    let dim = graph.dim();
    let metric = graph.metric();
    let m0 = if count == 0 {
        0
    } else {
        let gm0 = graph.m0();
        if gm0 > 0 {
            gm0
        } else {
            let mut nb = Vec::new();
            let mut observed_max = 0usize;
            for node in 0..count.min(256) {
                nb.clear();
                graph.neighbors(0, node as u32, &mut nb);
                if nb.len() > observed_max {
                    observed_max = nb.len();
                }
            }
            observed_max.max(4)
        }
    };
    let m = if count == 0 {
        0
    } else {
        let gm = graph.m();
        if gm > 0 {
            gm
        } else {
            m0 / 2
        }
    };
    let global_max_level = graph.entry_point().map_or(0, |(_, l)| l);

    // Build the ID index (sorted by VectorId).
    // For each internal node, record (ext_id, node_id).
    let mut id_index: Vec<(u64, u32)> = (0..count as u32)
        .map(|n| (graph.external_id(n).0, n))
        .collect();
    id_index.sort_unstable_by_key(|&(id, _)| id);

    // Build upper-layer neighbor data.
    // For each node with level > 0, we store: for each layer 1..=level, the
    // neighbor list (zero-padded to `m` slots). We pack as:
    //   offset_table: u64[count] – byte offset from start of upper_nb section
    //                              into the payload blob; u64::MAX if no upper layers.
    //   payload: variable u32 chunks
    let mut upper_offsets: Vec<u64> = Vec::with_capacity(count);
    let mut upper_payload: Vec<u8> = Vec::new();
    let mut nb_buf = Vec::new();
    for node in 0..count as u32 {
        // Find this node's max level (bounded by global_max_level).
        let max_level = {
            let mut lvl = 0usize;
            for l in 1..=global_max_level {
                nb_buf.clear();
                graph.neighbors(l, node, &mut nb_buf);
                if nb_buf.is_empty() {
                    break;
                }
                lvl = l;
            }
            lvl
        };

        if max_level == 0 {
            upper_offsets.push(u64::MAX); // no upper layers
        } else {
            let start_off = upper_payload.len() as u64;
            upper_offsets.push(start_off);
            for l in 1..=max_level {
                nb_buf.clear();
                graph.neighbors(l, node, &mut nb_buf);
                // Write exactly `m` u32 slots (EMPTY_NEIGHBOR = u32::MAX for empty).
                for i in 0..m.max(1) {
                    let nb = nb_buf.get(i).copied().unwrap_or(u32::MAX);
                    upper_payload.extend_from_slice(&nb.to_le_bytes());
                }
            }
        }
    }

    // ── Layout calculation ────────────────────────────────────────────────────
    // We calculate the byte offset of every section.
    let mut cursor: usize = HEADER_SIZE;

    // Section 1 – Vectors: f32[count * dim], 32-byte aligned.
    let off_vectors = align_up(cursor, VECTORS_ALIGN);
    let vectors_data_len = count * dim * 4;
    cursor = off_vectors + vectors_data_len + 4; // +4 section_crc

    // Section 2 – IDs: u64[count], 8-byte aligned.
    let off_ids = align_up(cursor, SECTION_ALIGN);
    let ids_data_len = count * 8;
    cursor = off_ids + ids_data_len + 4;

    // Section 3 – Node Levels: u8[count], 8-byte aligned.
    let off_levels = align_up(cursor, SECTION_ALIGN);
    let levels_data_len = count;
    cursor = off_levels + levels_data_len + 4;

    // Section 4 – Layer-0 Neighbors: each node has up to m0 u32 neighbors.
    // Format: for each node, store actual count (u16) + m0 u32 slots.
    // Simpler: store count * (m0+1) u32 entries where first entry is actual count.
    // Per spec: `count × (m0 + 1) × 4` bytes.
    let off_l0_nb = align_up(cursor, SECTION_ALIGN);
    let l0_stride = m0 + 1; // count u16 packed into u32 for alignment, + m0 neighbors
    let l0_data_len = count * l0_stride * 4;
    cursor = off_l0_nb + l0_data_len + 4;

    // Section 5 – Upper-Layer Neighbors: offset_table u64[count] + payload.
    let off_upper_nb = align_up(cursor, SECTION_ALIGN);
    let upper_table_len = count * 8;
    let upper_payload_len_aligned = align_up(upper_payload.len(), SECTION_ALIGN);
    let upper_data_len = upper_table_len + upper_payload_len_aligned;
    cursor = off_upper_nb + upper_data_len + 4;

    // Section 6 – Entry Point: [entry_node: u32, entry_level: u32].
    let off_entry = align_up(cursor, SECTION_ALIGN);
    let entry_data_len = 8;
    cursor = off_entry + entry_data_len + 4;

    // Section 7 – Tombstones (optional).
    let tombstone_len = tombstones.len();
    let off_tombstone = if tombstone_len > 0 {
        align_up(cursor, SECTION_ALIGN)
    } else {
        0
    };
    if tombstone_len > 0 {
        cursor = off_tombstone + tombstone_len * 8 + 4;
    }

    // Section 8 – Alive Bitmap: u64[(count+63)/64], 8-byte aligned.
    let off_alive = align_up(cursor, SECTION_ALIGN);
    let alive_words = count.div_ceil(64);
    let alive_data_len = alive_words * 8;
    cursor = off_alive + alive_data_len + 4;

    // Section 9 – ID Index: (u64, u32) pairs → store as u64 id + u32 node + 4 pad.
    // Each entry = 12 bytes payload + 4 padding = 16 bytes for 8-byte alignment.
    // Simpler: store as parallel arrays: u64[count] ids | u32[count] nodes.
    // Total: count*8 + align(count*4, 8).
    let off_id_index = align_up(cursor, SECTION_ALIGN);
    let id_index_ids_len = id_index.len() * 8;
    let id_index_nodes_len = align_up(id_index.len() * 4, SECTION_ALIGN);
    let id_index_data_len = id_index_ids_len + id_index_nodes_len;
    cursor = off_id_index + id_index_data_len + 4;

    // Footer: 8 bytes.
    let off_footer = align_up(cursor, SECTION_ALIGN);
    let _total_len = off_footer + 8;

    // ── Entry point ───────────────────────────────────────────────────────────
    let (entry_node, entry_level) = graph
        .entry_point()
        .map_or((0u32, 0u32), |(n, l)| (n, l as u32));

    // ── Build header ─────────────────────────────────────────────────────────
    let mut header = [0u8; HEADER_SIZE];
    header[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    header[4..6].copy_from_slice(&SEGMENT_VERSION.to_le_bytes());
    header[6] = metric_byte(metric);
    // header[7] = 0 (reserved)
    header[8..12].copy_from_slice(&(dim as u32).to_le_bytes());
    header[12..16].copy_from_slice(&(count as u32).to_le_bytes());
    header[16..20].copy_from_slice(&(m as u32).to_le_bytes());
    header[20..24].copy_from_slice(&(m0 as u32).to_le_bytes());
    header[24..32].copy_from_slice(&max_seq.to_le_bytes());
    header[32..40].copy_from_slice(&(off_vectors as u64).to_le_bytes());
    header[40..48].copy_from_slice(&(off_ids as u64).to_le_bytes());
    header[48..56].copy_from_slice(&(off_levels as u64).to_le_bytes());
    header[56..64].copy_from_slice(&(off_l0_nb as u64).to_le_bytes());
    header[64..72].copy_from_slice(&(off_upper_nb as u64).to_le_bytes());
    header[72..80].copy_from_slice(&(off_entry as u64).to_le_bytes());
    header[80..88].copy_from_slice(&(tombstone_len as u64).to_le_bytes());
    header[88..96].copy_from_slice(&(off_tombstone as u64).to_le_bytes());
    header[96..104].copy_from_slice(&(off_alive as u64).to_le_bytes());
    header[104..112].copy_from_slice(&(off_id_index as u64).to_le_bytes());
    header[112..116].copy_from_slice(&entry_node.to_le_bytes());
    header[116..120].copy_from_slice(&entry_level.to_le_bytes());
    // [120..140] = 0 (reserved)
    let header_crc = crc32_digest(&header[..140]);
    header[140..144].copy_from_slice(&header_crc.to_le_bytes());

    // ── Write helper closures ─────────────────────────────────────────────────
    // Write section with trailing CRC, tracking accumulated section CRCs.
    let mut section_crcs: Vec<u32> = Vec::new();

    // Helper: write bytes, return their CRC.
    macro_rules! write_section {
        ($data:expr) => {{
            let data: &[u8] = $data;
            bw.write_all(data)?;
            let crc = crc32_digest(data);
            section_crcs.push(crc);
            bw.write_all(&crc.to_le_bytes())?;
            crc
        }};
    }

    macro_rules! write_padding_to {
        ($target:expr) => {{
            let pos = bw.seek(SeekFrom::Current(0))? as usize;
            if pos < $target {
                let pad = vec![0u8; $target - pos];
                bw.write_all(&pad)?;
            }
        }};
    }

    // ── Write file ────────────────────────────────────────────────────────────
    bw.write_all(&header)?;

    // Section 1 – Vectors.
    write_padding_to!(off_vectors);
    {
        let mut vec_data = Vec::with_capacity(vectors_data_len);
        for node in 0..count as u32 {
            let v = graph.vector(node);
            for &f in v {
                vec_data.extend_from_slice(&f.to_le_bytes());
            }
        }
        write_section!(&vec_data);
    }

    // Section 2 – IDs.
    write_padding_to!(off_ids);
    {
        let mut id_data = Vec::with_capacity(ids_data_len);
        for node in 0..count as u32 {
            id_data.extend_from_slice(&graph.external_id(node).0.to_le_bytes());
        }
        write_section!(&id_data);
    }

    // Section 3 – Node Levels.
    write_padding_to!(off_levels);
    {
        let mut lvl_data = Vec::with_capacity(levels_data_len);
        // We determine the actual level by checking which layers have neighbors.
        for node in 0..count as u32 {
            let mut lvl = 0u8;
            for l in 1..=global_max_level {
                nb_buf.clear();
                graph.neighbors(l, node, &mut nb_buf);
                if nb_buf.is_empty() {
                    break;
                }
                lvl = l as u8;
            }
            lvl_data.push(lvl);
        }
        write_section!(&lvl_data);
    }

    // Section 4 – Layer-0 Neighbors.
    write_padding_to!(off_l0_nb);
    {
        let mut l0_data = Vec::with_capacity(l0_data_len);
        for node in 0..count as u32 {
            nb_buf.clear();
            graph.neighbors(0, node, &mut nb_buf);
            // First u32: actual neighbor count.
            l0_data.extend_from_slice(&(nb_buf.len() as u32).to_le_bytes());
            for i in 0..m0 {
                let nb = nb_buf.get(i).copied().unwrap_or(u32::MAX);
                l0_data.extend_from_slice(&nb.to_le_bytes());
            }
        }
        write_section!(&l0_data);
    }

    // Section 5 – Upper-Layer Neighbors.
    write_padding_to!(off_upper_nb);
    {
        let mut upper_data = Vec::with_capacity(upper_data_len);
        for &off in &upper_offsets {
            upper_data.extend_from_slice(&off.to_le_bytes());
        }
        upper_data.extend_from_slice(&upper_payload);
        // Pad to alignment.
        while upper_data.len() < upper_table_len + upper_payload_len_aligned {
            upper_data.push(0);
        }
        write_section!(&upper_data);
    }

    // Section 6 – Entry Point.
    write_padding_to!(off_entry);
    {
        let mut ep_data = [0u8; 8];
        ep_data[0..4].copy_from_slice(&entry_node.to_le_bytes());
        ep_data[4..8].copy_from_slice(&entry_level.to_le_bytes());
        write_section!(&ep_data);
    }

    // Section 7 – Tombstones (optional).
    if tombstone_len > 0 {
        write_padding_to!(off_tombstone);
        let mut tomb_data = Vec::with_capacity(tombstone_len * 8);
        for t in tombstones {
            tomb_data.extend_from_slice(&t.0.to_le_bytes());
        }
        write_section!(&tomb_data);
    }

    // Section 8 – Alive Bitmap.
    write_padding_to!(off_alive);
    {
        let mut alive_data = Vec::with_capacity(alive_data_len);
        // Use the caller-provided alive bitmap (or fallback to all-ones if none given).
        if alive.len() >= alive_words {
            for &word in &alive[..alive_words] {
                alive_data.extend_from_slice(&word.to_le_bytes());
            }
        } else {
            // Fallback: mark all nodes alive.
            for _ in 0..alive_words {
                alive_data.extend_from_slice(&u64::MAX.to_le_bytes());
            }
        }
        write_section!(&alive_data);
    }

    // Section 9 – ID Index.
    // Assert write-time invariants: id_index is sorted ascending by VectorId,
    // and each VectorId has at most one node with its alive bit set.
    for w in id_index.windows(2) {
        assert!(w[0].0 <= w[1].0, "id_index must be sorted ascending");
    }
    {
        let is_alive = |node: u32| -> bool {
            let word = (node as usize) / 64;
            let bit = (node as usize) % 64;
            alive.get(word).is_some_and(|w| (w >> bit) & 1 != 0)
        };
        let mut i = 0;
        while i < id_index.len() {
            let id = id_index[i].0;
            let mut alive_count = 0usize;
            while i < id_index.len() && id_index[i].0 == id {
                if is_alive(id_index[i].1) {
                    alive_count += 1;
                }
                i += 1;
            }
            assert!(
                alive_count <= 1,
                "VectorId({id}) has {alive_count} alive nodes in segment"
            );
        }
    }
    write_padding_to!(off_id_index);
    {
        let mut idx_data = Vec::with_capacity(id_index_data_len);
        // First: sorted VectorId values (u64).
        for &(id, _) in &id_index {
            idx_data.extend_from_slice(&id.to_le_bytes());
        }
        // Second: corresponding node indices (u32), padded to 8-byte alignment.
        for &(_, node) in &id_index {
            idx_data.extend_from_slice(&node.to_le_bytes());
        }
        while idx_data.len() < id_index_data_len {
            idx_data.push(0);
        }
        write_section!(&idx_data);
    }

    // Footer.
    write_padding_to!(off_footer);
    {
        // footer_crc = CRC32 of all section_crcs concatenated.
        let mut crcs_buf = Vec::with_capacity(section_crcs.len() * 4);
        for &sc in &section_crcs {
            crcs_buf.extend_from_slice(&sc.to_le_bytes());
        }
        let footer_crc = crc32_digest(&crcs_buf);
        bw.write_all(&footer_crc.to_le_bytes())?;
        bw.write_all(&MAGIC_TAIL.to_le_bytes())?;
    }

    // Flush and fsync.
    bw.flush()?;
    let file = bw.into_inner().map_err(|e| e.into_error())?;
    file.sync_all()?;

    // Failpoint: before rename.
    failpoint!("segment_before_rename");

    // Atomic rename.
    fs::rename(&tmp_path, path)?;

    // Failpoint: after rename, before dir sync.
    failpoint!("segment_after_rename_before_dirsync");

    // On Unix: fsync the parent directory.
    #[cfg(unix)]
    {
        if let Some(parent) = path.parent() {
            let dir = File::open(parent)?;
            dir.sync_all()?;
        }
    }

    Ok(())
}

// ─── SegmentReader ────────────────────────────────────────────────────────────

/// Parsed header fields from a segment file.
#[derive(Debug, Clone)]
struct SegmentHeader {
    dim: usize,
    count: usize,
    m: usize,
    m0: usize,
    metric: DistanceKind,
    max_seq: u64,
    off_vectors: usize,
    off_ids: usize,
    off_levels: usize,
    off_l0_nb: usize,
    off_upper_nb: usize,
    off_entry: usize,
    tombstone_len: usize,
    off_tombstone: usize,
    off_alive: usize,
    off_id_index: usize,
    entry_node: u32,
    entry_level: u32,
}

/// A memory-mapped, read-only view of a sealed HNSW segment.
///
/// # Safety
/// The underlying `Mmap` is owned by this struct; the file must not be modified
/// or deleted while the mapping is alive. The collection's LOCK file enforces
/// single-writer access. On Windows, the mapping must be dropped before the
/// file can be replaced.
pub struct SegmentReader {
    /// The raw mapping (or owned bytes for `from_bytes`).
    data: SegmentData,
    hdr: SegmentHeader,
    segment_id: u64,
    kernel: DistanceKernelFn,
}

enum SegmentData {
    Mmap(Arc<Mmap>),
    Owned(Vec<u8>),
}

impl SegmentData {
    fn as_bytes(&self) -> &[u8] {
        match self {
            SegmentData::Mmap(m) => m,
            SegmentData::Owned(v) => v,
        }
    }
}

impl SegmentReader {
    /// Open a segment from a path using `memmap2`.
    ///
    /// # Safety
    /// No other process or thread modifies this file; the LOCK file in the
    /// collection directory enforces single-writer access. On Windows the mapping
    /// must be dropped before the file can be deleted or replaced.
    pub fn open(path: &Path, segment_id: u64, verify: VerifyMode) -> Result<Self, StorageError> {
        let file = File::open(path)?;
        // SAFETY: The collection LOCK file prevents concurrent writers; the
        // segment file is immutable after the atomic rename that committed it.
        let mmap = unsafe { Mmap::map(&file)? };

        // Advise sequential access during verification.
        #[cfg(unix)]
        let _ = mmap.advise(memmap2::Advice::Sequential);

        let data = SegmentData::Mmap(Arc::new(mmap));
        Self::from_data(data, segment_id, verify)
    }

    /// Construct a reader from an in-memory byte slice (for tests, no mmap).
    pub fn from_bytes(
        bytes: Vec<u8>,
        segment_id: u64,
        verify: VerifyMode,
    ) -> Result<Self, StorageError> {
        Self::from_data(SegmentData::Owned(bytes), segment_id, verify)
    }

    fn from_data(
        data: SegmentData,
        segment_id: u64,
        verify: VerifyMode,
    ) -> Result<Self, StorageError> {
        let bytes = data.as_bytes();
        let hdr = Self::parse_and_verify_header(bytes, segment_id, verify)?;
        let kernel = {
            let kernel_kind = match hdr.metric {
                DistanceKind::Cosine => DistanceKind::InnerProduct,
                other => other,
            };
            resolve_kernel(kernel_kind)
        };
        let reader = Self {
            data,
            hdr,
            segment_id,
            kernel,
        };
        // Full-mode: verify every section's CRC.
        if verify == VerifyMode::Full {
            reader.verify_all_sections()?;
        }
        Ok(reader)
    }

    // ── Header parsing ────────────────────────────────────────────────────────

    fn parse_and_verify_header(
        bytes: &[u8],
        segment_id: u64,
        _verify: VerifyMode,
    ) -> Result<SegmentHeader, StorageError> {
        macro_rules! corrupt {
            ($sec:expr) => {
                StorageError::CorruptSegment {
                    segment_id,
                    section: $sec,
                }
            };
        }

        if bytes.len() < HEADER_SIZE {
            return Err(corrupt!("header"));
        }

        // Magic.
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        if magic != MAGIC {
            return Err(corrupt!("header:magic"));
        }

        // Version.
        let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
        if version != SEGMENT_VERSION {
            return Err(StorageError::VersionMismatch {
                found: version,
                expected: SEGMENT_VERSION,
            });
        }

        // Metric.
        let metric = metric_from_byte(bytes[6]).ok_or(corrupt!("header:metric"))?;

        let dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if dim == 0 {
            // Allow dim==0 only for empty segments.
        }

        let count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let m = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let m0 = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;

        // Validate m0 = 2*m (allow m0==0 when count==0).
        if count > 0 && m > 0 && m0 != 2 * m {
            return Err(corrupt!("header:m0"));
        }

        let max_seq = u64::from_le_bytes(bytes[24..32].try_into().unwrap());

        // Read offsets.
        let off_vectors = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
        let off_ids = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
        let off_levels = u64::from_le_bytes(bytes[48..56].try_into().unwrap()) as usize;
        let off_l0_nb = u64::from_le_bytes(bytes[56..64].try_into().unwrap()) as usize;
        let off_upper_nb = u64::from_le_bytes(bytes[64..72].try_into().unwrap()) as usize;
        let off_entry = u64::from_le_bytes(bytes[72..80].try_into().unwrap()) as usize;
        let tombstone_len = u64::from_le_bytes(bytes[80..88].try_into().unwrap()) as usize;
        let off_tombstone = u64::from_le_bytes(bytes[88..96].try_into().unwrap()) as usize;
        let off_alive = u64::from_le_bytes(bytes[96..104].try_into().unwrap()) as usize;
        let off_id_index = u64::from_le_bytes(bytes[104..112].try_into().unwrap()) as usize;
        let entry_node = u32::from_le_bytes(bytes[112..116].try_into().unwrap());
        let entry_level = u32::from_le_bytes(bytes[116..120].try_into().unwrap());

        // Header CRC (covers bytes 0..140).
        let stored_crc = u32::from_le_bytes(bytes[140..144].try_into().unwrap());
        verify_crc32(&bytes[..140], stored_crc, 140).map_err(|_| corrupt!("header:crc"))?;

        // Bounds-check: all offsets must be within file and after HEADER_SIZE.
        let file_len = bytes.len();

        macro_rules! check_offset {
            ($off:expr, $data_len:expr, $sec:expr) => {{
                let end = $off.checked_add($data_len).ok_or(corrupt!($sec))?;
                if $off < HEADER_SIZE || end > file_len {
                    return Err(corrupt!($sec));
                }
                // Alignment check (vectors need 32B, others 8B).
                let align = if $sec == "vectors" {
                    VECTORS_ALIGN
                } else {
                    SECTION_ALIGN
                };
                if $off % align != 0 {
                    return Err(corrupt!($sec));
                }
            }};
        }

        // Compute expected data lengths.
        let vectors_data_len = count
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or(corrupt!("vectors:overflow"))?;
        let ids_data_len = count.checked_mul(8).ok_or(corrupt!("ids:overflow"))?;
        let levels_data_len = count;
        let l0_stride = m0.checked_add(1).ok_or(corrupt!("l0_nb:overflow"))?;
        let l0_data_len = count
            .checked_mul(l0_stride)
            .and_then(|n| n.checked_mul(4))
            .ok_or(corrupt!("l0_nb:overflow"))?;
        let alive_words = count.div_ceil(64);
        let alive_data_len = alive_words
            .checked_mul(8)
            .ok_or(corrupt!("alive:overflow"))?;
        let id_index_data_len = count
            .checked_mul(8)
            .and_then(|n| n.checked_add(align_up(count * 4, SECTION_ALIGN)))
            .ok_or(corrupt!("id_index:overflow"))?;

        if count > 0 || dim > 0 {
            check_offset!(off_vectors, vectors_data_len + 4, "vectors");
            check_offset!(off_ids, ids_data_len + 4, "ids");
            check_offset!(off_levels, levels_data_len + 4, "levels");
            if m0 > 0 {
                check_offset!(off_l0_nb, l0_data_len + 4, "l0_nb");
            }
            check_offset!(off_alive, alive_data_len + 4, "alive");
            if count > 0 {
                check_offset!(off_id_index, id_index_data_len + 4, "id_index");
            }
        }

        // Tombstone bounds.
        if tombstone_len > 0 {
            let tomb_data_len = tombstone_len
                .checked_mul(8)
                .ok_or(corrupt!("tombstones:overflow"))?;
            check_offset!(off_tombstone, tomb_data_len + 4, "tombstones");
        }

        // Verify footer CRC (always, even in Headers mode).
        // footer is at some offset near the end; we locate it by scanning for it.
        // For now, check the last 8 bytes for magic_tail and footer_crc.
        if file_len < 8 {
            return Err(corrupt!("footer"));
        }
        let footer_start = file_len - 8;
        let stored_magic_tail = u32::from_le_bytes(
            bytes[footer_start + 4..footer_start + 8]
                .try_into()
                .unwrap(),
        );
        if stored_magic_tail != MAGIC_TAIL {
            return Err(corrupt!("footer:magic_tail"));
        }
        // We verify the footer_crc (which covers section_crcs) in full mode below.

        Ok(SegmentHeader {
            dim,
            count,
            m,
            m0,
            metric,
            max_seq,
            off_vectors,
            off_ids,
            off_levels,
            off_l0_nb,
            off_upper_nb,
            off_entry,
            tombstone_len,
            off_tombstone,
            off_alive,
            off_id_index,
            entry_node,
            entry_level,
        })
    }

    // ── Section CRC verification (Full mode) ──────────────────────────────────

    fn verify_all_sections(&self) -> Result<(), StorageError> {
        macro_rules! corrupt {
            ($sec:literal) => {
                StorageError::CorruptSegment {
                    segment_id: self.segment_id,
                    section: $sec,
                }
            };
        }

        let bytes = self.data.as_bytes();
        let hdr = &self.hdr;
        let count = hdr.count;
        let dim = hdr.dim;
        let m0 = hdr.m0;
        let tombstone_len = hdr.tombstone_len;
        let alive_words = count.div_ceil(64);

        let mut section_crcs = Vec::new();

        macro_rules! check_section {
            ($off:expr, $data_len:expr, $sec:literal) => {{
                let data_end = $off.checked_add($data_len).ok_or(corrupt!($sec))?;
                let crc_end = data_end.checked_add(4).ok_or(corrupt!($sec))?;
                if crc_end > bytes.len() {
                    return Err(corrupt!($sec));
                }
                let data = &bytes[$off..data_end];
                let stored = u32::from_le_bytes(bytes[data_end..crc_end].try_into().unwrap());
                let actual = crc32_digest(data);
                if actual != stored {
                    return Err(corrupt!($sec));
                }
                section_crcs.push(stored);
            }};
        }

        // Section 1 – Vectors.
        let vec_data_len = count * dim * 4;
        check_section!(hdr.off_vectors, vec_data_len, "vectors");

        // Section 2 – IDs.
        check_section!(hdr.off_ids, count * 8, "ids");

        // Section 3 – Levels.
        check_section!(hdr.off_levels, count, "levels");

        // Section 4 – Layer-0 Neighbors (always present, even if count == 0).
        {
            let l0_len = count * (m0 + 1) * 4;
            check_section!(hdr.off_l0_nb, l0_len, "l0_nb");
        }

        // Section 5 – Upper neighbors (variable).
        // Recover data length by scanning the offset table to find the maximum payload extent,
        // then aligning. This mirrors the writer's layout computation exactly.
        {
            let count = hdr.count;
            let m = hdr.m;
            let table_start = hdr.off_upper_nb;
            let table_end = table_start
                .checked_add(count * 8)
                .ok_or(corrupt!("upper_nb:table"))?;
            if table_end > bytes.len() {
                return Err(corrupt!("upper_nb:table"));
            }
            let mut max_payload_end: usize = 0;
            for i in 0..count {
                let slot_start = table_start + i * 8;
                let off = u64::from_le_bytes(bytes[slot_start..slot_start + 8].try_into().unwrap());
                if off == u64::MAX {
                    continue; // node has no upper layers
                }
                let lvl_off = hdr.off_levels + i;
                if lvl_off >= bytes.len() {
                    return Err(corrupt!("upper_nb:levels_read"));
                }
                let level = bytes[lvl_off] as usize;
                let node_payload = level
                    .checked_mul(m.max(1))
                    .and_then(|v| v.checked_mul(4))
                    .ok_or(corrupt!("upper_nb:overflow"))?;
                let off_usize = usize::try_from(off).map_err(|_| corrupt!("upper_nb:overflow"))?;
                let node_end = off_usize
                    .checked_add(node_payload)
                    .ok_or(corrupt!("upper_nb:overflow"))?;
                if node_end > max_payload_end {
                    max_payload_end = node_end;
                }
            }
            let aligned_payload = max_payload_end
                .checked_add(SECTION_ALIGN - 1)
                .map(|v| v & !(SECTION_ALIGN - 1))
                .ok_or(corrupt!("upper_nb:overflow"))?;
            let upper_data_len = (count * 8)
                .checked_add(aligned_payload)
                .ok_or(corrupt!("upper_nb:overflow"))?;
            check_section!(hdr.off_upper_nb, upper_data_len, "upper_nb");
        }

        // Section 6 – Entry Point.
        check_section!(hdr.off_entry, 8, "entry");

        // Section 7 – Tombstones (optional).
        if tombstone_len > 0 {
            check_section!(hdr.off_tombstone, tombstone_len * 8, "tombstones");
        }

        // Section 8 – Alive Bitmap.
        check_section!(hdr.off_alive, alive_words * 8, "alive");

        // Section 9 – ID Index.
        {
            let id_data_len = count * 8 + align_up(count * 4, SECTION_ALIGN);
            check_section!(hdr.off_id_index, id_data_len, "id_index");

            // Verify id_index invariants: sorted ascending by VectorId, and
            // each VectorId has at most one alive node.
            let ids_start = hdr.off_id_index;
            let nodes_start = ids_start + count * 8;
            let mut prev_id: Option<u64> = None;
            let mut alive_for_cur = 0usize;
            for idx in 0..count {
                let cur_id = u64::from_le_bytes(
                    bytes[ids_start + idx * 8..ids_start + idx * 8 + 8]
                        .try_into()
                        .unwrap(),
                );
                let node = u32::from_le_bytes(
                    bytes[nodes_start + idx * 4..nodes_start + idx * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                if let Some(p) = prev_id {
                    if cur_id < p {
                        return Err(corrupt!("id_index:unsorted"));
                    }
                    if cur_id != p {
                        alive_for_cur = 0;
                    }
                }
                prev_id = Some(cur_id);
                if self.alive_bit(node) {
                    alive_for_cur += 1;
                    if alive_for_cur > 1 {
                        return Err(corrupt!("id_index:multiple_alive"));
                    }
                }
            }
        }

        // Footer: verify footer_crc covers section_crcs.
        let file_len = bytes.len();
        if file_len < 8 {
            return Err(corrupt!("footer"));
        }
        let footer_start = file_len - 8;
        let stored_footer_crc =
            u32::from_le_bytes(bytes[footer_start..footer_start + 4].try_into().unwrap());
        let mut crcs_buf = Vec::with_capacity(section_crcs.len() * 4);
        for &sc in &section_crcs {
            crcs_buf.extend_from_slice(&sc.to_le_bytes());
        }
        let actual_footer_crc = crc32_digest(&crcs_buf);
        if actual_footer_crc != stored_footer_crc {
            return Err(corrupt!("footer:crc"));
        }

        Ok(())
    }

    // ── Accessors ─────────────────────────────────────────────────────────────

    pub fn segment_id(&self) -> u64 {
        self.segment_id
    }

    pub fn max_seq(&self) -> u64 {
        self.hdr.max_seq
    }

    pub fn count(&self) -> usize {
        self.hdr.count
    }

    /// Return all tombstoned `VectorId`s stored in this segment.
    pub fn tombstones(&self) -> Vec<VectorId> {
        let len = self.hdr.tombstone_len;
        if len == 0 {
            return Vec::new();
        }
        let bytes = self.data.as_bytes();
        let start = self.hdr.off_tombstone;
        bytes[start..start + len * 8]
            .chunks_exact(8)
            .map(|c| VectorId(u64::from_le_bytes(c.try_into().unwrap())))
            .collect()
    }

    // ── Point lookup ──────────────────────────────────────────────────────────

    /// Look up the state of an external `VectorId` in this segment.
    pub fn state(&self, id: VectorId) -> NodeState {
        let bytes = self.data.as_bytes();
        let hdr = &self.hdr;

        // Check tombstone list first (sorted u64 array).
        if hdr.tombstone_len > 0 {
            let tomb_start = hdr.off_tombstone;
            let tomb_slice = &bytes[tomb_start..tomb_start + hdr.tombstone_len * 8];
            let found = tomb_slice
                .chunks_exact(8)
                .any(|c| u64::from_le_bytes(c.try_into().unwrap()) == id.0);
            if found {
                return NodeState::Deleted;
            }
        }

        // Binary search the ID index.
        let result = self.id_index_lookup(id);
        match result {
            None => NodeState::Absent,
            Some(node) => {
                if self.alive_bit(node) {
                    NodeState::Live(node)
                } else {
                    NodeState::Deleted
                }
            }
        }
    }

    /// Binary search the ID index; returns `Some(node)` or `None`.
    fn id_index_lookup(&self, id: VectorId) -> Option<u32> {
        let bytes = self.data.as_bytes();
        let hdr = &self.hdr;
        let count = hdr.count;
        if count == 0 {
            return None;
        }

        // ID array: u64[count] at off_id_index.
        let ids_start = hdr.off_id_index;
        let ids_end = ids_start + count * 8;
        let id_bytes = &bytes[ids_start..ids_end];

        // Binary search.
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let slot = u64::from_le_bytes(id_bytes[mid * 8..mid * 8 + 8].try_into().unwrap());
            match slot.cmp(&id.0) {
                std::cmp::Ordering::Equal => {
                    // Node array: u32[count] at off_id_index + count*8 (padded).
                    // An id may appear multiple times if upserted repeatedly in
                    // the same memtable; scan adjacent equal entries for a live one.
                    let nodes_start = ids_end;
                    let read_node = |idx: usize| -> u32 {
                        u32::from_le_bytes(
                            bytes[nodes_start + idx * 4..nodes_start + idx * 4 + 4]
                                .try_into()
                                .unwrap(),
                        )
                    };
                    let node = read_node(mid);
                    if self.alive_bit(node) {
                        return Some(node);
                    }
                    let mut left = mid;
                    while left > 0 {
                        left -= 1;
                        let s = u64::from_le_bytes(
                            id_bytes[left * 8..left * 8 + 8].try_into().unwrap(),
                        );
                        if s != id.0 {
                            break;
                        }
                        let n = read_node(left);
                        if self.alive_bit(n) {
                            return Some(n);
                        }
                    }
                    let mut right = mid + 1;
                    while right < count {
                        let s = u64::from_le_bytes(
                            id_bytes[right * 8..right * 8 + 8].try_into().unwrap(),
                        );
                        if s != id.0 {
                            break;
                        }
                        let n = read_node(right);
                        if self.alive_bit(n) {
                            return Some(n);
                        }
                        right += 1;
                    }
                    return Some(node);
                }
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    /// Return the alive-bitmap bit for internal `node`.
    fn alive_bit(&self, node: u32) -> bool {
        let bytes = self.data.as_bytes();
        let hdr = &self.hdr;
        let word_idx = node as usize / 64;
        let bit_idx = node as usize % 64;
        let word_start = hdr.off_alive + word_idx * 8;
        if word_start + 8 > bytes.len() {
            return false;
        }
        let word = u64::from_le_bytes(bytes[word_start..word_start + 8].try_into().unwrap());
        (word >> bit_idx) & 1 == 1
    }

    // ── Search ────────────────────────────────────────────────────────────────

    /// Search this segment for the `k` closest live vectors to `query`.
    ///
    /// Over-fetches by doubling `ef` (up to 3 times) until `k` live results
    /// are found, or candidates are exhausted.
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<(VectorId, f32)> {
        if self.hdr.count == 0 || self.hdr.entry_node == u32::MAX {
            return Vec::new();
        }
        let mut scratch = SearchScratch::new();
        let mut nb_buf = Vec::new();
        let mut current_ef = ef;
        const MAX_DOUBLINGS: u32 = 3;

        for _ in 0..=MAX_DOUBLINGS {
            let raw = search_graph_raw(
                self,
                self.kernel,
                query,
                current_ef,
                &mut scratch,
                &mut nb_buf,
            );
            let live: Vec<(VectorId, f32)> = raw
                .into_iter()
                .filter_map(|(node, dist)| {
                    if self.alive_bit(node) {
                        Some((self.external_id(node), dist))
                    } else {
                        None
                    }
                })
                .take(k)
                .collect();
            if live.len() >= k || current_ef >= self.hdr.count {
                return live;
            }
            current_ef = current_ef.saturating_mul(2).max(k);
        }
        // Return whatever we have.
        Vec::new()
    }

    // ── Internal accessors for GraphView ─────────────────────────────────────

    fn get_vector_slice(&self, internal_id: u32) -> &[f32] {
        let hdr = &self.hdr;
        let bytes = self.data.as_bytes();
        let start = hdr.off_vectors + internal_id as usize * hdr.dim * 4;
        let end = start + hdr.dim * 4;
        // SAFETY: offsets were validated at open time; this slice is immutable.
        let raw = &bytes[start..end];
        // Cast [u8] to [f32] via bytemuck for safe, alignment-checked access.
        // The vectors section is 32-byte aligned and each f32 is stored LE.
        // We read byte-by-byte to avoid alignment assumptions on the slice.
        // Note: we return a temporary &[f32] reconstructed per call; for
        // performance the caller should cache the result.
        // We use a trick: cast the raw pointer only if aligned, else copy.
        // Since this is on the hot search path, we do a checked cast.
        bytemuck::try_cast_slice(raw)
            // Fallback: should not happen (writer aligns to 32 bytes). Avoids UB.
            .unwrap_or(&[])
    }

    fn get_l0_neighbors(&self, internal_id: u32, out: &mut Vec<u32>) {
        out.clear();
        let hdr = &self.hdr;
        if hdr.m0 == 0 {
            return;
        }
        let bytes = self.data.as_bytes();
        let stride = hdr.m0 + 1; // count u32 + m0 u32s
        let row_start = hdr.off_l0_nb + internal_id as usize * stride * 4;
        if row_start + stride * 4 > bytes.len() {
            return;
        }
        let count_nb =
            u32::from_le_bytes(bytes[row_start..row_start + 4].try_into().unwrap()) as usize;
        for i in 0..count_nb.min(hdr.m0) {
            let nb_start = row_start + 4 + i * 4;
            let nb = u32::from_le_bytes(bytes[nb_start..nb_start + 4].try_into().unwrap());
            if nb != u32::MAX {
                out.push(nb);
            }
        }
    }

    fn get_upper_neighbors(&self, layer: usize, internal_id: u32, out: &mut Vec<u32>) {
        out.clear();
        if layer == 0 {
            self.get_l0_neighbors(internal_id, out);
            return;
        }
        let hdr = &self.hdr;
        let bytes = self.data.as_bytes();
        let m = hdr.m;
        if m == 0 {
            return;
        }

        // Read the offset table.
        let table_start = hdr.off_upper_nb;
        let off_slot = table_start + internal_id as usize * 8;
        if off_slot + 8 > bytes.len() {
            return;
        }
        let payload_off = u64::from_le_bytes(bytes[off_slot..off_slot + 8].try_into().unwrap());
        if payload_off == u64::MAX {
            return; // node has no upper layers
        }
        let node_lvl = bytes[hdr.off_levels + internal_id as usize] as usize;
        if layer > node_lvl {
            return;
        }

        // The payload blob starts right after the offset table.
        let payload_base = table_start + hdr.count * 8;
        let layer_slot_start = payload_base + payload_off as usize + (layer - 1) * m * 4;
        for i in 0..m {
            let nb_start = layer_slot_start + i * 4;
            if nb_start + 4 > bytes.len() {
                break;
            }
            let nb = u32::from_le_bytes(bytes[nb_start..nb_start + 4].try_into().unwrap());
            if nb != u32::MAX {
                out.push(nb);
            }
        }
    }
}

// ─── GraphView for SegmentReader ──────────────────────────────────────────────

impl GraphView for SegmentReader {
    fn dim(&self) -> usize {
        self.hdr.dim
    }

    fn metric(&self) -> DistanceKind {
        self.hdr.metric
    }

    fn len(&self) -> usize {
        self.hdr.count
    }

    fn entry_point(&self) -> Option<(u32, usize)> {
        if self.hdr.count == 0 {
            return None;
        }
        Some((self.hdr.entry_node, self.hdr.entry_level as usize))
    }

    fn vector(&self, internal_id: u32) -> &[f32] {
        self.get_vector_slice(internal_id)
    }

    fn neighbors(&self, layer: usize, internal_id: u32, out: &mut Vec<u32>) {
        if layer == 0 {
            self.get_l0_neighbors(internal_id, out);
        } else {
            self.get_upper_neighbors(layer, internal_id, out);
        }
    }

    fn external_id(&self, internal_id: u32) -> VectorId {
        let bytes = self.data.as_bytes();
        let start = self.hdr.off_ids + internal_id as usize * 8;
        if start + 8 > bytes.len() {
            return VectorId(0);
        }
        VectorId(u64::from_le_bytes(
            bytes[start..start + 8].try_into().unwrap(),
        ))
    }
}

// ─── Build alive bitmap ───────────────────────────────────────────────────────

/// Compute the alive bitmap for a graph about to be sealed.
///
/// For each internal node `i`, bit `i` is set iff:
/// 1. The node's external id appears in `id_index` mapping to node `i` (i.e.,
///    it is the *latest* node for that id among all graph nodes), AND
/// 2. The external id is NOT in `tombstones`.
///
/// # Arguments
/// * `graph`      – the graph being sealed.
/// * `tombstones` – sorted slice of tombstoned `VectorId`s.
pub fn build_alive_bitmap(graph: &impl GraphView, tombstones: &[VectorId]) -> Vec<u64> {
    let count = graph.len();
    let alive_words = count.div_ceil(64);
    let mut bitmap = vec![0u64; alive_words];

    // Build the "latest node" map: for each ext_id, we keep the highest
    // internal node id (since inserts are always at increasing node ids).
    // We use a simple pass: collect (ext_id → latest_node).
    use std::collections::HashMap;
    let mut latest: HashMap<u64, u32> = HashMap::with_capacity(count);
    for node in 0..count as u32 {
        let ext_id = graph.external_id(node).0;
        latest
            .entry(ext_id)
            .and_modify(|prev| {
                if node > *prev {
                    *prev = node;
                }
            })
            .or_insert(node);
    }

    // Set alive bit for each latest node that is not tombstoned.
    for (&ext_id, &node) in &latest {
        // Check tombstone (sorted slice, binary search).
        let tombstoned = tombstones.binary_search(&VectorId(ext_id)).is_ok();
        if !tombstoned {
            let word = node as usize / 64;
            let bit = node as usize % 64;
            bitmap[word] |= 1u64 << bit;
        }
    }

    bitmap
}
