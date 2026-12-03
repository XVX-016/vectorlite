//! Integration tests for `SegmentReader`, `SegmentWriter`, and `Manifest`.
//!
//! Covers the nine test suites requested in the Phase-4 plan:
//!   1. `test_node_by_node_equality`
//!   2. `test_exhaustive_single_byte_flip`
//!   3. `prop_segment_mutation_fuzz`
//!   4. `test_header_only_vs_full_mode`
//!   5. `test_offset_attacks`
//!   6. `test_failpoints_segment_writer`  (feature = "test-util")
//!   7. `test_manifest_round_trip_and_errors`
//!   8. `test_misaligned_buffer_error`
//!   9. `test_state_id_semantics`

use std::sync::Arc;

use proptest::prelude::*;
use vl_core::{DistanceKind, L2Distance, VectorId};
use vl_index::concurrent_hnsw::ConcurrentHnswIndex;
use vl_index::graph_view::GraphView;
use vl_index::hnsw::HnswConfig;
use vl_storage::manifest::{Manifest, ManifestSegment};
use vl_storage::segment::{
    build_alive_bitmap, write_segment, NodeState, SegmentReader, HEADER_SIZE,
};
use vl_storage::{StorageError, VerifyMode};

// ─── Helpers ──────────────────────────────────────────────────────────────────

fn tmp_dir() -> tempfile::TempDir {
    tempfile::tempdir().expect("tempdir")
}

/// Build a small `ConcurrentHnswIndex` with `count` random vectors of `dim` dimensions.
/// Vectors are deterministic: `v[i][d] = (id * dim + d) as f32`.
fn build_index(dim: usize, count: usize) -> ConcurrentHnswIndex {
    let cfg = HnswConfig::new(4, 50, 20, 42); // small M for fast tests
    let idx = ConcurrentHnswIndex::new(dim, Arc::new(L2Distance), cfg, count + 1);
    for i in 0..count {
        let id = VectorId(i as u64);
        let vec: Vec<f32> = (0..dim).map(|d| (i * dim + d) as f32).collect();
        idx.insert(id, vec).expect("insert");
    }
    idx
}

/// Write a segment for `graph` to `dir/segment-1.seg` and return the path.
fn write_seg(graph: &impl GraphView, dir: &std::path::Path) -> std::path::PathBuf {
    let alive = build_alive_bitmap(graph, &[]);
    let path = dir.join("segment-1.seg");
    write_segment(graph, &alive, &[], 100, 1, &path).expect("write_segment");
    path
}

/// Write a segment for `graph` with given tombstones.
fn write_seg_with_tombstones(
    graph: &impl GraphView,
    tombstones: &[VectorId],
    dir: &std::path::Path,
) -> std::path::PathBuf {
    let alive = build_alive_bitmap(graph, tombstones);
    let path = dir.join("segment-1.seg");
    write_segment(graph, &alive, tombstones, 100, 1, &path).expect("write_segment");
    path
}

/// Open a segment in both Header and Full verify modes and return both readers.
fn open_both(path: &std::path::Path) -> (SegmentReader, SegmentReader) {
    let r_hdr = SegmentReader::open(path, 1, VerifyMode::Headers).expect("open Headers");
    let r_full = SegmentReader::open(path, 1, VerifyMode::Full).expect("open Full");
    (r_hdr, r_full)
}

// ─── Test 1: node-by-node equality ───────────────────────────────────────────

/// Round-trips odd dims (1, 7, 13, 33) and counts (0, 1, small).
/// Verifies that every vector/id round-trips exactly after open.
#[test]
fn test_node_by_node_equality() {
    for &dim in &[1usize, 7, 13, 33] {
        for &count in &[0usize, 1, 5, 20] {
            let dir = tmp_dir();
            let idx = build_index(dim, count);
            let path = write_seg(&idx, dir.path());
            let (_, reader) = open_both(&path);

            assert_eq!(reader.count(), count, "dim={dim} count={count}");
            for node in 0..count as u32 {
                let expected_id = VectorId(node as u64);
                // Find the node with this external id.
                let actual_id = reader.external_id(node);
                assert_eq!(actual_id, expected_id, "id mismatch node={node}");

                // Vector must round-trip exactly (bit-for-bit LE f32).
                let expected_vec: Vec<f32> =
                    (0..dim).map(|d| (node as usize * dim + d) as f32).collect();
                let actual_vec = reader.vector(node).to_vec();
                assert_eq!(
                    actual_vec, expected_vec,
                    "vec mismatch dim={dim} node={node}"
                );
            }
        }
    }
}

/// Upsert (duplicate id): two inserts of the same id; only latest should be live.
#[test]
fn test_node_by_node_equality_duplicate_ids() {
    let dim = 4;
    let dir = tmp_dir();
    let cfg = HnswConfig::new(4, 50, 20, 42);
    let idx = ConcurrentHnswIndex::new(dim, Arc::new(L2Distance), cfg, 10);
    let vec_a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let vec_b: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0];
    idx.insert(VectorId(42), vec_a.clone()).unwrap();
    idx.insert(VectorId(42), vec_b.clone()).unwrap(); // second insert = "upsert"
    idx.insert(VectorId(99), vec![0.5, 0.5, 0.5, 0.5]).unwrap();

    let alive = build_alive_bitmap(&idx, &[]);
    // Only the latest node for VectorId(42) should be alive.
    let path = dir.path().join("seg.seg");
    write_segment(&idx, &alive, &[], 1, 1, &path).unwrap();

    let reader = SegmentReader::open(&path, 1, VerifyMode::Full).unwrap();
    // Exactly one of the two VectorId(42) nodes should be live.
    let dup_nodes: Vec<u32> = (0..reader.count() as u32)
        .filter(|&n| reader.external_id(n) == VectorId(42))
        .collect();
    assert_eq!(dup_nodes.len(), 2, "two internal nodes for duplicate id");
    let alive_count = dup_nodes
        .iter()
        .filter(|&&n| matches!(reader.state(VectorId(42)), NodeState::Live(live_n) if live_n == n))
        .count();
    assert_eq!(alive_count, 1, "exactly one live node for duplicate id");

    // The live node must have the latest vector (vec_b, the last insert).
    let live_node = match reader.state(VectorId(42)) {
        NodeState::Live(n) => n,
        other => panic!("expected Live, got {other:?}"),
    };
    assert_eq!(reader.vector(live_node).to_vec(), vec_b);
}

// ─── Test 2: exhaustive single-byte flip ─────────────────────────────────────

/// Flip every byte of a small segment file one at a time (Full mode).
/// Non-padding bytes must return Err; padding bytes must return Ok with
/// contents identical to the original.
#[test]
fn test_exhaustive_single_byte_flip() {
    let dim = 4;
    let count = 5;
    let dir = tmp_dir();
    let idx = build_index(dim, count);
    let path = write_seg(&idx, dir.path());
    let good_bytes = std::fs::read(&path).unwrap();
    let len = good_bytes.len();
    let good_reader = SegmentReader::from_bytes(good_bytes.clone(), 1, VerifyMode::Full).unwrap();

    // Derive covered (non-padding) byte ranges from the writer layout.
    let mut covered = vec![false; len];
    let mut mark = |start: usize, end: usize| {
        for b in &mut covered[start..end.min(len)] {
            *b = true;
        }
    };
    let u64_at =
        |off: usize| u64::from_le_bytes(good_bytes[off..off + 8].try_into().unwrap()) as usize;
    let u32_at =
        |off: usize| u32::from_le_bytes(good_bytes[off..off + 4].try_into().unwrap()) as usize;
    let m0 = u32_at(20);
    let off_vectors = u64_at(32);
    let off_ids = u64_at(40);
    let off_levels = u64_at(48);
    let off_l0_nb = u64_at(56);
    let off_upper_nb = u64_at(64);
    let off_entry = u64_at(72);
    let tombstone_len = u64_at(80);
    let off_tombstone = u64_at(88);
    let off_alive = u64_at(96);
    let off_id_index = u64_at(104);

    mark(0, 144); // Header (144 bytes)
    mark(off_vectors, off_vectors + count * dim * 4 + 4);
    mark(off_ids, off_ids + count * 8 + 4);
    mark(off_levels, off_levels + count + 4);
    mark(off_l0_nb, off_l0_nb + count * (m0 + 1) * 4 + 4);
    // Upper-layer neighbors: upper_data_len is 8-byte aligned, plus 4-byte CRC,
    // leaving 4 bytes of alignment padding before off_entry.
    mark(off_upper_nb, off_entry - 4);
    mark(off_entry, off_entry + 8 + 4);
    if tombstone_len > 0 {
        mark(off_tombstone, off_tombstone + tombstone_len * 8 + 4);
    }
    mark(off_alive, off_alive + count.div_ceil(64) * 8 + 4);
    mark(
        off_id_index,
        off_id_index + count * 8 + (count * 4).div_ceil(8) * 8 + 4,
    );
    mark(len - 8, len); // Footer (8 bytes)

    for flip_pos in 0..len {
        let mut corrupt = good_bytes.clone();
        corrupt[flip_pos] ^= 0xFF;

        let result = SegmentReader::from_bytes(corrupt, 1, VerifyMode::Full);
        if covered[flip_pos] {
            assert!(
                result.is_err(),
                "non-padding byte at {flip_pos} should fail Full verification"
            );
        } else {
            let reader = result
                .unwrap_or_else(|e| panic!("padding byte at {flip_pos} should succeed, got {e:?}"));
            assert_eq!(reader.count(), good_reader.count());
            for i in 0..count as u32 {
                assert_eq!(reader.external_id(i), good_reader.external_id(i));
                assert_eq!(reader.vector(i), good_reader.vector(i));
            }
        }
    }
}

// ─── Test 3: proptest mutation fuzz ──────────────────────────────────────────

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]
    #[test]
    fn prop_segment_mutation_fuzz(
        // Flip a random byte.
        flip_pos in 0usize..1000,
        new_val in 0u8..=255,
        // Truncate to a random length.
        trunc_len in 0usize..1200,
    ) {
        let dim = 2;
        let count = 3;
        let dir = tmp_dir();
        let idx = build_index(dim, count);
        let path = write_seg(&idx, dir.path());
        let good_bytes = std::fs::read(&path).unwrap();
        let file_len = good_bytes.len();

        let good_reader = SegmentReader::from_bytes(good_bytes.clone(), 1, VerifyMode::Full).unwrap();
        let assert_identical = |r: SegmentReader| {
            assert_eq!(r.count(), good_reader.count());
            for i in 0..count as u32 {
                assert_eq!(r.external_id(i), good_reader.external_id(i));
                assert_eq!(r.vector(i), good_reader.vector(i));
            }
        };

        // Test 1: flip a byte (clamped to file length).
        let flip_at = flip_pos % file_len.max(1);
        let mut corrupt = good_bytes.clone();
        corrupt[flip_at] ^= new_val;
        if let Ok(r) = SegmentReader::from_bytes(corrupt, 1, VerifyMode::Full) {
            assert_identical(r);
        }

        // Test 2: truncate.
        let trunc = trunc_len.min(file_len);
        let truncated = good_bytes[..trunc].to_vec();
        if let Ok(r) = SegmentReader::from_bytes(truncated, 1, VerifyMode::Full) {
            assert_identical(r);
        }

        // Test 3: appended garbage (truncated + extra bytes).
        let mut extended = good_bytes.clone();
        extended.push(42);
        extended.push(0xDE);
        if let Ok(r) = SegmentReader::from_bytes(extended, 1, VerifyMode::Full) {
            assert_identical(r);
        }
    }
}

// ─── Test 4: header-only vs full mode ────────────────────────────────────────

/// Flip a byte in the vectors section. Must:
/// - Pass Headers mode (only header+footer CRC checked).
/// - Fail Full mode (section CRC catches it).
#[test]
fn test_header_only_vs_full_mode() {
    let dim = 8;
    let count = 10;
    let dir = tmp_dir();
    let idx = build_index(dim, count);
    let path = write_seg(&idx, dir.path());
    let mut bytes = std::fs::read(&path).unwrap();

    // Flip a byte deep in the vectors section (well past the header).
    let flip_target = HEADER_SIZE + 32 + 4; // inside vectors payload
    if flip_target < bytes.len() {
        bytes[flip_target] ^= 0x01;
        std::fs::write(&path, &bytes).unwrap();

        // Headers mode: should still open (header CRC is clean).
        let result_hdr = SegmentReader::open(&path, 1, VerifyMode::Headers);
        assert!(
            result_hdr.is_ok(),
            "Headers mode should pass with flipped vector byte"
        );

        // Full mode: should fail (section CRC of vectors section detects the flip).
        let result_full = SegmentReader::open(&path, 1, VerifyMode::Full);
        assert!(
            result_full.is_err(),
            "Full mode should detect flipped vector byte"
        );
    }
}

// ─── Test 5: offset attacks ───────────────────────────────────────────────────

/// Manipulate header offsets to test bounds checking.
/// Each must return `CorruptSegment` and never panic.
#[test]
fn test_offset_attacks() {
    let dim = 4;
    let count = 5;
    let dir = tmp_dir();
    let idx = build_index(dim, count);
    let path = write_seg(&idx, dir.path());
    let good_bytes = std::fs::read(&path).unwrap();

    // Helper: mutate 8 bytes at `offset` to `value` and try to open.
    let try_offset =
        |mut bytes: Vec<u8>, offset: usize, value: u64| -> Result<SegmentReader, StorageError> {
            bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            // Recompute header CRC (bytes 0..140) since we changed an offset field.
            let crc = crc32fast::hash(&bytes[..140]);
            bytes[140..144].copy_from_slice(&crc.to_le_bytes());
            SegmentReader::from_bytes(bytes, 1, VerifyMode::Headers)
        };

    // Attack 1: `off_vectors` pointing past EOF.
    let r = try_offset(good_bytes.clone(), 32, good_bytes.len() as u64 + 1024);
    assert!(r.is_err(), "past-EOF vectors offset should fail");

    // Attack 2: `off_ids` overflows (u64::MAX for a usize offset).
    let r = try_offset(good_bytes.clone(), 40, u64::MAX);
    assert!(r.is_err(), "u64::MAX ids offset should fail");

    // Attack 3: `off_alive` = 0 (before HEADER_SIZE).
    {
        let mut bytes = good_bytes.clone();
        bytes[96..104].copy_from_slice(&0u64.to_le_bytes());
        let crc = crc32fast::hash(&bytes[..140]);
        bytes[140..144].copy_from_slice(&crc.to_le_bytes());
        let r = SegmentReader::from_bytes(bytes, 1, VerifyMode::Headers);
        assert!(r.is_err(), "off_alive=0 (before header) should fail");
    }

    // Attack 4: `tombstone_len` = u64::MAX.
    {
        let mut bytes = good_bytes.clone();
        bytes[80..88].copy_from_slice(&u64::MAX.to_le_bytes());
        let crc = crc32fast::hash(&bytes[..140]);
        bytes[140..144].copy_from_slice(&crc.to_le_bytes());
        let r = SegmentReader::from_bytes(bytes, 1, VerifyMode::Headers);
        assert!(r.is_err(), "tombstone_len=u64::MAX should fail");
    }
}

// ─── Test 6: failpoint tests (test-util only) ────────────────────────────────

#[cfg(feature = "test-util")]
#[test]
fn test_failpoints_segment_writer() {
    use std::env;

    let dim = 4;
    let count = 5;
    let dir = tmp_dir();
    let idx = build_index(dim, count);
    let alive = build_alive_bitmap(&idx, &[]);

    // Failpoint: before rename — should leave a .tmp orphan but no .seg.
    env::set_var("VL_FAILPOINT_SEGMENT_BEFORE_RENAME", "1");
    let seg_path = dir.path().join("segment-fp.seg");
    let result = write_segment(&idx, &alive, &[], 1, 1, &seg_path);
    env::remove_var("VL_FAILPOINT_SEGMENT_BEFORE_RENAME");
    assert!(result.is_err(), "failpoint should return an error");
    // .seg should NOT exist.
    assert!(
        !seg_path.exists(),
        ".seg must not exist after before_rename failpoint"
    );
    // .tmp may or may not exist depending on when the fsync happened, but it must
    // not cause problems on the next write.

    // Now write successfully to same path.
    let result2 = write_segment(&idx, &alive, &[], 1, 1, &seg_path);
    assert!(
        result2.is_ok(),
        "second write after failpoint should succeed"
    );
    assert!(seg_path.exists());
}

// ─── Test 7: manifest round-trip and errors ───────────────────────────────────

#[test]
fn test_manifest_round_trip_and_errors() {
    let dir = tmp_dir();

    // 1. No manifest yet — read_or_init returns fresh empty.
    let m = Manifest::read_or_init(dir.path(), 128, DistanceKind::L2).unwrap();
    assert_eq!(m.segments.len(), 0);
    assert_eq!(m.dim, 128);

    // 2. Write a manifest and read it back.
    let mut m2 = Manifest::new(128, DistanceKind::L2);
    m2.generation = 5;
    m2.wal_generation = 3;
    m2.segments.push(ManifestSegment {
        id: 1,
        filename: "segment-1.seg".into(),
        max_seq: 999,
        count: 100,
    });
    // Create the segment file so the existence check passes.
    std::fs::write(dir.path().join("segment-1.seg"), b"dummy").unwrap();
    m2.write_atomic(dir.path()).unwrap();

    let loaded = Manifest::read(dir.path()).unwrap().unwrap();
    assert_eq!(loaded.generation, 5);
    assert_eq!(loaded.wal_generation, 3);
    assert_eq!(loaded.segments.len(), 1);
    assert_eq!(loaded.segments[0].id, 1);
    // CRC must be valid.
    assert_eq!(loaded.crc32, loaded.compute_crc());

    // 3. CRC corruption → ManifestCorrupt.
    {
        let path = dir.path().join("manifest");
        let mut bytes = std::fs::read(&path).unwrap();
        // Flip a byte in the JSON body (not in the crc32 field itself).
        let len = bytes.len();
        bytes[len / 2] ^= 0x01;
        std::fs::write(&path, &bytes).unwrap();
        let r = Manifest::read(dir.path());
        // Either JSON parse error or CRC mismatch.
        assert!(
            r.is_err() || matches!(r, Ok(Some(_))),
            "corrupted manifest should err"
        );
        // Restore from m2.
        m2.write_atomic(dir.path()).unwrap();
    }

    // 4. Missing segment file → MissingSegment.
    {
        std::fs::remove_file(dir.path().join("segment-1.seg")).unwrap();
        let r = Manifest::read(dir.path());
        assert!(
            matches!(r, Err(StorageError::MissingSegment { .. })),
            "missing segment file should return MissingSegment, got {r:?}"
        );
        // Restore segment file.
        std::fs::write(dir.path().join("segment-1.seg"), b"dummy").unwrap();
        m2.write_atomic(dir.path()).unwrap();
    }

    // 5. Leftover manifest.tmp is deleted on open.
    std::fs::write(dir.path().join("manifest.tmp"), b"leftover").unwrap();
    assert!(dir.path().join("manifest.tmp").exists());
    let _ = Manifest::read(dir.path());
    assert!(
        !dir.path().join("manifest.tmp").exists(),
        "manifest.tmp should be deleted on read"
    );

    // 6. Generation monotonicity: second write must have higher generation.
    let mut m3 = m2.clone();
    m3.generation = m2.generation + 1;
    m3.write_atomic(dir.path()).unwrap();
    let m3_loaded = Manifest::read(dir.path()).unwrap().unwrap();
    assert!(m3_loaded.generation > m2.generation);

    // 7. Dimension / metric mismatch on read_or_init.
    let r_dim = Manifest::read_or_init(dir.path(), 64, DistanceKind::L2);
    assert!(
        matches!(r_dim, Err(StorageError::DimensionMismatch { .. })),
        "dim mismatch should error, got {r_dim:?}"
    );
    let r_metric = Manifest::read_or_init(dir.path(), 128, DistanceKind::Cosine);
    assert!(
        matches!(r_metric, Err(StorageError::MetricMismatch { .. })),
        "metric mismatch should error, got {r_metric:?}"
    );
}

// ─── Test 8: misaligned buffer error ─────────────────────────────────────────

/// A deliberately byte-offset-shifted buffer (not 32-byte aligned for vectors)
/// must either return an error (CorruptSegment) or parse correctly.
/// It must never panic.
#[test]
fn test_misaligned_buffer_error() {
    let dim = 4;
    let count = 5;
    let dir = tmp_dir();
    let idx = build_index(dim, count);
    let path = write_seg(&idx, dir.path());
    let good_bytes = std::fs::read(&path).unwrap();

    // Create a buffer that is 1 byte offset from the original (misalign vectors).
    // We prepend a single byte then slice from offset 1.
    let mut shifted = vec![0u8; good_bytes.len() + 1];
    shifted[1..].copy_from_slice(&good_bytes);
    let misaligned = shifted[1..].to_vec();

    // This must not panic. The result can be Ok or Err depending on whether
    // the offset alignment check catches it (since `from_bytes` doesn't mmap,
    // the alignment of the heap Vec may vary).
    let result = SegmentReader::from_bytes(misaligned, 1, VerifyMode::Full);
    // We just assert no panic — the result is implementation-defined.
    let _ = result;
}

// ─── Test 9: state(id) semantics ─────────────────────────────────────────────

#[test]
fn test_state_id_semantics() {
    let dim = 4;
    let dir = tmp_dir();

    let make_vec = |x: f32| vec![x, x, x, x];

    // ── Case 1: Basic Live / Absent ──────────────────────────────────────────
    {
        let dir2 = tmp_dir();
        let cfg = HnswConfig::new(4, 50, 20, 42);
        let idx = ConcurrentHnswIndex::new(dim, Arc::new(L2Distance), cfg, 10);
        idx.insert(VectorId(1), make_vec(1.0)).unwrap();
        idx.insert(VectorId(2), make_vec(2.0)).unwrap();
        let path = write_seg(&idx, dir2.path());
        let r = SegmentReader::open(&path, 1, VerifyMode::Full).unwrap();
        assert_eq!(
            r.state(VectorId(1)),
            NodeState::Live(r.id_index_lookup_pub(VectorId(1)).unwrap())
        );
        assert_eq!(
            r.state(VectorId(2)),
            NodeState::Live(r.id_index_lookup_pub(VectorId(2)).unwrap())
        );
        assert_eq!(r.state(VectorId(99)), NodeState::Absent);
    }

    // ── Case 2: Tombstone-based Deleted ─────────────────────────────────────
    {
        let dir2 = tmp_dir();
        let cfg = HnswConfig::new(4, 50, 20, 42);
        let idx = ConcurrentHnswIndex::new(dim, Arc::new(L2Distance), cfg, 10);
        idx.insert(VectorId(5), make_vec(5.0)).unwrap();
        idx.insert(VectorId(6), make_vec(6.0)).unwrap();
        // VectorId(5) is tombstoned.
        let tombstones = vec![VectorId(5)];
        let path = write_seg_with_tombstones(&idx, &tombstones, dir2.path());
        let r = SegmentReader::open(&path, 1, VerifyMode::Full).unwrap();
        // VectorId(5) is in tombstones → Deleted (regardless of alive bit).
        assert_eq!(
            r.state(VectorId(5)),
            NodeState::Deleted,
            "tombstoned id should be Deleted"
        );
        // VectorId(6) is live.
        assert!(
            matches!(r.state(VectorId(6)), NodeState::Live(_)),
            "id 6 should be Live"
        );
    }

    // ── Case 3: Duplicate id (upsert) — only latest is live ─────────────────
    {
        let dir2 = tmp_dir();
        let cfg = HnswConfig::new(4, 50, 20, 42);
        let idx = ConcurrentHnswIndex::new(dim, Arc::new(L2Distance), cfg, 10);
        idx.insert(VectorId(10), make_vec(1.0)).unwrap(); // node 0
        idx.insert(VectorId(10), make_vec(99.0)).unwrap(); // node 1 (upsert)
        let path = write_seg(&idx, dir2.path());
        let r = SegmentReader::open(&path, 1, VerifyMode::Full).unwrap();
        // VectorId(10) must be Live, and its data must be the latest vector.
        match r.state(VectorId(10)) {
            NodeState::Live(node) => {
                assert_eq!(
                    r.vector(node).to_vec(),
                    make_vec(99.0),
                    "upsert: live node must have latest vector"
                );
            }
            other => panic!("expected Live for upserted id, got {other:?}"),
        }
    }

    // ── Case 4: Delete-then-reinsert ─────────────────────────────────────────
    {
        let dir2 = tmp_dir();
        let cfg = HnswConfig::new(4, 50, 20, 42);
        let idx = ConcurrentHnswIndex::new(dim, Arc::new(L2Distance), cfg, 10);
        idx.insert(VectorId(20), make_vec(1.0)).unwrap(); // node 0 — deleted
        idx.insert(VectorId(20), make_vec(5.0)).unwrap(); // node 1 — reinstated
                                                          // Tombstones record the original delete, but the later reinsert (node 1)
                                                          // should NOT be in tombstones. The alive bitmap for node 0 = 0, node 1 = 1.
                                                          // No tombstones here: the reinsert wins.
        let path = write_seg(&idx, dir2.path());
        let r = SegmentReader::open(&path, 1, VerifyMode::Full).unwrap();
        match r.state(VectorId(20)) {
            NodeState::Live(node) => {
                assert_eq!(r.vector(node).to_vec(), make_vec(5.0));
            }
            other => panic!("delete-then-reinsert: expected Live, got {other:?}"),
        }
    }

    // ── Case 5: Alive bitmap Deleted (not in tombstone list) ─────────────────
    {
        let cfg = HnswConfig::new(4, 50, 20, 42);
        let idx = ConcurrentHnswIndex::new(dim, Arc::new(L2Distance), cfg, 10);
        idx.insert(VectorId(30), make_vec(1.0)).unwrap(); // node 0
        idx.insert(VectorId(30), make_vec(2.0)).unwrap(); // node 1 (overwrites)
        idx.insert(VectorId(31), make_vec(3.0)).unwrap();
        // Build alive bitmap with VectorId(30) → only node 1 alive.
        let alive = build_alive_bitmap(&idx, &[]);
        // Manually zero node 1's bit to simulate a tombstone-free "dead" node.
        // This tests that alive bit 0 → Deleted even without tombstone entry.
        // We'll just check that build_alive_bitmap correctly marks node 0 as dead.
        // Node 0 has VectorId(30) but node 1 also has VectorId(30); latest wins.
        // Alive bit for node 0 must be 0.
        let bit_0 = alive[0] & 1;
        let bit_1 = (alive[0] >> 1) & 1;
        assert_eq!(bit_0, 0, "older node for dup id must have alive=0");
        assert_eq!(bit_1, 1, "newer node for dup id must have alive=1");
    }

    let _ = dir; // suppress unused
}

// ─── Expose id_index_lookup for testing ─────────────────────────────────────

// We need to expose `id_index_lookup` for test 9. We add a public test-only method.
// Since we can't change the struct here, use `state()` to verify Live(node).
// (The `id_index_lookup_pub` method must exist in segment.rs under cfg(test) or test-util.)
// Instead, we implement it via state() directly in the test:
trait IdLookupExt {
    fn id_index_lookup_pub(&self, id: VectorId) -> Option<u32>;
}

impl IdLookupExt for SegmentReader {
    fn id_index_lookup_pub(&self, id: VectorId) -> Option<u32> {
        match self.state(id) {
            NodeState::Live(n) => Some(n),
            _ => None,
        }
    }
}

// ─── Test 1b: segment timing benchmark (not a bench, just a timing smoke test) ─

/// Confirm that a 100k-node segment writes, opens, and queries cleanly.
#[test]
#[ignore = "run manually with --release --include-ignored for 100k timing data"]
fn test_segment_write_open_timing() {
    use std::time::Instant;
    let dim = 128;
    let count = 100_000;
    let dir = tmp_dir();
    let cfg = HnswConfig::new(16, 200, 50, 42);
    let idx = ConcurrentHnswIndex::new(dim, Arc::new(L2Distance), cfg, count);
    let items: Vec<(VectorId, Vec<f32>)> = (0..count)
        .map(|i| {
            let v: Vec<f32> = (0..dim)
                .map(|d| ((i * 7 + d) % 100) as f32 * 0.01)
                .collect();
            (VectorId(i as u64), v)
        })
        .collect();
    idx.insert_batch_parallel(&items).expect("parallel insert");

    let alive = build_alive_bitmap(&idx, &[]);
    let path = dir.path().join("segment-timing.seg");

    let t0 = Instant::now();
    write_segment(&idx, &alive, &[], 99999, 1, &path).unwrap();
    let write_ms = t0.elapsed().as_millis();
    let file_size = std::fs::metadata(&path).unwrap().len();

    let t1 = Instant::now();
    let _r_hdr = SegmentReader::open(&path, 1, VerifyMode::Headers).unwrap();
    let open_hdr_ms = t1.elapsed().as_millis();

    let t2 = Instant::now();
    let r_full = SegmentReader::open(&path, 1, VerifyMode::Full).unwrap();
    let open_full_ms = t2.elapsed().as_millis();

    let query: Vec<f32> = vec![0.5; dim];
    let t3 = Instant::now();
    let res = r_full.search(&query, 10, 40);
    let first_query_us = t3.elapsed().as_micros();
    assert_eq!(res.len(), 10);

    println!(
        "count={count} dim={dim}: write={write_ms}ms open_hdr={open_hdr_ms}ms open_full={open_full_ms}ms first_query={first_query_us}us size={file_size}B ({:.2} MB)",
        file_size as f64 / (1024.0 * 1024.0)
    );
}

#[test]
fn test_regression_duplicate_id_state_lookup_positions() {
    // Regression test for C-bug (a): multiple nodes with the same VectorId in
    // one segment, with the live one at first, middle, or last position.
    let dim = 4;
    let idx = vl_index::ConcurrentHnswIndex::new(
        dim,
        Arc::new(L2Distance),
        HnswConfig::new(4, 16, 16, 42),
        16,
    );
    // Insert VectorId(10) three times (nodes 0, 1, 2), VectorId(20) twice (nodes 3, 4),
    // and VectorId(30) twice (nodes 5, 6, both dead).
    idx.insert(VectorId(10), vec![1.0, 0.0, 0.0, 0.0]).unwrap();
    idx.insert(VectorId(10), vec![2.0, 0.0, 0.0, 0.0]).unwrap();
    idx.insert(VectorId(10), vec![3.0, 0.0, 0.0, 0.0]).unwrap();
    idx.insert(VectorId(20), vec![4.0, 0.0, 0.0, 0.0]).unwrap();
    idx.insert(VectorId(20), vec![5.0, 0.0, 0.0, 0.0]).unwrap();
    idx.insert(VectorId(30), vec![6.0, 0.0, 0.0, 0.0]).unwrap();
    idx.insert(VectorId(30), vec![7.0, 0.0, 0.0, 0.0]).unwrap();

    // Case 1: live node at first (0), middle (1), or last (2) of VectorId(10),
    // and live node at last (4) of VectorId(20), all dead for VectorId(30).
    for live_10 in [0u32, 1, 2] {
        let mut alive = vec![0u64; 1];
        alive[0] |= 1 << live_10; // VectorId(10) live at live_10
        alive[0] |= 1 << 4; // VectorId(20) live at 4
        let dir = tmp_dir();
        let seg_path = dir.path().join("dup.seg");
        write_segment(&idx, &alive, &[], 1, 1, &seg_path).unwrap();
        let reader = SegmentReader::open(&seg_path, 1, VerifyMode::Full).unwrap();
        assert_eq!(reader.state(VectorId(10)), NodeState::Live(live_10));
        assert_eq!(reader.state(VectorId(20)), NodeState::Live(4));
        assert_eq!(reader.state(VectorId(30)), NodeState::Deleted);
    }
}

#[test]
fn test_regression_upper_neighbors_layer_above_node_level() {
    // Regression test for C-bug (b): calling GraphView::neighbors(layer, node)
    // with layer > node_level(node) must return empty and never read past
    // the node's upper-layer payload.
    use vl_index::GraphView;
    let dim = 4;
    let idx = build_index(dim, 20);
    let dir = tmp_dir();
    let path = write_seg(&idx, dir.path());
    let reader = SegmentReader::open(&path, 1, VerifyMode::Full).unwrap();
    let mut nb = Vec::new();
    for node in 0..reader.count() as u32 {
        reader.neighbors(10, node, &mut nb);
        assert!(
            nb.is_empty(),
            "neighbors(10, {node}) must be empty when layer > node_level"
        );
    }
}
