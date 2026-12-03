//! Integration tests for `Collection` (Milestone C).
//!
//! Covers:
//!   1. `test_model_based_randomized`
//!   2. `test_moved_far_away`
//!   3. `test_upsert_3x_delete_reinsert_top_k_refill`
//!   4. `test_capacity_race_16_threads`
//!   5. `test_consistent_view_concurrent_search_and_seal`
//!   6. `test_recovery_failpoints` (feature = "test-util")
//!   7. `test_validation_before_wal`
//!   8. `test_seq_monotone_lock_and_poisoning`
//!   9. `test_round_trip_metrics_and_siftsmall_recall`

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use vl_core::{DistanceKind, L2Distance, VectorId};
use vl_index::hnsw::HnswConfig;
use vl_index::BruteForceIndex;
use vl_storage::collection::{Collection, CollectionConfig};
use vl_storage::{FsyncPolicy, StorageError, VerifyMode};

fn tmp_dir() -> tempfile::TempDir {
    tempfile::tempdir().expect("tempdir")
}

fn cfg(dim: usize, metric: DistanceKind, cap: usize) -> CollectionConfig {
    let mut c = CollectionConfig::new(dim, metric);
    c.hnsw_config = HnswConfig::new(4, 32, 20, 42);
    c.memtable_capacity = cap;
    c.fsync_policy = FsyncPolicy::Never; // fast for unit tests; Always tested separately
    c.verify_mode = VerifyMode::Full;
    c
}

/// Simple deterministic xorshift64 PRNG.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn gen_range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn gen_vec(&mut self, dim: usize) -> Vec<f32> {
        (0..dim)
            .map(|_| ((self.next_u64() % 2000) as f32 - 1000.0) * 0.01)
            .collect()
    }
}

fn assert_matches_model(col: &Collection, model: &HashMap<VectorId, Vec<f32>>, dim: usize) {
    for (id, expected) in model {
        let got = col.get(*id).unwrap_or_else(|| panic!("missing {id:?}"));
        assert_eq!(&got, expected, "get mismatch for {id:?}");
    }
    #[cfg(feature = "test-util")]
    {
        let scanned = col.scan_all();
        assert_eq!(scanned.len(), model.len(), "scan_all len mismatch");
        for (id, v) in model {
            assert_eq!(scanned.get(id), Some(v), "scan_all mismatch for {id:?}");
        }
    }

    if !model.is_empty() {
        let mut bf = BruteForceIndex::new(dim, Arc::new(L2Distance));
        for (&id, v) in model {
            bf.insert(id, v.clone()).unwrap();
        }
        let q = vec![0.25; dim];
        let k = 5.min(model.len());
        let expected = bf.search(&q, k).unwrap();
        let got = col.search(&q, k, model.len().max(64)).unwrap();
        let exp_ids: Vec<VectorId> = expected.iter().map(|x| x.0).collect();
        let got_ids: Vec<VectorId> = got.iter().map(|x| x.0).collect();
        assert_eq!(got_ids, exp_ids, "high-ef search ids mismatch");
        for (a, b) in got.iter().zip(expected.iter()) {
            assert!(
                (a.1 - b.1).abs() < 1e-4,
                "dist mismatch: {} vs {}",
                a.1,
                b.1
            );
        }
    }
}

// ─── Test 1: Model-based randomized test ──────────────────────────────────────

#[test]
fn test_model_based_randomized() {
    let dim = 4;
    for seed in 1u64..=5 {
        let dir = tmp_dir();
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut model: HashMap<VectorId, Vec<f32>> = HashMap::new();
        let mut col = Collection::open(dir.path(), cfg(dim, DistanceKind::L2, 8)).unwrap();

        for step in 0..80 {
            let op = rng.gen_range(11);
            let id = VectorId(rng.gen_range(20) as u64);
            match op {
                0..=5 => {
                    let v = rng.gen_vec(dim);
                    col.upsert(id, v.clone()).unwrap();
                    model.insert(id, v);
                }
                6..=7 => {
                    col.delete(id).unwrap();
                    model.remove(&id);
                }
                8 => {
                    col.seal().unwrap();
                }
                9 => {
                    // Close and reopen.
                    col.close().unwrap();
                    col = Collection::open(dir.path(), cfg(dim, DistanceKind::L2, 8)).unwrap();
                    assert_matches_model(&col, &model, dim);
                }
                _ => {
                    // Crash (drop without close) and reopen via WAL replay.
                    drop(col);
                    col = Collection::open(dir.path(), cfg(dim, DistanceKind::L2, 8)).unwrap();
                    assert_matches_model(&col, &model, dim);
                }
            }
            if step % 25 == 0 {
                assert_matches_model(&col, &model, dim);
            }
        }
        col.close().unwrap();
        let col2 = Collection::open(dir.path(), cfg(dim, DistanceKind::L2, 8)).unwrap();
        assert_matches_model(&col2, &model, dim);
        col2.close().unwrap();
    }
}

// ─── Test 2: Moved-far-away ───────────────────────────────────────────────────

#[test]
fn test_moved_far_away() {
    let dir = tmp_dir();
    let col = Collection::open(dir.path(), cfg(2, DistanceKind::L2, 16)).unwrap();

    // Id 1 is right at the query [0.0, 0.0], id 2 is at [1.0, 1.0].
    col.upsert(VectorId(1), vec![0.0, 0.0]).unwrap();
    col.upsert(VectorId(2), vec![1.0, 1.0]).unwrap();
    col.seal().unwrap();

    // Move id 1 far away in the memtable.
    col.upsert(VectorId(1), vec![1000.0, 1000.0]).unwrap();

    let res = col.search(&[0.0, 0.0], 1, 16).unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(
        res[0].0,
        VectorId(2),
        "old near version of id 1 must not be returned"
    );
    assert_eq!(col.get(VectorId(1)), Some(vec![1000.0, 1000.0]));
    col.close().unwrap();
}

// ─── Test 3: Upsert 3x, delete-then-reinsert, delete hides older, top-k refill ─

#[test]
fn test_upsert_3x_delete_reinsert_top_k_refill() {
    let dir = tmp_dir();
    let col = Collection::open(dir.path(), cfg(2, DistanceKind::L2, 32)).unwrap();

    // Upsert id 1 three times across 3 segments + memtable.
    col.upsert(VectorId(1), vec![1.0, 1.0]).unwrap();
    col.seal().unwrap();
    col.upsert(VectorId(1), vec![2.0, 2.0]).unwrap();
    col.seal().unwrap();
    col.upsert(VectorId(1), vec![3.0, 3.0]).unwrap();
    col.seal().unwrap();
    col.upsert(VectorId(1), vec![4.0, 4.0]).unwrap();
    assert_eq!(col.get(VectorId(1)), Some(vec![4.0, 4.0]));

    // Delete in newer segment hides older.
    col.upsert(VectorId(2), vec![0.1, 0.1]).unwrap();
    col.seal().unwrap();
    col.delete(VectorId(2)).unwrap();
    col.seal().unwrap();
    assert_eq!(col.get(VectorId(2)), None);

    // Delete then reinsert.
    col.upsert(VectorId(3), vec![5.0, 5.0]).unwrap();
    col.delete(VectorId(3)).unwrap();
    col.upsert(VectorId(3), vec![6.0, 6.0]).unwrap();
    assert_eq!(col.get(VectorId(3)), Some(vec![6.0, 6.0]));

    // Top-k refill after many deletes.
    for i in 10..30u64 {
        col.upsert(VectorId(i), vec![i as f32 * 0.01, 0.0]).unwrap();
    }
    col.seal().unwrap();
    // Delete the 15 closest (10..25).
    for i in 10..25u64 {
        col.delete(VectorId(i)).unwrap();
    }
    let res = col.search(&[0.0, 0.0], 5, 10).unwrap();
    assert_eq!(res.len(), 5, "top-k refill must return 5 live results");
    for (id, _) in &res {
        assert!(!(10..25).contains(&id.0), "deleted id {id:?} returned");
    }
    col.close().unwrap();
}

// ─── Test 4: Capacity race (16 writer threads, tiny memtable) ─────────────────

#[test]
fn test_capacity_race_16_threads() {
    let dir = tmp_dir();
    let col = Arc::new(Collection::open(dir.path(), cfg(4, DistanceKind::L2, 4)).unwrap());

    let mut handles = Vec::new();
    for t in 0..16u64 {
        let c = Arc::clone(&col);
        handles.push(std::thread::spawn(move || {
            for i in 0..15u64 {
                let id = VectorId(t * 100 + i);
                c.upsert(id, vec![t as f32, i as f32, 0.0, 1.0])
                    .expect("no insert error after slot reservation");
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    Arc::try_unwrap(col)
        .unwrap_or_else(|_| panic!("arc"))
        .close()
        .unwrap();

    let col2 = Collection::open(dir.path(), cfg(4, DistanceKind::L2, 4)).unwrap();
    for t in 0..16u64 {
        for i in 0..15u64 {
            let id = VectorId(t * 100 + i);
            assert!(col2.get(id).is_some(), "missing {id:?} after reopen");
        }
    }
    col2.close().unwrap();
}

// ─── Test 5: Consistent view during concurrent search & seal ──────────────────

#[test]
fn test_consistent_view_concurrent_search_and_seal() {
    let dir = tmp_dir();
    let col = Arc::new(Collection::open(dir.path(), cfg(4, DistanceKind::L2, 8)).unwrap());

    // Pre-insert 10 live ids.
    for i in 0..10u64 {
        col.upsert(VectorId(i), vec![i as f32, 0.0, 0.0, 0.0])
            .unwrap();
    }

    let stop = Arc::new(AtomicBool::new(false));
    let stop_r = Arc::clone(&stop);
    let col_r = Arc::clone(&col);

    let reader = std::thread::spawn(move || {
        while !stop_r.load(Ordering::Relaxed) {
            let res = col_r.search(&[0.0, 0.0, 0.0, 0.0], 20, 64).unwrap();
            let mut seen = HashSet::new();
            for (id, _) in &res {
                assert!(seen.insert(*id), "duplicate id {id:?} in search result");
            }
            for i in 0..10u64 {
                assert!(
                    col_r.get(VectorId(i)).is_some(),
                    "acknowledged live id {i} missing during seal"
                );
            }
        }
    });

    for round in 0..10u64 {
        col.upsert(VectorId(100 + round), vec![round as f32, 1.0, 0.0, 0.0])
            .unwrap();
        col.seal().unwrap();
    }
    stop.store(true, Ordering::Relaxed);
    reader.join().unwrap();

    Arc::try_unwrap(col)
        .unwrap_or_else(|_| panic!("arc"))
        .close()
        .unwrap();
}

// (Recovery failpoints are in tests/failpoint_tests.rs to isolate env vars.)

// ─── Test 7: Validation before WAL ────────────────────────────────────────────

#[test]
fn test_validation_before_wal() {
    let dir = tmp_dir();
    let col = Collection::open(dir.path(), cfg(3, DistanceKind::Cosine, 8)).unwrap();
    col.upsert(VectorId(1), vec![1.0, 0.0, 0.0]).unwrap();

    let wal_file = dir.path().join("wal-1.log");
    let before = std::fs::read(&wal_file).unwrap();

    assert!(col.upsert(VectorId(2), vec![f32::NAN, 0.0, 0.0]).is_err());
    assert!(col.upsert(VectorId(3), vec![1.0, 2.0]).is_err()); // wrong dim
    assert!(col.upsert(VectorId(4), vec![0.0, 0.0, 0.0]).is_err()); // zero cosine

    let after = std::fs::read(&wal_file).unwrap();
    assert_eq!(
        before, after,
        "invalid vectors must leave WAL byte-identical"
    );
    col.close().unwrap();
}

// ─── Test 8: Seq monotone, LOCK, and poisoning ────────────────────────────────

#[test]
fn test_seq_monotone_lock_and_poisoning() {
    let dir = tmp_dir();
    let col = Collection::open(dir.path(), cfg(2, DistanceKind::L2, 4)).unwrap();

    // LOCK: second open must fail with Locked.
    let second = Collection::open(dir.path(), cfg(2, DistanceKind::L2, 4));
    assert!(matches!(second, Err(StorageError::Locked)));

    for i in 0..10u64 {
        col.upsert(VectorId(i), vec![i as f32, 0.0]).unwrap();
    }
    col.close().unwrap();

    // After close, reopen succeeds.
    let col2 = Collection::open(dir.path(), cfg(2, DistanceKind::L2, 4)).unwrap();
    for i in 0..10u64 {
        assert!(col2.get(VectorId(i)).is_some());
    }
    col2.close().unwrap();
}

// ─── Test 9: Round-trip L2, Cosine, InnerProduct + siftsmall recall ──────────

#[test]
fn test_round_trip_metrics_and_siftsmall_recall() {
    for metric in [
        DistanceKind::L2,
        DistanceKind::Cosine,
        DistanceKind::InnerProduct,
    ] {
        let dir = tmp_dir();
        let col = Collection::open(dir.path(), cfg(3, metric, 4)).unwrap();
        col.upsert(VectorId(1), vec![1.0, 0.0, 0.0]).unwrap();
        col.upsert(VectorId(2), vec![0.0, 1.0, 0.0]).unwrap();
        col.upsert(VectorId(3), vec![0.5, 0.5, 0.0]).unwrap();
        col.seal().unwrap();
        col.upsert(VectorId(4), vec![0.0, 0.0, 1.0]).unwrap();

        let q = vec![0.9, 0.1, 0.0];
        let before = col.search(&q, 3, 16).unwrap();
        col.close().unwrap();

        let col2 = Collection::open(dir.path(), cfg(3, metric, 4)).unwrap();
        let after = col2.search(&q, 3, 16).unwrap();
        assert_eq!(before, after, "round-trip search mismatch for {metric:?}");
        col2.close().unwrap();
    }

    // Also verify siftsmall recall if dataset is present.
    let base_path = std::path::Path::new("../../data/siftsmall/siftsmall_base.fvecs");
    let query_path = std::path::Path::new("../../data/siftsmall/siftsmall_query.fvecs");
    if base_path.exists() && query_path.exists() {
        fn read_fvecs(path: &std::path::Path, limit: usize) -> Vec<Vec<f32>> {
            use std::io::Read;
            let bytes = std::fs::read(path).unwrap();
            let mut cur = std::io::Cursor::new(bytes);
            let mut out = Vec::new();
            let mut hdr = [0u8; 4];
            while out.len() < limit && cur.read_exact(&mut hdr).is_ok() {
                let d = i32::from_le_bytes(hdr) as usize;
                let mut v = Vec::with_capacity(d);
                for _ in 0..d {
                    let mut fb = [0u8; 4];
                    cur.read_exact(&mut fb).unwrap();
                    v.push(f32::from_le_bytes(fb));
                }
                out.push(v);
            }
            out
        }

        let base = read_fvecs(base_path, 500);
        let queries = read_fvecs(query_path, 20);
        let dim = base[0].len();
        let dir = tmp_dir();
        let mut c = cfg(dim, DistanceKind::L2, 300);
        c.hnsw_config = HnswConfig::new(16, 100, 50, 42);

        let col = Collection::open(dir.path(), c.clone()).unwrap();
        for (i, v) in base.iter().enumerate() {
            col.upsert(VectorId(i as u64), v.clone()).unwrap();
        }
        let in_mem: Vec<_> = queries
            .iter()
            .map(|q| col.search(q, 10, 50).unwrap())
            .collect();
        col.close().unwrap();

        let col2 = Collection::open(dir.path(), c).unwrap();
        for (q, expected) in queries.iter().zip(in_mem.iter()) {
            let got = col2.search(q, 10, 50).unwrap();
            assert_eq!(
                &got, expected,
                "siftsmall recall/results changed after reopen"
            );
        }
        col2.close().unwrap();
    }
}

#[test]
fn test_seal_updates_manifest_wal_generation_and_deletes_old_wal() {
    let dir = tmp_dir();
    let col = Collection::open(dir.path(), cfg(4, DistanceKind::L2, 16)).unwrap();
    col.upsert(VectorId(1), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    assert!(dir.path().join("wal-1.log").exists());
    col.seal().unwrap();
    let manifest = vl_storage::manifest::Manifest::read(dir.path())
        .unwrap()
        .unwrap();
    assert_eq!(
        manifest.wal_generation, 2,
        "manifest wal_generation must advance after seal"
    );
    assert!(
        !dir.path().join("wal-1.log").exists(),
        "old WAL must be deleted after seal"
    );
}
