//! Recovery failpoint tests (isolated binary so env vars don't race with other tests).

#![cfg(feature = "test-util")]

use std::env;
use vl_core::{DistanceKind, VectorId};
use vl_index::hnsw::HnswConfig;
use vl_storage::collection::{Collection, CollectionConfig};
use vl_storage::{FsyncPolicy, VerifyMode};

fn cfg(dim: usize, metric: DistanceKind, cap: usize) -> CollectionConfig {
    let mut c = CollectionConfig::new(dim, metric);
    c.hnsw_config = HnswConfig::new(4, 32, 20, 42);
    c.memtable_capacity = cap;
    c.fsync_policy = FsyncPolicy::Never;
    c.verify_mode = VerifyMode::Full;
    c
}

#[test]
fn test_recovery_failpoints() {
    let failpoints = [
        (
            "VL_FAILPOINT_COLLECTION_AFTER_SLOT_RESERVE_BEFORE_WAL",
            false,
        ),
        ("VL_FAILPOINT_COLLECTION_AFTER_WAL_BEFORE_INSERT", false),
        (
            "VL_FAILPOINT_COLLECTION_BETWEEN_SWAP_AND_SEGMENT_WRITE",
            true,
        ),
        (
            "VL_FAILPOINT_COLLECTION_AFTER_SEGMENT_RENAME_BEFORE_MANIFEST",
            true,
        ),
        (
            "VL_FAILPOINT_COLLECTION_AFTER_MANIFEST_BEFORE_WAL_DELETE",
            true,
        ),
    ];

    for (env_key, is_seal) in failpoints {
        let dir = tempfile::tempdir().unwrap();
        let col = Collection::open(dir.path(), cfg(2, DistanceKind::L2, 8)).unwrap();
        col.upsert(VectorId(1), vec![1.0, 2.0]).unwrap();
        col.upsert(VectorId(2), vec![3.0, 4.0]).unwrap();

        env::set_var(env_key, "1");
        let res = if is_seal {
            col.seal()
        } else {
            col.upsert(VectorId(3), vec![5.0, 6.0])
        };
        env::remove_var(env_key);
        assert!(res.is_err(), "expected failpoint {env_key} to err");
        drop(col);

        let col2 = Collection::open(dir.path(), cfg(2, DistanceKind::L2, 8)).unwrap();
        assert_eq!(col2.get(VectorId(1)), Some(vec![1.0, 2.0]));
        assert_eq!(col2.get(VectorId(2)), Some(vec![3.0, 4.0]));
        col2.close().unwrap();
    }
}
