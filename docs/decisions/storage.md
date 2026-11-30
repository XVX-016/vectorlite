# ADR: Phase 4 — Storage, Persistence & Crash Safety (Amended)

**Status:** Approved (with amendments)  
**Phase:** 4  
**Date:** 2026-11-30

---

## Decisions

### D-1: `RwLock<Arc<View>>` & Rotation-Based Sealing

**Decision:** `Collection` holds `view: RwLock<Arc<View>>` where `View { active, frozen, segments }`. `ActiveState` bundles a `ConcurrentHnswIndex` memtable, its own WAL file (`wal-<gen>.log`), and per-memtable `latest_seq` / `tombstones` maps. Writers hold the `view` read lock across slot reservation, WAL append, and memtable insert. Sealing is single-flight (`seal_mutex`): it swaps in a fresh `ActiveState` under the write lock, writes the segment zero-copy from `frozen`, commits the manifest, publishes a new `View` atomically, and deletes the old WAL.

---

### D-2: Pre-WAL Validation & Atomic Slot Reservation

**Decision:** Validate vector dimensions, finiteness, and zero-norm (for Cosine) **before** acquiring locks or appending to the WAL. Reserve a node slot (`reserved_nodes: AtomicUsize`) under the `view` read lock before WAL append; if full or `wal_bytes >= wal_size_limit`, release the lock, seal/rotate, and retry. Writers wait on a `Condvar` if a seal is in progress and the new memtable is full.

**Invariant:** Every acknowledged WAL record is guaranteed to replay cleanly without validation or capacity errors.

---

### D-3: Version, Liveness & Tombstone Semantics

**Decision:** Newest wins by source order (`active` > `frozen` > newest segment > ... > oldest segment). Segments (Version 2) store a per-node `alive` bitmap and a sorted `(VectorId, u32)` ID-index section. Search filters at the result stage with over-fetch and bounded `ef` retry until `k` live results are found or candidates are exhausted.

---

### D-4: Manifest Commit Point, Multi-WAL Recovery & Global Sequence Numbers

**Decision:** `std::fs::rename("manifest.tmp", "manifest")` is the sole commit point; `manifest.tmp` is deleted on `open()`. Manifest includes `crc32` and `wal_generation` (oldest WAL not covered by segments). Sequence numbers are global and monotone across rotations (`start_seq` in WAL header). `open()` replays all WALs with `gen >= wal_generation` in order, seals extra replayed memtables, and deletes older WALs.

---

### D-5: Strict WAL Torn-Tail & Bounds Checking

**Decision:** A bad CRC is a torn tail **only** when it is the last record in the file; a bad CRC followed by valid data returns `StorageError::CorruptWal` unless `repair: true` is set. `payload_len` is bounds-checked against remaining file bytes before allocation, and `record_crc` covers `payload_len`.

---

### D-6: `LOCK` File, Poisoning & Unix Directory `fsync`

**Decision:** `Collection::open` acquires an exclusive advisory lock on `<dir>/LOCK` via `std::fs::File::try_lock()`. Any WAL write error or `fsync` error poisons the `Collection` (`poisoned: AtomicBool`), failing all subsequent writes and seals with `StorageError::Poisoned`. On Unix, `fsync` the directory fd after manifest rename, segment rename, WAL creation, and WAL deletion.

---

### D-7: Crash Testing (Process Kill vs. Power Loss) & `test-util` Feature

**Decision:**
- `crash_test` spawns a pre-built `crash_writer` child process (sequential writer, small memtable capacity, upserts + deletes, `FsyncPolicy::Always`), kills it with `Child::kill()` after a random delay and random ACK count, and verifies via `get`/`scan_all` that the recovered state equals applying a prefix of the operation list containing all acknowledged ops and at most one extra. This tests **process-crash** safety.
- `LossyFile` and `failpoints` are gated behind `#[cfg(feature = "test-util")]`. `LossyFile` simulates **power-loss** (unsynced OS page cache) by truncating unsynced WAL and manifest bytes at random.

---

### D-8: Segment Alignment, Little-Endian Enforcement, and `VerifyMode`

**Decision:** Enforce little-endian at compile time (`compile_error!` on big-endian). Align every typed segment section to 8 bytes (`vectors` to 32 bytes). `VerifyMode::Headers` verifies header + footer CRCs only (fast 1M open, **cannot detect bit rot in vector payloads**); `VerifyMode::Full` (and `vl-cli verify`) verifies every section CRC.
