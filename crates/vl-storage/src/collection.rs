//! Durable, crash-safe vector collection combining a concurrent HNSW memtable,
//! WAL rotation, immutable mmap segments, and an atomic manifest.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use vl_core::kernels::{resolve_kernel, DistanceKernelFn};
use vl_core::{CosineDistance, Distance, DistanceKind, InnerProductDistance, L2Distance, VectorId};
use vl_index::concurrent_hnsw::ConcurrentHnswIndex;
use vl_index::graph_view::{search_graph_raw, GraphView};
use vl_index::hnsw::{HnswConfig, SearchScratch};

use crate::manifest::{Manifest, ManifestSegment};
use crate::segment::{write_segment, NodeState, SegmentReader};
use crate::wal::{WalReader, WalRecord, WalWriter};
use crate::{FsyncPolicy, StorageError, StorageFile, VerifyMode};

// ─── Failpoint helper ─────────────────────────────────────────────────────────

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

// ─── Configuration ────────────────────────────────────────────────────────────

/// Configuration for opening or creating a [`Collection`].
#[derive(Debug, Clone)]
pub struct CollectionConfig {
    /// Vector dimensionality.
    pub dim: usize,
    /// Distance metric.
    pub metric: DistanceKind,
    /// HNSW parameters for memtables.
    pub hnsw_config: HnswConfig,
    /// Maximum number of internal nodes per memtable before rotation/seal.
    pub memtable_capacity: usize,
    /// Maximum WAL file size in bytes before triggering rotation/seal.
    pub wal_max_bytes: u64,
    /// Fsync policy for WAL writes.
    pub fsync_policy: FsyncPolicy,
    /// Verification mode when opening segments.
    pub verify_mode: VerifyMode,
    /// Whether to truncate mid-file corrupt WAL records on open.
    pub repair_wal: bool,
}

impl CollectionConfig {
    /// Create a default configuration for `dim` and `metric`.
    pub fn new(dim: usize, metric: DistanceKind) -> Self {
        Self {
            dim,
            metric,
            hnsw_config: HnswConfig::default(),
            memtable_capacity: 65_536,
            wal_max_bytes: 64 * 1024 * 1024,
            fsync_policy: FsyncPolicy::Always,
            verify_mode: VerifyMode::Headers,
            repair_wal: false,
        }
    }
}

// ─── ActiveState & View ───────────────────────────────────────────────────────

/// Mutable memtable paired with its own WAL file and latest-state map.
pub struct ActiveState {
    generation: u64,
    memtable: ConcurrentHnswIndex,
    wal: Mutex<Option<WalWriter<File>>>,
    reserved_slots: AtomicUsize,
    wal_bytes: AtomicU64,
    /// Maps `VectorId` -> `(seq, Some(internal_node))` if live, or `(seq, None)` if deleted.
    latest_state: RwLock<HashMap<VectorId, (u64, Option<u32>)>>,
}

impl ActiveState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        generation: u64,
        dir: &Path,
        dim: usize,
        distance: Arc<dyn Distance>,
        hnsw_config: HnswConfig,
        capacity: usize,
        start_seq: u64,
        fsync_policy: FsyncPolicy,
    ) -> Result<Self, StorageError> {
        let wal_path = wal_path(dir, generation);
        let wal = WalWriter::create(&wal_path, dim, distance.kind(), start_seq, fsync_policy)?;
        let wal_bytes = wal.bytes_written();
        let memtable = ConcurrentHnswIndex::new(dim, distance, hnsw_config, capacity);
        Ok(Self {
            generation,
            memtable,
            wal: Mutex::new(Some(wal)),
            reserved_slots: AtomicUsize::new(0),
            wal_bytes: AtomicU64::new(wal_bytes),
            latest_state: RwLock::new(HashMap::new()),
        })
    }

    fn from_replayed(
        generation: u64,
        memtable: ConcurrentHnswIndex,
        latest_state: HashMap<VectorId, (u64, Option<u32>)>,
        reserved: usize,
    ) -> Self {
        Self {
            generation,
            memtable,
            wal: Mutex::new(None),
            reserved_slots: AtomicUsize::new(reserved),
            wal_bytes: AtomicU64::new(0),
            latest_state: RwLock::new(latest_state),
        }
    }

    /// Point-lookup state of `id` in this `ActiveState`.
    pub fn state(&self, id: VectorId) -> NodeState {
        let guard = self.latest_state.read().unwrap_or_else(|e| e.into_inner());
        match guard.get(&id) {
            Some(&(_, Some(node))) => NodeState::Live(node),
            Some(&(_, None)) => NodeState::Deleted,
            None => NodeState::Absent,
        }
    }

    fn vector(&self, node: u32) -> &[f32] {
        self.memtable.vector(node)
    }

    fn close_wal(&self) -> Result<(), StorageError> {
        let mut guard = self.wal.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(w) = guard.take() {
            w.close()?;
        }
        Ok(())
    }
}

/// Consistent point-in-time snapshot of all collection sources.
pub struct View {
    active: Arc<ActiveState>,
    frozen: Option<Arc<ActiveState>>,
    /// Immutable sealed segments ordered oldest -> newest.
    segments: Vec<Arc<SegmentReader>>,
}

// ─── Collection ───────────────────────────────────────────────────────────────

/// Durable, crash-safe vector collection.
pub struct Collection {
    dir: PathBuf,
    config: CollectionConfig,
    distance: Arc<dyn Distance>,
    kernel: DistanceKernelFn,
    view: RwLock<Arc<View>>,
    manifest: Mutex<Manifest>,
    next_seq: AtomicU64,
    next_segment_id: AtomicU64,
    seal_lock: Mutex<()>,
    seal_condvar: Condvar,
    seal_in_progress: AtomicBool,
    poisoned: AtomicBool,
    _lock_file: File,
}

fn make_distance(metric: DistanceKind) -> Arc<dyn Distance> {
    match metric {
        DistanceKind::L2 => Arc::new(L2Distance),
        DistanceKind::Cosine => Arc::new(CosineDistance),
        DistanceKind::InnerProduct => Arc::new(InnerProductDistance),
    }
}

fn make_kernel(metric: DistanceKind) -> DistanceKernelFn {
    match metric {
        DistanceKind::Cosine => resolve_kernel(DistanceKind::InnerProduct),
        other => resolve_kernel(other),
    }
}

fn wal_path(dir: &Path, gen: u64) -> PathBuf {
    dir.join(format!("wal-{gen}.log"))
}

fn segment_filename(id: u64) -> String {
    format!("segment-{id}.seg")
}

fn parse_wal_gen(name: &str) -> Option<u64> {
    let rest = name.strip_prefix("wal-")?.strip_suffix(".log")?;
    rest.parse::<u64>().ok()
}

fn normalize_vec(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
    let inv = 1.0 / norm_sq.sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

impl Collection {
    /// Open or create a [`Collection`] at `dir`.
    ///
    /// Acquires an exclusive advisory lock on `<dir>/LOCK`, cleans up any
    /// leftover `.tmp` files, reads and validates the manifest, opens all
    /// sealed segments, replays any WAL files with `gen >= manifest.wal_generation`,
    /// seals extra replayed memtables, and opens a fresh active WAL.
    pub fn open(dir: &Path, config: CollectionConfig) -> Result<Self, StorageError> {
        fs::create_dir_all(dir)?;

        let lock_path = dir.join("LOCK");
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;
        #[allow(clippy::incompatible_msrv)]
        lock_file.try_lock().map_err(|_| StorageError::Locked)?;

        // Clean up any leftover segment *.seg.tmp files.
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if let Some(name) = entry.file_name().to_str() {
                if name.ends_with(".seg.tmp") {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }

        let mut manifest = Manifest::read_or_init(dir, config.dim as u32, config.metric)?;
        let distance = make_distance(config.metric);
        let kernel = make_kernel(config.metric);

        let mut segments = Vec::with_capacity(manifest.segments.len());
        let mut max_seq: u64 = 0;
        let mut max_seg_id: u64 = 0;
        for seg_meta in &manifest.segments {
            let seg_path = dir.join(&seg_meta.filename);
            let reader = SegmentReader::open(&seg_path, seg_meta.id, config.verify_mode)?;
            segments.push(Arc::new(reader));
            max_seq = max_seq.max(seg_meta.max_seq);
            max_seg_id = max_seg_id.max(seg_meta.id);
        }

        // Discover WAL files.
        let mut wal_gens: Vec<u64> = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if let Some(name) = entry.file_name().to_str() {
                if let Some(gen) = parse_wal_gen(name) {
                    if gen < manifest.wal_generation {
                        let _ = fs::remove_file(entry.path());
                    } else {
                        wal_gens.push(gen);
                    }
                }
            }
        }
        wal_gens.sort_unstable();

        // Replay WAL files in ascending generation order.
        let mut replayed_states: Vec<ActiveState> = Vec::new();
        for &gen in &wal_gens {
            let path = wal_path(dir, gen);
            let (_hdr, records, _valid_end) =
                WalReader::replay(&path, config.dim, config.metric, config.repair_wal)?;
            let cap = config.memtable_capacity.max(records.len().max(1));
            let memtable = ConcurrentHnswIndex::new(
                config.dim,
                Arc::clone(&distance),
                config.hnsw_config,
                cap,
            );
            let mut latest_state: HashMap<VectorId, (u64, Option<u32>)> = HashMap::new();
            let mut count = 0usize;
            for rec in records {
                match rec {
                    WalRecord::Upsert { seq, id, vector } => {
                        max_seq = max_seq.max(seq);
                        let node = memtable.insert_returning_id(id, vector)?;
                        latest_state.insert(id, (seq, Some(node)));
                        count += 1;
                    }
                    WalRecord::Delete { seq, id } => {
                        max_seq = max_seq.max(seq);
                        latest_state.insert(id, (seq, None));
                    }
                }
            }
            replayed_states.push(ActiveState::from_replayed(
                gen,
                memtable,
                latest_state,
                count,
            ));
        }

        // Seal all replayed memtables so recovery leaves a clean active WAL.
        let next_gen = wal_gens
            .last()
            .copied()
            .unwrap_or(manifest.wal_generation.saturating_sub(1))
            + 1;
        let next_gen = next_gen.max(manifest.wal_generation);

        if !replayed_states.is_empty() {
            for state in &replayed_states {
                if state.memtable.is_empty() && state.latest_state.read().unwrap().is_empty() {
                    let _ = fs::remove_file(wal_path(dir, state.generation));
                    continue;
                }
                max_seg_id += 1;
                let seg_id = max_seg_id;
                let fname = segment_filename(seg_id);
                let seg_path = dir.join(&fname);
                let (alive, tombstones, state_max_seq) = compute_seal_metadata(state);
                write_segment(
                    &state.memtable,
                    &alive,
                    &tombstones,
                    state_max_seq,
                    seg_id,
                    &seg_path,
                )?;
                manifest.generation += 1;
                manifest.wal_generation = next_gen;
                manifest.segments.push(ManifestSegment {
                    id: seg_id,
                    filename: fname,
                    max_seq: state_max_seq,
                    count: state.memtable.len() as u32,
                });
                manifest.write_atomic(dir)?;
                let reader = SegmentReader::open(&seg_path, seg_id, config.verify_mode)?;
                segments.push(Arc::new(reader));
                let _ = fs::remove_file(wal_path(dir, state.generation));
            }
        }

        let start_seq = max_seq + 1;
        let active = Arc::new(ActiveState::new(
            next_gen,
            dir,
            config.dim,
            Arc::clone(&distance),
            config.hnsw_config,
            config.memtable_capacity,
            start_seq,
            config.fsync_policy,
        )?);

        let view = Arc::new(View {
            active,
            frozen: None,
            segments,
        });

        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            distance,
            kernel,
            view: RwLock::new(view),
            manifest: Mutex::new(manifest),
            next_seq: AtomicU64::new(start_seq),
            next_segment_id: AtomicU64::new(max_seg_id),
            seal_lock: Mutex::new(()),
            seal_condvar: Condvar::new(),
            seal_in_progress: AtomicBool::new(false),
            poisoned: AtomicBool::new(false),
            _lock_file: lock_file,
        })
    }

    /// Validate a vector before touching locks or WAL.
    fn validate_vector(&self, vector: &[f32]) -> Result<(), StorageError> {
        if vector.len() != self.config.dim {
            return Err(StorageError::DimensionMismatch {
                expected: self.config.dim,
                got: vector.len(),
            });
        }
        self.distance.validate_vector(vector)?;
        Ok(())
    }

    /// Upsert `(id, vector)` into the collection.
    pub fn upsert(&self, id: VectorId, vector: Vec<f32>) -> Result<(), StorageError> {
        self.validate_vector(&vector)?;

        loop {
            if self.poisoned.load(Ordering::Acquire) {
                return Err(StorageError::Poisoned);
            }

            let view = {
                let guard = self.view.read().unwrap_or_else(|e| e.into_inner());
                Arc::clone(&*guard)
            };

            // Reserve a node slot BEFORE WAL append.
            #[allow(clippy::incompatible_msrv)]
            let reserved =
                view.active
                    .reserved_slots
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                        if cur < self.config.memtable_capacity
                            && view.active.wal_bytes.load(Ordering::Acquire)
                                < self.config.wal_max_bytes
                        {
                            Some(cur + 1)
                        } else {
                            None
                        }
                    });

            if reserved.is_err() {
                drop(view);
                self.rotate_and_seal_with_backpressure()?;
                continue;
            }

            failpoint!("collection_after_slot_reserve_before_wal");

            let seq = self.next_seq.fetch_add(1, Ordering::AcqRel);
            {
                let wal_guard = view.active.wal.lock().unwrap_or_else(|e| e.into_inner());
                let Some(ref wal) = *wal_guard else {
                    // Active was just rotated; retry on the new active.
                    drop(wal_guard);
                    drop(view);
                    continue;
                };
                if let Err(e) = wal.append_upsert(seq, id, &vector) {
                    self.poisoned.store(true, Ordering::Release);
                    return Err(e);
                }
                view.active
                    .wal_bytes
                    .store(wal.bytes_written(), Ordering::Release);
            }

            failpoint!("collection_after_wal_before_insert");

            let node = view.active.memtable.insert_returning_id(id, vector)?;
            {
                let mut state = view
                    .active
                    .latest_state
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                state
                    .entry(id)
                    .and_modify(|e| {
                        if seq >= e.0 {
                            *e = (seq, Some(node));
                        }
                    })
                    .or_insert((seq, Some(node)));
            }
            return Ok(());
        }
    }

    /// Delete `id` from the collection by appending a tombstone.
    pub fn delete(&self, id: VectorId) -> Result<(), StorageError> {
        loop {
            if self.poisoned.load(Ordering::Acquire) {
                return Err(StorageError::Poisoned);
            }

            let view = {
                let guard = self.view.read().unwrap_or_else(|e| e.into_inner());
                Arc::clone(&*guard)
            };

            if view.active.wal_bytes.load(Ordering::Acquire) >= self.config.wal_max_bytes {
                drop(view);
                self.rotate_and_seal_with_backpressure()?;
                continue;
            }

            let seq = self.next_seq.fetch_add(1, Ordering::AcqRel);
            {
                let wal_guard = view.active.wal.lock().unwrap_or_else(|e| e.into_inner());
                let Some(ref wal) = *wal_guard else {
                    drop(wal_guard);
                    drop(view);
                    continue;
                };
                if let Err(e) = wal.append_delete(seq, id) {
                    self.poisoned.store(true, Ordering::Release);
                    return Err(e);
                }
                view.active
                    .wal_bytes
                    .store(wal.bytes_written(), Ordering::Release);
            }

            {
                let mut state = view
                    .active
                    .latest_state
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                state
                    .entry(id)
                    .and_modify(|e| {
                        if seq >= e.0 {
                            *e = (seq, None);
                        }
                    })
                    .or_insert((seq, None));
            }
            return Ok(());
        }
    }

    /// Rotate the active memtable and seal it to an immutable segment (single-flight).
    pub fn seal(&self) -> Result<(), StorageError> {
        self.rotate_and_seal_internal(false)
    }

    fn rotate_and_seal_with_backpressure(&self) -> Result<(), StorageError> {
        self.rotate_and_seal_internal(true)
    }

    fn rotate_and_seal_internal(&self, allow_wait: bool) -> Result<(), StorageError> {
        let mut guard = self.seal_lock.lock().unwrap_or_else(|e| e.into_inner());
        if allow_wait {
            while self.seal_in_progress.load(Ordering::Acquire) {
                guard = self
                    .seal_condvar
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
            // Check if another thread already rotated to a fresh active with capacity.
            let view = self.view.read().unwrap_or_else(|e| e.into_inner());
            if view.active.reserved_slots.load(Ordering::Acquire) < self.config.memtable_capacity
                && view.active.wal_bytes.load(Ordering::Acquire) < self.config.wal_max_bytes
            {
                return Ok(());
            }
        }

        if self.poisoned.load(Ordering::Acquire) {
            return Err(StorageError::Poisoned);
        }

        self.seal_in_progress.store(true, Ordering::Release);
        let res = self.do_seal();
        self.seal_in_progress.store(false, Ordering::Release);
        self.seal_condvar.notify_all();
        res
    }

    fn do_seal(&self) -> Result<(), StorageError> {
        let old_active = {
            let mut view_guard = self.view.write().unwrap_or_else(|e| e.into_inner());
            let new_gen = view_guard.active.generation + 1;
            let start_seq = self.next_seq.load(Ordering::Acquire);
            let new_active = Arc::new(ActiveState::new(
                new_gen,
                &self.dir,
                self.config.dim,
                Arc::clone(&self.distance),
                self.config.hnsw_config,
                self.config.memtable_capacity,
                start_seq,
                self.config.fsync_policy,
            )?);
            let old = Arc::clone(&view_guard.active);
            let segments = view_guard.segments.clone();
            *view_guard = Arc::new(View {
                active: new_active,
                frozen: Some(Arc::clone(&old)),
                segments,
            });
            old
        };

        old_active.close_wal()?;

        failpoint!("collection_between_swap_and_segment_write");

        let seg_id = self.next_segment_id.fetch_add(1, Ordering::AcqRel) + 1;
        let fname = segment_filename(seg_id);
        let seg_path = self.dir.join(&fname);
        let (alive, tombstones, max_seq) = compute_seal_metadata(&old_active);

        write_segment(
            &old_active.memtable,
            &alive,
            &tombstones,
            max_seq,
            seg_id,
            &seg_path,
        )?;

        failpoint!("collection_after_segment_rename_before_manifest");

        {
            let mut m = self.manifest.lock().unwrap_or_else(|e| e.into_inner());
            let new_wal_gen = {
                let vg = self.view.read().unwrap_or_else(|e| e.into_inner());
                vg.active.generation
            };
            m.generation += 1;
            m.wal_generation = new_wal_gen;
            m.segments.push(ManifestSegment {
                id: seg_id,
                filename: fname,
                max_seq,
                count: old_active.memtable.len() as u32,
            });
            if let Err(e) = m.write_atomic(&self.dir) {
                self.poisoned.store(true, Ordering::Release);
                return Err(e);
            }
        }

        failpoint!("collection_after_manifest_before_wal_delete");

        let reader = Arc::new(SegmentReader::open(
            &seg_path,
            seg_id,
            self.config.verify_mode,
        )?);

        {
            let mut view_guard = self.view.write().unwrap_or_else(|e| e.into_inner());
            let mut segments = view_guard.segments.clone();
            segments.push(reader);
            *view_guard = Arc::new(View {
                active: Arc::clone(&view_guard.active),
                frozen: None,
                segments,
            });
        }

        let old_wal = wal_path(&self.dir, old_active.generation);
        let _ = fs::remove_file(&old_wal);
        #[cfg(unix)]
        {
            if let Ok(dir_file) = File::open(&self.dir) {
                let _ = dir_file.sync_all();
            }
        }

        Ok(())
    }

    /// Look up the latest vector for `id`, returning `None` if absent or deleted.
    pub fn get(&self, id: VectorId) -> Option<Vec<f32>> {
        let view = {
            let guard = self.view.read().unwrap_or_else(|e| e.into_inner());
            Arc::clone(&*guard)
        };

        match view.active.state(id) {
            NodeState::Live(node) => return Some(view.active.vector(node).to_vec()),
            NodeState::Deleted => return None,
            NodeState::Absent => {}
        }
        if let Some(ref frozen) = view.frozen {
            match frozen.state(id) {
                NodeState::Live(node) => return Some(frozen.vector(node).to_vec()),
                NodeState::Deleted => return None,
                NodeState::Absent => {}
            }
        }
        for seg in view.segments.iter().rev() {
            match seg.state(id) {
                NodeState::Live(node) => return Some(seg.vector(node).to_vec()),
                NodeState::Deleted => return None,
                NodeState::Absent => {}
            }
        }
        None
    }

    /// Search for the `k` nearest live vectors to `query` using beam width `ef`.
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
    ) -> Result<Vec<(VectorId, f32)>, StorageError> {
        self.validate_vector(query)?;
        if k == 0 {
            return Ok(Vec::new());
        }

        let mut q_buf;
        let q: &[f32] = if self.config.metric == DistanceKind::Cosine {
            q_buf = query.to_vec();
            normalize_vec(&mut q_buf);
            &q_buf
        } else {
            query
        };

        let view = {
            let guard = self.view.read().unwrap_or_else(|e| e.into_inner());
            Arc::clone(&*guard)
        };

        // Collect sources newest -> oldest.
        enum Source<'a> {
            Mem(&'a ActiveState),
            Seg(&'a SegmentReader),
        }
        impl<'a> Source<'a> {
            fn state(&self, id: VectorId) -> NodeState {
                match self {
                    Source::Mem(a) => a.state(id),
                    Source::Seg(s) => s.state(id),
                }
            }
        }

        let mut sources: Vec<Source<'_>> = Vec::with_capacity(2 + view.segments.len());
        sources.push(Source::Mem(&view.active));
        if let Some(ref frozen) = view.frozen {
            sources.push(Source::Mem(frozen));
        }
        for seg in view.segments.iter().rev() {
            sources.push(Source::Seg(seg));
        }

        let mut merged: Vec<(VectorId, f32)> = Vec::new();
        let mut seen: HashSet<VectorId> = HashSet::new();
        let mut scratch = SearchScratch::new();
        let mut nb_buf = Vec::new();

        for (src_idx, src) in sources.iter().enumerate() {
            let newer = &sources[..src_idx];
            let mut cur_ef = ef.max(k);
            let mut found_for_src = Vec::new();

            for _ in 0..=3 {
                found_for_src.clear();
                let raw: Vec<(VectorId, f32)> = match src {
                    Source::Mem(active) => {
                        if active.memtable.is_empty() {
                            Vec::new()
                        } else {
                            search_graph_raw(
                                &active.memtable,
                                self.kernel,
                                q,
                                cur_ef,
                                &mut scratch,
                                &mut nb_buf,
                            )
                            .into_iter()
                            .filter_map(|(node, dist)| {
                                let ext = active.memtable.external_id(node);
                                match active.state(ext) {
                                    NodeState::Live(live_node) if live_node == node => {
                                        Some((ext, dist))
                                    }
                                    _ => None,
                                }
                            })
                            .collect()
                        }
                    }
                    Source::Seg(seg) => seg.search(q, cur_ef, cur_ef),
                };

                for (id, dist) in raw {
                    let shadowed = newer
                        .iter()
                        .any(|n| !matches!(n.state(id), NodeState::Absent));
                    if !shadowed && seen.insert(id) {
                        found_for_src.push((id, dist));
                    }
                }

                let src_len = match src {
                    Source::Mem(a) => a.memtable.len(),
                    Source::Seg(s) => s.count(),
                };
                if found_for_src.len() >= k || cur_ef >= src_len {
                    break;
                }
                cur_ef = cur_ef.saturating_mul(2);
            }
            merged.extend(found_for_src);
        }

        merged.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0 .0.cmp(&b.0 .0)));
        merged.truncate(k);
        Ok(merged)
    }

    /// Return the number of live vectors across the collection.
    pub fn len_live(&self) -> usize {
        self.scan_all_internal().len()
    }

    /// Scan all live `(VectorId, Vec<f32>)` pairs across the collection.
    #[cfg(feature = "test-util")]
    pub fn scan_all(&self) -> HashMap<VectorId, Vec<f32>> {
        self.scan_all_internal()
    }

    fn scan_all_internal(&self) -> HashMap<VectorId, Vec<f32>> {
        let view = {
            let guard = self.view.read().unwrap_or_else(|e| e.into_inner());
            Arc::clone(&*guard)
        };
        let mut out: HashMap<VectorId, Vec<f32>> = HashMap::new();

        for seg in &view.segments {
            for node in 0..seg.count() as u32 {
                let id = seg.external_id(node);
                match seg.state(id) {
                    NodeState::Live(live_n) if live_n == node => {
                        out.insert(id, seg.vector(node).to_vec());
                    }
                    NodeState::Deleted => {
                        out.remove(&id);
                    }
                    _ => {}
                }
            }
            for tomb_id in seg.tombstones() {
                out.remove(&tomb_id);
            }
        }
        if let Some(ref frozen) = view.frozen {
            apply_active_to_map(frozen, &mut out);
        }
        apply_active_to_map(&view.active, &mut out);
        out
    }

    /// Close the collection cleanly, flushing and closing the active WAL.
    pub fn close(self) -> Result<(), StorageError> {
        let view = self.view.read().unwrap_or_else(|e| e.into_inner());
        view.active.close_wal()?;
        Ok(())
    }
}

fn apply_active_to_map(active: &ActiveState, out: &mut HashMap<VectorId, Vec<f32>>) {
    let guard = active
        .latest_state
        .read()
        .unwrap_or_else(|e| e.into_inner());
    for (&id, &(_, opt_node)) in guard.iter() {
        match opt_node {
            Some(node) => {
                out.insert(id, active.vector(node).to_vec());
            }
            None => {
                out.remove(&id);
            }
        }
    }
}

fn compute_seal_metadata(state: &ActiveState) -> (Vec<u64>, Vec<VectorId>, u64) {
    let count = state.memtable.len();
    let mut alive = vec![0u64; count.div_ceil(64)];
    let mut tombstones = Vec::new();
    let mut max_seq = 0u64;

    let guard = state.latest_state.read().unwrap_or_else(|e| e.into_inner());
    for (&id, &(seq, opt_node)) in guard.iter() {
        max_seq = max_seq.max(seq);
        match opt_node {
            Some(node) => {
                let idx = node as usize;
                if idx < count {
                    alive[idx / 64] |= 1u64 << (idx % 64);
                }
            }
            None => tombstones.push(id),
        }
    }
    tombstones.sort_unstable();
    (alive, tombstones, max_seq)
}

/// Helper for `StorageFile` trait usage in tests.
pub fn _storage_file_marker<F: StorageFile>(_f: &F) {}
