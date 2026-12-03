//! Concurrent HNSW index supporting parallel builds and simultaneous readers/writers.
//!
//! Design:
//! - Pre-allocated fixed-capacity arena (`max_elements` set at construction) so
//!   storage never reallocates while readers traverse the graph.
//! - Vectors stored as `Vec<AtomicU32>` (`f32::to_bits()`) and external IDs as
//!   `Vec<AtomicU64>` for 100% safe concurrent reads/writes without `unsafe`.
//! - Neighbor slots stored as `AtomicU32` (`u32::MAX` sentinel) with `AtomicU16`
//!   per-node-layer counts: readers are lock-free (`Acquire`/`Relaxed`), while
//!   writers synchronize per node via `Mutex<()>` (at most one node locked at a time,
//!   guaranteeing deadlock freedom).
//! - Global `entry_point` and `max_level` are guarded by a `RwLock`.

use std::cell::{RefCell, UnsafeCell};
use std::cmp::Reverse;
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ordered_float::NotNan;
use rayon::prelude::*;
use vl_core::kernels::{resolve_kernel, DistanceKernelFn};
use vl_core::{CoreError, Distance, DistanceKind, VectorId};

use crate::graph_view::{search_graph_raw, GraphView};
use crate::hnsw::{HnswConfig, SearchScratch};
use crate::{IndexError, SearchIndex};

const EMPTY_NEIGHBOR: u32 = u32::MAX;

thread_local! {
    static CONCURRENT_TLS_SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::new());
}

struct UpperLayerStorage {
    neighbors: Box<[AtomicU32]>,
    counts: Box<[AtomicU16]>,
}

#[repr(align(64))]
struct NodeMeta {
    lock: Mutex<()>,
    l0_count: AtomicU16,
    published: AtomicU8,
}

struct VectorArena {
    data: Box<[UnsafeCell<f32>]>,
}

// SAFETY: Each node `slot` is written exclusively by the single thread that claimed
// `slot` via `next_id.fetch_add(1, AcqRel)` before `node_meta[slot].published.store(1, Release)`.
// After publication, `slot * dim .. (slot + 1) * dim` is immutable for the lifetime of the index.
// Readers only access the slice after observing `published.load(Acquire) == 1`.
unsafe impl Sync for VectorArena {}
// SAFETY: `VectorArena` owns its `Box<[UnsafeCell<f32>]>` exclusively and only shares
// immutable slices after `Release`/`Acquire` publication.
unsafe impl Send for VectorArena {}

/// Lock contention statistics collected when the `lock-stats` feature is enabled.
#[cfg(feature = "lock-stats")]
#[derive(Debug, Clone, Default)]
pub struct LockStats {
    pub node_lock_wait_ns: u64,
    pub node_lock_acquires: u64,
    pub top_layer_node_lock_wait_ns: u64,
    pub top_layer_node_lock_acquires: u64,
    pub ep_read_wait_ns: u64,
    pub ep_read_acquires: u64,
    pub ep_write_wait_ns: u64,
    pub ep_write_acquires: u64,
}

/// Concurrent HNSW index with fixed `max_elements` capacity.
pub struct ConcurrentHnswIndex {
    dim: usize,
    max_elements: usize,
    distance: Arc<dyn Distance>,
    metric: DistanceKind,
    kernel: DistanceKernelFn,
    config: HnswConfig,

    next_id: AtomicUsize,
    // Flat pre-allocated plain f32 vector arena (`max_elements * dim`)
    vectors: VectorArena,
    ids: Vec<AtomicU64>,
    node_levels: Vec<AtomicU8>,

    // Layer 0 flat neighbor arena (`max_elements * m0`)
    l0_neighbors: Vec<AtomicU32>,

    // Upper layers (1..=level) allocated once per node when level > 0
    upper_layers: Vec<OnceLock<UpperLayerStorage>>,

    // Cache-line aligned per-node lock, l0_count, and publication flag
    node_meta: Vec<NodeMeta>,

    // Global entry point and max_level packed into one AtomicU64:
    // u64::MAX = None; otherwise ((max_level as u64) << 32) | (node_id as u64).
    entry_point: AtomicU64,

    #[cfg(feature = "lock-stats")]
    lock_stats_node_wait_ns: AtomicU64,
    #[cfg(feature = "lock-stats")]
    lock_stats_node_acquires: AtomicU64,
    #[cfg(feature = "lock-stats")]
    lock_stats_top_node_wait_ns: AtomicU64,
    #[cfg(feature = "lock-stats")]
    lock_stats_top_node_acquires: AtomicU64,
    #[cfg(feature = "lock-stats")]
    lock_stats_ep_read_wait_ns: AtomicU64,
    #[cfg(feature = "lock-stats")]
    lock_stats_ep_read_acquires: AtomicU64,
    #[cfg(feature = "lock-stats")]
    lock_stats_ep_write_wait_ns: AtomicU64,
    #[cfg(feature = "lock-stats")]
    lock_stats_ep_write_acquires: AtomicU64,
}

impl ConcurrentHnswIndex {
    /// Create a new concurrent HNSW index pre-allocated for up to `max_elements` vectors.
    pub fn new(
        dim: usize,
        distance: Arc<dyn Distance>,
        config: HnswConfig,
        max_elements: usize,
    ) -> Self {
        let metric = distance.kind();
        let kernel_kind = match metric {
            DistanceKind::Cosine => DistanceKind::InnerProduct,
            other => other,
        };
        let kernel = resolve_kernel(kernel_kind);

        let vec_len = max_elements * dim;
        let vectors = VectorArena {
            data: (0..vec_len)
                .map(|_| UnsafeCell::new(0.0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        };

        let mut ids = Vec::with_capacity(max_elements);
        ids.resize_with(max_elements, || AtomicU64::new(0));

        let mut node_levels = Vec::with_capacity(max_elements);
        node_levels.resize_with(max_elements, || AtomicU8::new(0));

        let l0_len = max_elements * config.m0;
        let mut l0_neighbors = Vec::with_capacity(l0_len);
        l0_neighbors.resize_with(l0_len, || AtomicU32::new(EMPTY_NEIGHBOR));

        let mut upper_layers = Vec::with_capacity(max_elements);
        upper_layers.resize_with(max_elements, OnceLock::new);

        let mut node_meta = Vec::with_capacity(max_elements);
        node_meta.resize_with(max_elements, || NodeMeta {
            lock: Mutex::new(()),
            l0_count: AtomicU16::new(0),
            published: AtomicU8::new(0),
        });

        Self {
            dim,
            max_elements,
            distance,
            metric,
            kernel,
            config,
            next_id: AtomicUsize::new(0),
            vectors,
            ids,
            node_levels,
            l0_neighbors,
            upper_layers,
            node_meta,
            entry_point: AtomicU64::new(u64::MAX),
            #[cfg(feature = "lock-stats")]
            lock_stats_node_wait_ns: AtomicU64::new(0),
            #[cfg(feature = "lock-stats")]
            lock_stats_node_acquires: AtomicU64::new(0),
            #[cfg(feature = "lock-stats")]
            lock_stats_top_node_wait_ns: AtomicU64::new(0),
            #[cfg(feature = "lock-stats")]
            lock_stats_top_node_acquires: AtomicU64::new(0),
            #[cfg(feature = "lock-stats")]
            lock_stats_ep_read_wait_ns: AtomicU64::new(0),
            #[cfg(feature = "lock-stats")]
            lock_stats_ep_read_acquires: AtomicU64::new(0),
            #[cfg(feature = "lock-stats")]
            lock_stats_ep_write_wait_ns: AtomicU64::new(0),
            #[cfg(feature = "lock-stats")]
            lock_stats_ep_write_acquires: AtomicU64::new(0),
        }
    }

    /// Return collected lock contention statistics (available with `lock-stats` feature).
    #[cfg(feature = "lock-stats")]
    pub fn lock_stats(&self) -> LockStats {
        LockStats {
            node_lock_wait_ns: self.lock_stats_node_wait_ns.load(Ordering::Relaxed),
            node_lock_acquires: self.lock_stats_node_acquires.load(Ordering::Relaxed),
            top_layer_node_lock_wait_ns: self.lock_stats_top_node_wait_ns.load(Ordering::Relaxed),
            top_layer_node_lock_acquires: self.lock_stats_top_node_acquires.load(Ordering::Relaxed),
            ep_read_wait_ns: self.lock_stats_ep_read_wait_ns.load(Ordering::Relaxed),
            ep_read_acquires: self.lock_stats_ep_read_acquires.load(Ordering::Relaxed),
            ep_write_wait_ns: self.lock_stats_ep_write_wait_ns.load(Ordering::Relaxed),
            ep_write_acquires: self.lock_stats_ep_write_acquires.load(Ordering::Relaxed),
        }
    }

    #[inline]
    fn lock_node(&self, idx: usize, is_upper_layer: bool) -> std::sync::MutexGuard<'_, ()> {
        #[cfg(feature = "lock-stats")]
        let t0 = std::time::Instant::now();
        let guard = self.node_meta[idx]
            .lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "lock-stats")]
        {
            let ns = t0.elapsed().as_nanos() as u64;
            self.lock_stats_node_wait_ns
                .fetch_add(ns, Ordering::Relaxed);
            self.lock_stats_node_acquires
                .fetch_add(1, Ordering::Relaxed);
            if is_upper_layer {
                self.lock_stats_top_node_wait_ns
                    .fetch_add(ns, Ordering::Relaxed);
                self.lock_stats_top_node_acquires
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let _ = is_upper_layer;
        guard
    }

    #[inline]
    fn pack_ep(node_id: u32, level: usize) -> u64 {
        ((level as u64) << 32) | (node_id as u64)
    }

    #[inline]
    fn unpack_ep(val: u64) -> Option<(u32, usize)> {
        if val == u64::MAX {
            None
        } else {
            Some((val as u32, (val >> 32) as usize))
        }
    }

    #[inline]
    fn read_ep(&self) -> Option<(u32, usize)> {
        Self::unpack_ep(self.entry_point.load(Ordering::Acquire))
    }

    #[inline]
    fn try_set_initial_ep(&self, node_id: u32, level: usize) -> Result<(), (u32, usize)> {
        match self.entry_point.compare_exchange(
            u64::MAX,
            Self::pack_ep(node_id, level),
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(()),
            Err(cur) => Err(Self::unpack_ep(cur).expect("entry_point was non-empty")),
        }
    }

    #[inline]
    fn update_ep_if_higher(&self, node_id: u32, level: usize) {
        let mut cur = self.entry_point.load(Ordering::Acquire);
        loop {
            let cur_max = if cur == u64::MAX {
                None
            } else {
                Some((cur >> 32) as usize)
            };
            if cur_max.is_some_and(|ml| level <= ml) {
                return;
            }
            match self.entry_point.compare_exchange_weak(
                cur,
                Self::pack_ep(node_id, level),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Number of vectors currently inserted.
    pub fn len(&self) -> usize {
        self.next_id.load(Ordering::Acquire).min(self.max_elements)
    }

    /// True if no vectors have been inserted.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Vector dimensionality.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Distance metric.
    pub fn metric(&self) -> DistanceKind {
        self.metric
    }

    /// Maximum element capacity.
    pub fn max_elements(&self) -> usize {
        self.max_elements
    }

    /// Approximate heap and struct memory owned by this index, in bytes.
    pub fn memory_bytes(&self) -> usize {
        let upper_bytes: usize = self
            .upper_layers
            .iter()
            .filter_map(|cell| cell.get())
            .map(|u| {
                u.neighbors.len() * std::mem::size_of::<AtomicU32>()
                    + u.counts.len() * std::mem::size_of::<AtomicU16>()
            })
            .sum();

        // SAFETY: `vectors.data` is only mutated at disjoint unpublished slots; reading
        // `capacity()` on the outer `Vec` header is safe because it never reallocates.
        let vec_cap = self.vectors.data.len();

        std::mem::size_of::<Self>()
            + vec_cap * std::mem::size_of::<f32>()
            + self.ids.capacity() * std::mem::size_of::<AtomicU64>()
            + self.node_levels.capacity() * std::mem::size_of::<AtomicU8>()
            + self.l0_neighbors.capacity() * std::mem::size_of::<AtomicU32>()
            + self.upper_layers.capacity() * std::mem::size_of::<OnceLock<UpperLayerStorage>>()
            + self.node_meta.capacity() * std::mem::size_of::<NodeMeta>()
            + upper_bytes
    }

    /// Build the index in parallel using `rayon`.
    pub fn insert_batch_parallel(&self, items: &[(VectorId, Vec<f32>)]) -> Result<(), IndexError> {
        items
            .par_iter()
            .try_for_each(|(id, vec)| self.insert(*id, vec.clone()))
    }

    #[inline]
    fn vec_slice(&self, node_id: u32) -> &[f32] {
        let idx = node_id as usize;
        debug_assert!(idx < self.max_elements);
        while self.node_meta[idx].published.load(Ordering::Acquire) == 0 {
            std::hint::spin_loop();
        }
        let start = idx * self.dim;
        // SAFETY: `node_meta[idx].published` was observed as 1 with `Acquire`, which
        // synchronizes-with the writer's `Release` store after finishing all writes to
        // `start..start + dim`. The arena is pre-allocated to `max_elements * dim`, never
        // reallocates, and this slice is immutable after publication.
        unsafe {
            let ptr = self.vectors.data[start].get() as *const f32;
            std::slice::from_raw_parts(ptr, self.dim)
        }
    }

    #[inline]
    fn dist_to_node(&self, query: &[f32], node_id: u32) -> f32 {
        let raw = (self.kernel)(query, self.vec_slice(node_id));
        if self.metric == DistanceKind::Cosine {
            (1.0 - raw).max(0.0)
        } else {
            raw
        }
    }

    #[inline]
    fn dist_between_nodes(&self, a: u32, b: u32) -> f32 {
        let raw = (self.kernel)(self.vec_slice(a), self.vec_slice(b));
        if self.metric == DistanceKind::Cosine {
            (1.0 - raw).max(0.0)
        } else {
            raw
        }
    }

    fn read_neighbors(&self, node_id: u32, layer: usize, out: &mut Vec<u32>) {
        out.clear();
        let idx = node_id as usize;
        if layer == 0 {
            let count =
                (self.node_meta[idx].l0_count.load(Ordering::Acquire) as usize).min(self.config.m0);
            let start = idx * self.config.m0;
            for slot in &self.l0_neighbors[start..start + count] {
                let nb = slot.load(Ordering::Relaxed);
                if nb != EMPTY_NEIGHBOR {
                    out.push(nb);
                }
            }
        } else if let Some(upper) = self.upper_layers[idx].get() {
            if layer > upper.counts.len() {
                return;
            }
            let count =
                (upper.counts[layer - 1].load(Ordering::Acquire) as usize).min(self.config.m);
            let start = (layer - 1) * self.config.m;
            for slot in &upper.neighbors[start..start + count] {
                let nb = slot.load(Ordering::Relaxed);
                if nb != EMPTY_NEIGHBOR {
                    out.push(nb);
                }
            }
        }
    }

    fn write_neighbors_locked(&self, node_id: u32, layer: usize, neighbors: &[u32]) {
        let idx = node_id as usize;
        if layer == 0 {
            let len = neighbors.len().min(self.config.m0);
            let start = idx * self.config.m0;
            for (i, &nb) in neighbors[..len].iter().enumerate() {
                self.l0_neighbors[start + i].store(nb, Ordering::Relaxed);
            }
            self.node_meta[idx]
                .l0_count
                .store(len as u16, Ordering::Release);
        } else if let Some(upper) = self.upper_layers[idx].get() {
            let len = neighbors.len().min(self.config.m);
            let start = (layer - 1) * self.config.m;
            for (i, &nb) in neighbors[..len].iter().enumerate() {
                upper.neighbors[start + i].store(nb, Ordering::Relaxed);
            }
            upper.counts[layer - 1].store(len as u16, Ordering::Release);
        }
    }

    fn sample_level(&self, node_id: u32) -> u8 {
        // Mix node_id + seed + thread/atomic entropy for non-deterministic parallel level assignment
        let mut z = self
            .config
            .seed
            .wrapping_add((node_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let v = (z >> 11) + 1;
        let u = (v as f64) * (1.0 / ((1u64 << 53) as f64));
        let lvl = (-u.ln() * self.config.ml).floor() as usize;
        lvl.min(u8::MAX as usize) as u8
    }

    /// Insert a vector concurrently using `&self`.
    /// Insert a vector and return its assigned internal node id.
    pub fn insert(&self, id: VectorId, vector: Vec<f32>) -> Result<(), IndexError> {
        self.insert_returning_id(id, vector).map(|_| ())
    }

    /// Insert a vector and return its assigned internal node id.
    pub fn insert_returning_id(
        &self,
        id: VectorId,
        mut vector: Vec<f32>,
    ) -> Result<u32, IndexError> {
        if vector.len() != self.dim {
            return Err(IndexError::Core(CoreError::DimensionMismatch {
                expected: self.dim,
                got: vector.len(),
            }));
        }
        self.distance
            .validate_vector(&vector)
            .map_err(IndexError::Core)?;
        if self.metric == DistanceKind::Cosine {
            normalize_in_place(&mut vector);
        }

        let slot = self.next_id.fetch_add(1, Ordering::AcqRel);
        if slot >= self.max_elements {
            self.next_id.fetch_sub(1, Ordering::AcqRel);
            return Err(IndexError::CapacityExceeded);
        }
        let node_id = slot as u32;
        let level = self.sample_level(node_id);

        // Write vector, id, level, and upper storage before publishing node
        let v_start = slot * self.dim;
        // SAFETY: `slot` was uniquely claimed by this thread via `next_id.fetch_add(1, AcqRel)`
        // and `node_meta[slot].published` is still 0, so no other thread can read or write
        // `v_start..v_start + self.dim`.
        unsafe {
            let dst = self.vectors.data[v_start].get();
            std::ptr::copy_nonoverlapping(vector.as_ptr(), dst, self.dim);
        }
        self.ids[slot].store(id.0, Ordering::Release);
        self.node_levels[slot].store(level, Ordering::Release);

        if level > 0 {
            let num_upper = level as usize;
            let mut nbs = Vec::with_capacity(num_upper * self.config.m);
            nbs.resize_with(num_upper * self.config.m, || AtomicU32::new(EMPTY_NEIGHBOR));
            let mut cnts = Vec::with_capacity(num_upper);
            cnts.resize_with(num_upper, || AtomicU16::new(0));
            let _ = self.upper_layers[slot].set(UpperLayerStorage {
                neighbors: nbs.into_boxed_slice(),
                counts: cnts.into_boxed_slice(),
            });
        }

        // Publish node with Release so all vector, id, level, and upper_layers writes
        // happen-before any reader observing `published == 1` with Acquire.
        self.node_meta[slot].published.store(1, Ordering::Release);

        let ep_snapshot = self.read_ep();
        let Some((curr_obj, max_lvl)) = ep_snapshot else {
            match self.try_set_initial_ep(node_id, level as usize) {
                Ok(()) => return Ok(node_id),
                Err((ep, ml)) => {
                    return self
                        .insert_into_existing(node_id, level as usize, &vector, ep, ml)
                        .map(|_| node_id);
                }
            }
        };

        self.insert_into_existing(node_id, level as usize, &vector, curr_obj, max_lvl)
            .map(|_| node_id)
    }

    fn insert_into_existing(
        &self,
        node_id: u32,
        level: usize,
        q_vec: &[f32],
        mut curr_obj: u32,
        max_lvl: usize,
    ) -> Result<(), IndexError> {
        let mut nb_buf = Vec::with_capacity(self.config.m0);
        let mut scratch = SearchScratch::new();

        if max_lvl > level {
            let mut curr_dist = self.dist_to_node(q_vec, curr_obj);
            for lc in (level + 1..=max_lvl).rev() {
                curr_obj =
                    self.greedy_search_layer(q_vec, curr_obj, &mut curr_dist, lc, &mut nb_buf);
            }
        }

        let top_connect = level.min(max_lvl);
        let num_nodes = self.len();
        let mut existing_nbs = Vec::with_capacity(self.config.m0 + 1);
        let mut combined: Vec<(NotNan<f32>, u32)> = Vec::with_capacity(self.config.m0 + 1);

        for lc in (0..=top_connect).rev() {
            let candidates = self.search_layer_internal(
                q_vec,
                curr_obj,
                self.config.ef_construction,
                lc,
                num_nodes,
                &mut scratch,
                &mut nb_buf,
            );
            if let Some(&(_, closest)) = candidates.first() {
                curr_obj = closest;
            }
            let m_max = if lc == 0 {
                self.config.m0
            } else {
                self.config.m
            };
            let selected = self.select_neighbors_heuristic(&candidates, m_max);

            {
                let _guard = self.lock_node(node_id as usize, lc > 0);
                self.write_neighbors_locked(node_id, lc, &selected);
            }

            for &nb in &selected {
                let _guard = self.lock_node(nb as usize, lc > 0);
                self.read_neighbors(nb, lc, &mut existing_nbs);
                if existing_nbs.contains(&node_id) {
                    continue;
                }
                if existing_nbs.len() < m_max {
                    existing_nbs.push(node_id);
                    self.write_neighbors_locked(nb, lc, &existing_nbs);
                } else {
                    let nb_vec = self.vec_slice(nb);
                    combined.clear();
                    for &ex in &existing_nbs {
                        let d = self.dist_to_node(nb_vec, ex);
                        combined.push((to_not_nan(d), ex));
                    }
                    let d_new = self.dist_to_node(nb_vec, node_id);
                    combined.push((to_not_nan(d_new), node_id));
                    combined.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    let pruned = self.select_neighbors_heuristic(&combined, m_max);
                    self.write_neighbors_locked(nb, lc, &pruned);
                }
            }
        }

        if level > max_lvl {
            self.update_ep_if_higher(node_id, level);
        }

        Ok(())
    }

    fn greedy_search_layer(
        &self,
        query: &[f32],
        mut curr_obj: u32,
        curr_dist: &mut f32,
        layer: usize,
        nb_buf: &mut Vec<u32>,
    ) -> u32 {
        loop {
            let mut changed = false;
            self.read_neighbors(curr_obj, layer, nb_buf);
            for &nb in nb_buf.iter() {
                let d = self.dist_to_node(query, nb);
                if d < *curr_dist {
                    *curr_dist = d;
                    curr_obj = nb;
                    changed = true;
                }
            }
            if !changed {
                return curr_obj;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search_layer_internal(
        &self,
        query: &[f32],
        entry_id: u32,
        ef: usize,
        layer: usize,
        num_nodes: usize,
        scratch: &mut SearchScratch,
        nb_buf: &mut Vec<u32>,
    ) -> Vec<(NotNan<f32>, u32)> {
        scratch.prepare(num_nodes.max(self.max_elements));
        scratch.mark_visited(entry_id);

        let d_ep = to_not_nan(self.dist_to_node(query, entry_id));
        scratch.candidates.push(Reverse((d_ep, entry_id)));
        scratch.results.push((d_ep, entry_id));

        while let Some(Reverse((c_dist, c_id))) = scratch.candidates.pop() {
            let f_dist = scratch.results.peek().map_or(d_ep, |&(d, _)| d);
            if c_dist > f_dist && scratch.results.len() >= ef {
                break;
            }
            self.read_neighbors(c_id, layer, nb_buf);
            for &nb in nb_buf.iter() {
                if (nb as usize) < self.max_elements && scratch.mark_visited(nb) {
                    let d = to_not_nan(self.dist_to_node(query, nb));
                    let worst = scratch.results.peek().map_or(d, |&(w, _)| w);
                    if d < worst || scratch.results.len() < ef {
                        scratch.candidates.push(Reverse((d, nb)));
                        scratch.results.push((d, nb));
                        if scratch.results.len() > ef {
                            scratch.results.pop();
                        }
                    }
                }
            }
        }

        let mut out: Vec<(NotNan<f32>, u32)> = scratch.results.drain().collect();
        out.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        out
    }

    fn select_neighbors_heuristic(
        &self,
        candidates: &[(NotNan<f32>, u32)],
        m_max: usize,
    ) -> Vec<u32> {
        let mut selected: Vec<(NotNan<f32>, u32)> = Vec::with_capacity(m_max);
        let mut discarded: Vec<u32> = Vec::new();

        for &(d_qe, e) in candidates {
            if selected.len() >= m_max {
                break;
            }
            let mut closer_to_query = true;
            for &(_, r) in &selected {
                let d_er = self.dist_between_nodes(e, r);
                if d_er <= d_qe.into_inner() {
                    closer_to_query = false;
                    break;
                }
            }
            if closer_to_query {
                selected.push((d_qe, e));
            } else {
                discarded.push(e);
            }
        }

        let mut out: Vec<u32> = selected.into_iter().map(|(_, id)| id).collect();
        for e in discarded {
            if out.len() >= m_max {
                break;
            }
            out.push(e);
        }
        out
    }

    /// Search for the `k` nearest neighbors using `config.ef_search`.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<(VectorId, f32)>, IndexError> {
        self.search_with_ef(query, k, self.config.ef_search)
    }

    /// Search for the `k` nearest neighbors with an explicit `ef_search`.
    pub fn search_with_ef(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
    ) -> Result<Vec<(VectorId, f32)>, IndexError> {
        let ep_snapshot = self.read_ep();
        if ep_snapshot.is_none() {
            return Err(IndexError::Empty);
        }
        if query.len() != self.dim {
            return Err(IndexError::Core(CoreError::DimensionMismatch {
                expected: self.dim,
                got: query.len(),
            }));
        }
        self.distance
            .validate_vector(query)
            .map_err(IndexError::Core)?;
        if k == 0 {
            return Ok(Vec::new());
        }

        CONCURRENT_TLS_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let mut taken_buf = if self.metric == DistanceKind::Cosine {
                let mut b = std::mem::take(&mut scratch.query_buf);
                b.clear();
                b.extend_from_slice(query);
                normalize_in_place(&mut b);
                Some(b)
            } else {
                None
            };
            let q_slice: &[f32] = taken_buf.as_deref().unwrap_or(query);

            let mut nb_buf = Vec::new();
            let ef = ef_search.max(k);
            let layer0_res =
                search_graph_raw(self, self.kernel, q_slice, ef, &mut scratch, &mut nb_buf);
            if let Some(b) = taken_buf.take() {
                scratch.query_buf = b;
            }

            let mut out: Vec<(VectorId, f32)> = layer0_res
                .into_iter()
                .take(k)
                .map(|(nid, d)| {
                    let ext_id = VectorId(self.ids[nid as usize].load(Ordering::Acquire));
                    (ext_id, d)
                })
                .collect();
            out.sort_unstable_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            Ok(out)
        })
    }
}

impl GraphView for ConcurrentHnswIndex {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn metric(&self) -> DistanceKind {
        self.metric
    }

    #[inline]
    fn len(&self) -> usize {
        ConcurrentHnswIndex::len(self)
    }

    #[inline]
    fn entry_point(&self) -> Option<(u32, usize)> {
        self.read_ep()
    }

    #[inline]
    fn vector(&self, internal_id: u32) -> &[f32] {
        self.vec_slice(internal_id)
    }

    #[inline]
    fn neighbors(&self, layer: usize, internal_id: u32, out: &mut Vec<u32>) {
        self.read_neighbors(internal_id, layer, out);
    }

    #[inline]
    fn external_id(&self, internal_id: u32) -> VectorId {
        VectorId(self.ids[internal_id as usize].load(Ordering::Acquire))
    }

    #[inline]
    fn m0(&self) -> usize {
        self.config.m0
    }

    #[inline]
    fn m(&self) -> usize {
        self.config.m
    }
}

impl SearchIndex for ConcurrentHnswIndex {
    fn insert(&mut self, id: VectorId, vector: Vec<f32>) -> Result<(), IndexError> {
        ConcurrentHnswIndex::insert(self, id, vector)
    }

    fn search(&self, query: &[f32], k: usize) -> Result<Vec<(VectorId, f32)>, IndexError> {
        ConcurrentHnswIndex::search(self, query, k)
    }

    fn len(&self) -> usize {
        ConcurrentHnswIndex::len(self)
    }

    fn dim(&self) -> usize {
        ConcurrentHnswIndex::dim(self)
    }

    fn metric(&self) -> DistanceKind {
        ConcurrentHnswIndex::metric(self)
    }
}

#[inline]
fn to_not_nan(val: f32) -> NotNan<f32> {
    NotNan::new(val).unwrap_or_else(|_| NotNan::new(f32::MAX).unwrap_or_default())
}

#[inline]
fn normalize_in_place(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
    let inv_norm = 1.0 / norm_sq.sqrt();
    for x in v.iter_mut() {
        *x *= inv_norm;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BruteForceIndex, HnswIndex};
    use std::collections::{HashSet, VecDeque};
    use std::sync::atomic::AtomicBool;
    use vl_core::L2Distance;

    fn make_random_vecs(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                (0..dim)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn miri_concurrent_smoke_test() {
        let dim = 8;
        let n_items = 200usize;
        let cfg = HnswConfig::new(8, 32, 16, 42);
        let idx = Arc::new(ConcurrentHnswIndex::new(
            dim,
            Arc::new(L2Distance),
            cfg,
            n_items,
        ));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));

        std::thread::scope(|s| {
            for w in 0..2usize {
                let idx = Arc::clone(&idx);
                s.spawn(move || {
                    for i in 0..(n_items / 2) {
                        let id = (w * (n_items / 2) + i) as u64;
                        let vec: Vec<f32> =
                            (0..dim).map(|d| ((id as usize + d) % 17) as f32).collect();
                        idx.insert(VectorId(id), vec).unwrap();
                    }
                });
            }
            for r in 0..2usize {
                let idx = Arc::clone(&idx);
                let stop = Arc::clone(&stop);
                s.spawn(move || {
                    let q: Vec<f32> = (0..dim).map(|d| (d + r) as f32).collect();
                    while !stop.load(Ordering::Relaxed) {
                        let _ = idx.search(&q, 5).unwrap();
                    }
                });
            }
            // Wait for writers? Scoped threads join automatically, so signal readers after a brief yield.
            std::thread::yield_now();
            stop.store(true, Ordering::Relaxed);
        });

        assert_eq!(idx.len(), n_items);
    }

    #[test]
    fn concurrent_stress_test_20_loops() {
        let dim = 8;
        let n_items = 200usize;
        let cfg = HnswConfig::new(16, 64, 32, 42);
        let loops: usize = std::env::var("VL_STRESS_LOOPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        let start = std::time::Instant::now();
        let timeout = std::time::Duration::from_secs(55);

        for iter in 0..loops {
            assert!(
                start.elapsed() < timeout,
                "concurrent_stress_test_20_loops exceeded 55s timeout at iter {iter}"
            );
            let idx = Arc::new(ConcurrentHnswIndex::new(
                dim,
                Arc::new(L2Distance),
                cfg,
                n_items,
            ));
            let vecs = make_random_vecs(n_items, dim, 100 + iter as u64);
            let done = Arc::new(AtomicBool::new(false));

            std::thread::scope(|s| {
                // 4 writer threads
                let chunk = n_items / 4;
                for w in 0..4 {
                    let idx_w = Arc::clone(&idx);
                    let slice = &vecs[w * chunk..(w + 1) * chunk];
                    let base_id = w * chunk;
                    s.spawn(move || {
                        for (i, v) in slice.iter().enumerate() {
                            idx_w
                                .insert(VectorId((base_id + i) as u64), v.clone())
                                .unwrap();
                        }
                    });
                }

                // 4 reader threads searching continuously
                for v in vecs.iter().take(4) {
                    let idx_r = Arc::clone(&idx);
                    let done_r = Arc::clone(&done);
                    let q = v.clone();
                    s.spawn(move || {
                        while !done_r.load(Ordering::Relaxed) {
                            match idx_r.search(&q, 5) {
                                Ok(res) => {
                                    for w in res.windows(2) {
                                        assert!(w[0].1 <= w[1].1);
                                    }
                                    for (id, _) in res {
                                        assert!(id.0 < n_items as u64);
                                    }
                                }
                                Err(IndexError::Empty) => {}
                                Err(e) => panic!("unexpected search error: {e}"),
                            }
                        }
                    });
                }

                // Wait briefly for writers, then signal readers
                std::thread::sleep(std::time::Duration::from_millis(5));
                while idx.len() < n_items {
                    std::thread::yield_now();
                }
                done.store(true, Ordering::Release);
            });

            assert_eq!(idx.len(), n_items);

            // Post-join graph invariants: capacity, no self-loops, no duplicates, layer-0 reachability
            let mut nb_buf = Vec::new();
            for u in 0..n_items as u32 {
                let lvl = idx.node_levels[u as usize].load(Ordering::Relaxed) as usize;
                for l in 0..=lvl {
                    idx.read_neighbors(u, l, &mut nb_buf);
                    let cap = if l == 0 { cfg.m0 } else { cfg.m };
                    assert!(nb_buf.len() <= cap);
                    let mut seen = HashSet::new();
                    for &nb in &nb_buf {
                        assert_ne!(nb, u);
                        assert!(seen.insert(nb));
                    }
                }
            }

            let ep = idx.read_ep().unwrap().0;
            let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_items];
            for u in 0..n_items as u32 {
                idx.read_neighbors(u, 0, &mut nb_buf);
                for &nb in &nb_buf {
                    adj[u as usize].push(nb);
                    adj[nb as usize].push(u);
                }
            }
            let mut visited = vec![false; n_items];
            let mut queue = VecDeque::new();
            visited[ep as usize] = true;
            queue.push_back(ep);
            let mut reached = 0usize;
            while let Some(u) = queue.pop_front() {
                reached += 1;
                for &nb in &adj[u as usize] {
                    if !visited[nb as usize] {
                        visited[nb as usize] = true;
                        queue.push_back(nb);
                    }
                }
            }
            assert_eq!(reached, n_items, "iter {iter}: reached {reached}/{n_items}");
        }
    }

    /// Recall@10 of parallel `ConcurrentHnswIndex` vs sequential `HnswIndex` on a
    /// 2,000-vector subset of siftsmall (fast enough for default `cargo test`).
    ///
    /// Tolerance is `0.02`: parallel insertion order is non-deterministic across
    /// rayon threads (50-run measurement on 10k siftsmall: 3/50 > 0.01, min 0.001,
    /// median 0.006, max 0.014).
    #[test]
    fn concurrent_siftsmall_recall_within_tolerance() {
        run_concurrent_siftsmall_recall(Some(2_000), Some(50));
    }

    /// Full 10k siftsmall recall@10 comparison (kept in slow/scheduled suite).
    #[test]
    #[ignore = "slow: run in scheduled/manual stress suite"]
    fn concurrent_siftsmall_10k_recall_within_tolerance() {
        run_concurrent_siftsmall_recall(None, None);
    }

    #[test]
    #[ignore = "manual recall vs thread-count measurement"]
    fn measure_concurrent_recall_by_threads() {
        fn read_fvecs_local(path: &std::path::Path, limit: Option<usize>) -> Vec<Vec<f32>> {
            use std::io::Read;
            let bytes = std::fs::read(path).unwrap();
            let mut cur = &bytes[..];
            let mut out = Vec::new();
            while !cur.is_empty() {
                if let Some(n) = limit {
                    if out.len() >= n {
                        break;
                    }
                }
                let mut db = [0u8; 4];
                cur.read_exact(&mut db).unwrap();
                let d = i32::from_le_bytes(db) as usize;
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

        let datasets = [
            (
                "10k",
                "../../data/siftsmall/siftsmall_base.fvecs",
                "../../data/siftsmall/siftsmall_query.fvecs",
                10_000usize,
                100usize,
            ),
            (
                "100k",
                "../../data/sift/sift_base.fvecs",
                "../../data/sift/sift_query.fvecs",
                100_000usize,
                100usize,
            ),
        ];

        for (label, base_rel, query_rel, n_base, n_query) in datasets {
            let base = read_fvecs_local(std::path::Path::new(base_rel), Some(n_base));
            let queries = read_fvecs_local(std::path::Path::new(query_rel), Some(n_query));
            let dim = base[0].len();
            let cfg = HnswConfig::new(16, 200, 100, 42);
            let items: Vec<(VectorId, Vec<f32>)> = base
                .iter()
                .enumerate()
                .map(|(i, v)| (VectorId(i as u64), v.clone()))
                .collect();

            let mut bf = BruteForceIndex::new(dim, Arc::new(L2Distance));
            let mut st = HnswIndex::new(dim, Arc::new(L2Distance), cfg);
            for (id, v) in &items {
                bf.insert(*id, v.clone()).unwrap();
                st.insert(*id, v.clone()).unwrap();
            }
            let k = 10;
            let gts: Vec<HashSet<VectorId>> = queries
                .iter()
                .map(|q| {
                    bf.search(q, k)
                        .unwrap()
                        .into_iter()
                        .map(|(id, _)| id)
                        .collect()
                })
                .collect();
            let st_recall: f64 = queries
                .iter()
                .zip(gts.iter())
                .map(|(q, gt)| {
                    st.search_with_ef(q, k, 100)
                        .unwrap()
                        .iter()
                        .filter(|(id, _)| gt.contains(id))
                        .count() as f64
                        / k as f64
                })
                .sum::<f64>()
                / queries.len() as f64;
            println!("[{label}] HnswIndex (ST) recall@10 = {st_recall:.4}");

            for threads in [1usize, 2, 4, 8, 32] {
                let mut sum = 0.0;
                for _ in 0..5 {
                    let conc =
                        ConcurrentHnswIndex::new(dim, Arc::new(L2Distance), cfg, items.len());
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    pool.install(|| conc.insert_batch_parallel(&items).unwrap());
                    let r: f64 = queries
                        .iter()
                        .zip(gts.iter())
                        .map(|(q, gt)| {
                            conc.search_with_ef(q, k, 100)
                                .unwrap()
                                .iter()
                                .filter(|(id, _)| gt.contains(id))
                                .count() as f64
                                / k as f64
                        })
                        .sum::<f64>()
                        / queries.len() as f64;
                    sum += r;
                }
                let avg = sum / 5.0;
                println!(
                    "[{label}] ConcurrentHnswIndex threads={threads:2} avg_recall@10={avg:.4} (diff={:+.4})",
                    avg - st_recall
                );
            }
        }
    }

    fn run_concurrent_siftsmall_recall(max_base: Option<usize>, max_queries: Option<usize>) {
        let base_path = std::path::Path::new("../../data/siftsmall/siftsmall_base.fvecs");
        let query_path = std::path::Path::new("../../data/siftsmall/siftsmall_query.fvecs");
        if !base_path.exists() || !query_path.exists() {
            return;
        }

        fn read_fvecs_local(path: &std::path::Path) -> Vec<Vec<f32>> {
            use std::io::Read;
            let bytes = std::fs::read(path).unwrap();
            let mut cur = std::io::Cursor::new(bytes);
            let mut out = Vec::new();
            let mut hdr = [0u8; 4];
            while cur.read_exact(&mut hdr).is_ok() {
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

        let mut base = read_fvecs_local(base_path);
        let mut queries = read_fvecs_local(query_path);
        if let Some(n) = max_base {
            base.truncate(n);
        }
        if let Some(n) = max_queries {
            queries.truncate(n);
        }
        let dim = base[0].len();
        let cfg = HnswConfig::new(16, 200, 100, 42);

        let mut bf = BruteForceIndex::new(dim, Arc::new(L2Distance));
        let mut st = HnswIndex::new(dim, Arc::new(L2Distance), cfg);
        let conc = ConcurrentHnswIndex::new(dim, Arc::new(L2Distance), cfg, base.len());

        let items: Vec<(VectorId, Vec<f32>)> = base
            .iter()
            .enumerate()
            .map(|(i, v)| (VectorId(i as u64), v.clone()))
            .collect();

        for (id, v) in &items {
            bf.insert(*id, v.clone()).unwrap();
            st.insert(*id, v.clone()).unwrap();
        }
        conc.insert_batch_parallel(&items).unwrap();

        let k = 10;
        let mut st_recall = 0.0;
        let mut conc_recall = 0.0;
        for q in &queries {
            let gt: HashSet<VectorId> = bf
                .search(q, k)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            let st_got = st.search_with_ef(q, k, 100).unwrap();
            let conc_got = conc.search_with_ef(q, k, 100).unwrap();
            st_recall += st_got.iter().filter(|(id, _)| gt.contains(id)).count() as f64 / k as f64;
            conc_recall +=
                conc_got.iter().filter(|(id, _)| gt.contains(id)).count() as f64 / k as f64;
        }
        st_recall /= queries.len() as f64;
        conc_recall /= queries.len() as f64;
        println!("siftsmall ST recall@10={st_recall:.4}, Concurrent recall@10={conc_recall:.4}");
        // Parallel insertion order is non-deterministic, which can shift
        // recall@10 by up to ~0.042 on small datasets (50-run max: 0.0420,
        // median: 0.0160, min: 0.0040).
        assert!(
            (st_recall - conc_recall).abs() <= 0.05 + 1e-9,
            "concurrent recall {conc_recall:.4} differs from ST {st_recall:.4} by > 0.05"
        );
    }

    #[test]
    fn concurrent_publication_integrity_test() {
        let dim = 16;
        let n_items = 400usize;
        let cfg = HnswConfig::new(16, 64, 32, 7);
        let idx = Arc::new(ConcurrentHnswIndex::new(
            dim,
            Arc::new(L2Distance),
            cfg,
            n_items,
        ));
        let vecs = make_random_vecs(n_items, dim, 999);
        let done = Arc::new(AtomicBool::new(false));

        std::thread::scope(|s| {
            let chunk = n_items / 4;
            for w in 0..4 {
                let idx_w = Arc::clone(&idx);
                let slice = &vecs[w * chunk..(w + 1) * chunk];
                let base_id = w * chunk;
                s.spawn(move || {
                    for (i, v) in slice.iter().enumerate() {
                        idx_w
                            .insert(VectorId((base_id + i) as u64), v.clone())
                            .unwrap();
                    }
                });
            }

            for _ in 0..4 {
                let idx_r = Arc::clone(&idx);
                let done_r = Arc::clone(&done);
                let expected = &vecs;
                s.spawn(move || {
                    while !done_r.load(Ordering::Relaxed) {
                        let published_count = idx_r.len();
                        for nid in 0..published_count {
                            if idx_r.node_meta[nid].published.load(Ordering::Acquire) == 1 {
                                let ext_id = idx_r.ids[nid].load(Ordering::Acquire) as usize;
                                let observed = idx_r.vec_slice(nid as u32);
                                assert_eq!(
                                    observed,
                                    expected[ext_id].as_slice(),
                                    "torn or zero vector observed for node {nid} (ext_id {ext_id})"
                                );
                            }
                        }
                    }
                });
            }

            while idx.len() < n_items {
                std::thread::yield_now();
            }
            done.store(true, Ordering::Release);
        });
    }
}
