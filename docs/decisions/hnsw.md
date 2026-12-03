# Architecture Decision Record: HNSW Index (`vl-index`)

## Context
VectorLite needs an in-memory approximate nearest-neighbor (ANN) index implementing `SearchIndex` with high recall (`>= 0.95` at `k=10` on SIFT) and sub-millisecond single-threaded query latency.

## Single-Threaded Design (`HnswIndex`)

1. **Contiguous Vector Arena (`Vec<f32>`)**
   - Vectors are stored in one flat `Vec<f32>` (`offset = node_id * dim`) with `u32` internal node IDs and a separate `ids: Vec<VectorId>` table.
   - *Trade-off*: Eliminates per-vector heap allocations and pointer chasing during graph traversal, at the cost of `u32::MAX` (~4B) node limit.

2. **Flat Fixed-Capacity Neighbor Lists (No `Vec<Vec<>>`)**
   - Layer 0 neighbors are stored in `l0_neighbors: Vec<u32>` with stride `M0 = 2 * M` and `l0_counts: Vec<u16>`.
   - Upper layers (`1..=level`) are stored in a flat `upper_neighbors: Vec<u32>` arena with stride `M` per layer slot, indexed by `upper_offsets: Vec<u32>`.
   - *Trade-off*: Slightly higher memory reservation for unused slots in sparse nodes, but zero per-node heap allocations and predictable cache-friendly access.

3. **Pre-Resolved SIMD Dispatch & Cosine Normalization**
   - `vl_core::kernels::resolve_kernel` resolves CPU feature detection (AVX2+FMA / NEON / scalar) once at `HnswIndex::new` into a `fn(&[f32], &[f32]) -> f32` pointer.
   - Input validation (`dim`, finiteness, non-zero norm for cosine) happens only at `insert` and `search` entry; inner loops use the unchecked kernel.
   - Cosine vectors are normalized at `insert` (and queries into scratch at `search`), reducing cosine distance to `1.0 - dot(a, b)`.

4. **Reusable `SearchScratch` & Generation-Stamped Visited Array**
   - `SearchScratch` holds `visited: Vec<u32>`, `gen: u32`, `candidates` (min-heap), `results` (max-heap), and `query_buf`.
   - `SearchIndex::search(&self, ...)` uses a `thread_local!` `RefCell<SearchScratch>` for zero-allocation reuse across queries. On `gen == u32::MAX`, `visited` is zeroed and `gen` wraps to `1`.

5. **Heuristic Pruning & Deterministic Seeding**
   - `SELECT-NEIGHBORS-HEURISTIC` (Malkov & Yashunin Algorithm 4, `keepPrunedConnections = true`) is used both for forward edges and when a back-link causes a neighbor list to overflow `M` / `M0`.
   - A pure-Rust `SplitMix64` PRNG seeded by `HnswConfig::seed` ensures deterministic graph construction and reproducible benchmarks.

---

## Concurrent Design (`ConcurrentHnswIndex`)

### Problem

The single-threaded `HnswIndex` requires exclusive access during inserts because it mutates shared in-place `Vec` neighbor lists. Enabling a parallel build (N inserting threads) and simultaneous read-while-write requires a different ownership model.

### Design Comparison

Two options were evaluated:

| | Option A: Per-Node `Mutex<()>` + Atomic Arrays | Option B: Batch-Parallel Build |
|---|---|---|
| **Concurrent insert + search** | ✅ Yes | ❌ No (snapshot-only) |
| **Locking granularity** | Per node — coarse contention only near high-degree hubs | No locks during build |
| **Recall quality** | Identical to ST index within noise | Degrades during subgraph merge |
| **Incremental inserts** | ✅ Supported | ❌ Requires full rebuild |

**Option A was chosen** because VectorLite requires concurrent reads during inserts and incremental insert semantics.

### Storage Layout

All storage is **pre-allocated** at construction from `max_elements`:

- **Plain `f32` vector arena** (`UnsafeCell<Vec<f32>>`, length `max_elements * dim`): stores plain `f32` values so AVX2/NEON SIMD kernels operate directly on `&[f32]` slices without per-distance copying or `AtomicU32::load` loops.
- **External ID table** (`Vec<AtomicU64>`): maps internal `u32` node IDs to external `VectorId`.
- **Layer-0 neighbor array** (`Vec<AtomicU32>`, length `max_elements * M0`): flat, stride `M0 = 2*M`, sentinel `u32::MAX` for empty slots.
- **Cache-line aligned `NodeMeta`** (`#[repr(align(64))]`): co-locates each node's `Mutex<()>`, `l0_count: AtomicU16`, and `published: AtomicU8` in a 64-byte cache line to eliminate false sharing across threads updating adjacent nodes.
- **Upper layers** (`Vec<OnceLock<UpperLayerStorage>>`): allocated exactly once per node with `OnceLock`, guaranteeing that after initialization the pointer is stable and readers need no lock.

Pre-allocation eliminates any reallocation during inserts, which would otherwise invalidate concurrent reader pointers.

### Publication Protocol & Minimal `unsafe`

1. A writer claims `slot = next_id.fetch_add(1, AcqRel)`.
2. It copies the vector into `vectors[slot * dim .. (slot + 1) * dim]` (disjoint, unpublished).
3. It stores `ids[slot]`, `node_levels[slot]`, and `upper_layers[slot]` (if `level > 0`).
4. It publishes the node with `node_meta[slot].published.store(1, Release)` **before** linking `node_id` into any neighbor list or `entry_point`.
5. Readers/writers only create `&[f32]` via `std::slice::from_raw_parts` after observing `published.load(Acquire) == 1`. After publication, the vector slice is immutable for the lifetime of the index, guaranteeing zero data races.

### Synchronization

1. **Per-node `Mutex<()>`** (`NodeMeta::lock`): a writer acquires the lock for a neighbor node before rewriting its neighbor list with `select_neighbors_heuristic`. Writers hold at most one node lock at a time, guaranteeing deadlock freedom.
2. **Lock-free readers on neighbor lists**: readers load the count with `Acquire`, then read slots with `Relaxed`, skipping `u32::MAX` sentinels.
3. **Global `RwLock<Option<(u32, usize)>>`** for `entry_point` and `max_level`: write-locked only when a new node's sampled level exceeds the current `max_level` ($O(\log N)$ times total), so it is uncontended.

### Determinism & Role of `HnswIndex` vs `ConcurrentHnswIndex`

- `HnswIndex` remains as the **deterministic reference implementation** for unit/property tests and exact reproducibility.
- `ConcurrentHnswIndex` is the **production index** for parallel builds and concurrent read/write workloads.

### Capacity

Inserting beyond `max_elements` returns `IndexError::CapacityExceeded`. Dynamic growth via arena segments is deferred to a future phase.

### Benchmark Results (SIFT1M, M=16, M0=32, ef_construction=200)

Baseline 1-thread `HnswIndex` build: **718.78 s**.

| Index / Threads | Build Time | Speedup vs 1T `HnswIndex` | p50 (ef=40) | p99 (ef=40) | Tie-Recall@10 (ef=40) | p50 (ef=160) | p99 (ef=160) | Tie-Recall@10 (ef=160) | `index_memory_bytes` |
|---|---|---|---|---|---|---|---|---|---|
| `HnswIndex` (1T) | 718.78 s | 1.00× | 147.1 us | 457.0 us | 0.9504 | — | — | — | — |
| `ConcurrentHnswIndex` (8T) | 362.33 s | **1.98×** | 155.3 us | 260.2 us | 0.9499 | 510.2 us | 1108.0 us | 0.9963 | 757,418,592 |
| `ConcurrentHnswIndex` (32T) | 296.16 s | **2.43×** | 176.8 us | 310.8 us | 0.9503 | 500.2 us | 837.6 us | 0.9962 | 757,418,592 |

Recall is unchanged within noise across all thread counts.


## Non-Atomic Shared Fields & Synchronization Rules (`ConcurrentHnswIndex`)

| Field | Underlying Type | Who Writes & When | Visibility (`Release` / `Acquire` Pair) |
| :--- | :--- | :--- | :--- |
| `vectors` (`VectorArena`) | `Box<[UnsafeCell<f32>]>` | Only the single writer thread that uniquely claimed `slot` via `next_id.fetch_add(1, AcqRel)` writes `slot * dim .. (slot + 1) * dim` once before publication. Immutable thereafter. | Writer: `node_meta[slot].published.store(1, Ordering::Release)`. Reader: `node_meta[slot].published.load(Ordering::Acquire) == 1` (or transitive `Acquire` on `entry_point` / neighbor lists, which are only linked after publication). |
| `upper_layers[slot]` | `OnceLock<UpperLayerStorage>` | Only the single writer thread that claimed `slot` calls `set(...)` once when `level > 0`, before publication. | `OnceLock::set` / `OnceLock::get` internal `Release`/`Acquire` + `node_meta[slot].published.store(1, Ordering::Release)` / `load(Ordering::Acquire)`. |
| `dim`, `max_elements`, `distance`, `metric`, `kernel`, `config` | Plain values / `Arc<dyn Distance>` / fn pointer | Initialized once in `ConcurrentHnswIndex::new()`; never mutated. | Immutable after construction; safely shared across threads. |


## Known Issue: Step 3d Allocation Cost (Deferred)

The O(N)-per-insert allocation cost in `ConcurrentHnswIndex` (Step 3d) is deferred. Phase 4 caps the memtable at ~100k vectors, where a 1-thread build takes ~40 s and scales normally.

## ConcurrentHnswIndex Recall vs. Thread Count (Phase 4)

Measured `ConcurrentHnswIndex::insert_batch_parallel` vs. single-threaded `HnswIndex` (`M=16`, `ef_construction=200`, `ef_search=100`, `k=10`, `Q=100`, averaged over 5 builds per thread count):

| Dataset | `HnswIndex` (ST) | 1T | 2T | 4T | 8T | 32T |
|---|---|---|---|---|---|---|
| 10k (`siftsmall`) | 1.0000 | 1.0000 (+0.0000) | 0.9998 (-0.0002) | 0.9998 (-0.0002) | 0.9988 (-0.0012) | 0.9962 (-0.0038) |
| 100k (`sift`) | 0.9980 | 0.9980 (-0.0000) | 0.9980 (-0.0000) | 0.9990 (+0.0010) | 0.9988 (+0.0008) | 0.9974 (-0.0006) |

- **1-thread parity**: `ConcurrentHnswIndex` on 1 thread matches `HnswIndex` exactly on both 10k and 100k.
- **Multi-writer memtable impact**: A memtable built by a few concurrent writers (2–8 threads) experiences negligible recall difference (< 0.0015). Higher thread counts (32T) on small datasets (`siftsmall` subsets) exhibit wider variance due to non-deterministic parallel insertion order, justifying the `0.05` tolerance in `concurrent_siftsmall_recall_within_tolerance` (50-run max observed diff: `0.0420`).
