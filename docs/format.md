# VectorLite On-Disk Format Specification

**Version:** 2 (Segment) / 1 (WAL, Manifest)  
**Last updated:** Phase 4 (Amended)

All multi-byte integers are **little-endian**. Big-endian targets are rejected at compile time (`compile_error!`). All CRC values use **CRC-32/ISO-HDLC** (`crc32fast`). Every typed section in a segment is **8-byte aligned** (`vectors` is **32-byte aligned** for SIMD).

---

## 1 · Collection Directory Layout

```
<collection-dir>/
  LOCK                 — advisory exclusive lock file (held via std::fs::File::try_lock)
  manifest             — current manifest (JSON + CRC32)
  manifest.tmp         — in-progress manifest (deleted on open if leftover)
  wal-<gen>.log        — write-ahead log for ActiveState generation <gen>
  segment-<id>.seg     — immutable sealed segments (mmap'd read-only)
  segment-<id>.seg.tmp — in-progress segment write (deleted on open if leftover)
```

---

## 2 · Manifest Format

The manifest is a UTF-8 JSON file. Atomic update: write to `manifest.tmp`, `fsync`, then `rename("manifest.tmp", "manifest")`. On Unix, `fsync` the directory fd after rename. **`rename` is the sole commit point.**

```json
{
  "version": 1,
  "generation": 42,
  "wal_generation": 43,
  "dim": 128,
  "metric": "L2",
  "segments": [
    {
      "id": 1,
      "filename": "segment-1.seg",
      "max_seq": 9999,
      "count": 65536
    }
  ],
  "crc32": 3141592653
}
```

- `wal_generation`: the oldest WAL generation **not** covered by `segments`. On `open()`, all `wal-<gen>.log` files with `gen >= wal_generation` are replayed in ascending `gen` order, and older WAL files are deleted.
- `crc32`: CRC32 of the canonical JSON payload (all fields except `crc32`).
- **Recovery rule:** On `open()`, delete `manifest.tmp` if it exists. Read `manifest`; if missing, initialize empty manifest (`wal_generation = 1`). If present and invalid JSON or `crc32` mismatch, return `StorageError::ManifestCorrupt`.

---

## 3 · WAL File Format (`wal-<gen>.log`)

### 3.1 File Header (24 bytes)

| Offset | Size | Field | Value |
|--------|------|-------|-------|
| 0 | 4 | `magic` | `b"VLWA"` = `0x41574C56` |
| 4 | 2 | `version` | `1u16` |
| 6 | 1 | `metric` | `0`=L2, `1`=Cosine, `2`=InnerProduct |
| 7 | 1 | `_reserved` | `0` |
| 8 | 4 | `dim` | `u32`, vector dimensionality |
| 12 | 8 | `start_seq` | `u64`, starting global sequence number for this WAL |
| 20 | 4 | `header_crc` | CRC32 of bytes 0..20 |

### 3.2 Record Format (variable length)

| Offset | Size | Field | Notes |
|--------|------|-------|-------|
| 0 | 4 | `payload_len` | `u32`: byte count of `[seq .. data_end]` (`20 + dim * 4` for Upsert, `20` for Delete) |
| 4 | 8 | `seq` | `u64`: global monotone sequence number |
| 12 | 1 | `kind` | `0x01`=Upsert, `0x02`=Delete |
| 13 | 3 | `_reserved` | `0` |
| 16 | 8 | `ext_id` | `u64`: external `VectorId` |
| 24 | `payload_len - 20` | `data` | `f32[dim]` for Upsert (`dim * 4` bytes); empty for Delete |
| — | 4 | `record_crc` | CRC32 of bytes `[payload_len .. data_end]` (covers `payload_len` + payload) |

**Bounds & Torn-tail rule:**
1. Before allocating for `data`, check `payload_len` against remaining file bytes (`remaining >= 4 + payload_len + 4`). If insufficient, treat as torn tail if at EOF, or `CorruptWal` if bytes follow.
2. If `record_crc` does not match:
   - If this is the **last** record in the file (no valid record follows), treat as a torn tail, truncate the WAL at this offset, and stop.
   - If valid data follows, return `StorageError::CorruptWal` unless `repair: true` is set.

---

## 4 · Segment File Format (`segment-<id>.seg`, Version 2)

Every typed section is **8-byte aligned** (`vectors` is **32-byte aligned**). Padding bytes between sections are zeroed.

### 4.1 Section 0 — File Header (144 bytes)

| Offset | Size | Field | Notes |
|--------|------|-------|-------|
| 0 | 4 | `magic` | `b"VLSG"` = `0x47534C56` |
| 4 | 2 | `version` | `2u16` |
| 6 | 1 | `metric` | `0`=L2, `1`=Cosine, `2`=IP |
| 7 | 1 | `_reserved` | `0` |
| 8 | 4 | `dim` | `u32` |
| 12 | 4 | `count` | `u32`, number of internal nodes |
| 16 | 4 | `m` | `u32`, HNSW M parameter |
| 20 | 4 | `m0` | `u32`, HNSW M0 (= 2×M) |
| 24 | 8 | `max_seq` | `u64`, highest WAL seq covered by this segment |
| 32 | 8 | `off_vectors` | `u64`, 32-byte aligned |
| 40 | 8 | `off_ids` | `u64`, 8-byte aligned |
| 48 | 8 | `off_levels` | `u64`, 8-byte aligned |
| 56 | 8 | `off_l0_nb` | `u64`, 8-byte aligned |
| 64 | 8 | `off_upper_nb` | `u64`, 8-byte aligned |
| 72 | 8 | `off_entry` | `u64`, 8-byte aligned |
| 80 | 8 | `tombstone_len` | `u64`, number of tombstoned VectorIds (0 if none) |
| 88 | 8 | `off_tombstone` | `u64`, 8-byte aligned (0 if `tombstone_len == 0`) |
| 96 | 8 | `off_alive` | `u64`, 8-byte aligned (per-node alive bitmap) |
| 104 | 8 | `off_id_index` | `u64`, 8-byte aligned (sorted `(VectorId, u32)` pairs) |
| 112 | 4 | `entry_node` | `u32`, internal node id of HNSW entry point |
| 116 | 4 | `entry_level` | `u32`, max layer of entry point |
| 120 | 20 | `_reserved` | `0u8 × 20` |
| 140 | 4 | `header_crc` | CRC32 of bytes 0..140 |

### 4.2 Sections 1–9 & Footer

- **Section 1 — Vectors:** `f32[count * dim]` (32-byte aligned) + 4B `section_crc`.
- **Section 2 — IDs:** `u64[count]` (8-byte aligned) + 4B `section_crc`.
- **Section 3 — Node Levels:** `u8[count]` (8-byte aligned) + 4B `section_crc`.
- **Section 4 — Layer-0 Neighbors:** `count × (m0 + 1) × 4` bytes (8-byte aligned) + 4B `section_crc`.
- **Section 5 — Upper-Layer Neighbors:** `u64[count]` offset table + variable `[count_u32][nb_0..nb_{m-1}]` (8-byte aligned) + 4B `section_crc`.
- **Section 6 — Entry Point:** `[entry_node: u32][entry_level: u32]` (8-byte aligned) + 4B `section_crc`.
- **Section 7 — Tombstones (optional):** `u64[tombstone_len]` sorted ascending (8-byte aligned) + 4B `section_crc`.
- **Section 8 — Alive Bitmap:** `u64[(count + 63) / 64]` bitset (8-byte aligned) + 4B `section_crc`. Bit `i` is `1` iff internal node `i` is the latest live version of its `VectorId` in this segment.
- **Section 9 — ID Index:** `u64[count]` (`VectorId`s, sorted ascending) followed by `u32[count]` (internal node IDs, padded to 8B) + 4B `section_crc`. Enables `O(log N)` `get(id)` and newest-wins checks. Multiple entries with the same `VectorId` may appear if the ID was upserted multiple times in the same memtable; **invariant:** `id_index` is sorted ascending by `VectorId`, and each `VectorId` has at most one node with its `alive` bit set.
- **Footer (8 bytes):** `[footer_crc: u32][magic_tail: u32]` where `footer_crc` is CRC32 of all `section_crc` values concatenated.

> [!WARNING]
> `VerifyMode::Headers` verifies only `header_crc` and `footer_crc` (which checks the `section_crc` values, not the vector payload bytes themselves). It **cannot** detect bit rot in vector payloads. Use `VerifyMode::Full` (or `vl-cli verify`) for full payload integrity verification.
