//! Read-only graph view trait for sharing HNSW search across memtables and mmap segments.

use std::cmp::Reverse;

use ordered_float::NotNan;
use vl_core::kernels::DistanceKernelFn;
use vl_core::{DistanceKind, VectorId};

use crate::hnsw::SearchScratch;

/// Read-only view over an HNSW graph (memtable or immutable segment).
pub trait GraphView: Send + Sync {
    /// Vector dimensionality.
    fn dim(&self) -> usize;

    /// Distance metric.
    fn metric(&self) -> DistanceKind;

    /// Number of internal nodes in the graph.
    fn len(&self) -> usize;

    /// True if the graph has no nodes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return the entry point `(internal_node_id, max_level)` if the graph is non-empty.
    fn entry_point(&self) -> Option<(u32, usize)>;

    /// Return the vector slice for `internal_id`.
    fn vector(&self, internal_id: u32) -> &[f32];

    /// Populate `out` with the neighbor internal IDs of `internal_id` at `layer`.
    fn neighbors(&self, layer: usize, internal_id: u32, out: &mut Vec<u32>);

    /// Map an internal node ID to its external [`VectorId`].
    fn external_id(&self, internal_id: u32) -> VectorId;

    /// Layer-0 neighbor capacity (`M0 = 2 * M`). Used by the segment writer to
    /// store the correct row stride. Returns 0 if the graph is empty.
    fn m0(&self) -> usize {
        0
    }

    /// Upper-layer neighbor capacity (`M`). Returns 0 if the graph is empty.
    fn m(&self) -> usize {
        0
    }
}

#[inline]
fn to_not_nan(v: f32) -> NotNan<f32> {
    NotNan::new(v).unwrap_or_else(|_| NotNan::new(f32::MAX).expect("f32::MAX is not NaN"))
}

#[inline]
fn compute_dist(kernel: DistanceKernelFn, metric: DistanceKind, a: &[f32], b: &[f32]) -> f32 {
    let raw = kernel(a, b);
    if metric == DistanceKind::Cosine {
        (1.0 - raw).max(0.0)
    } else {
        raw
    }
}

/// Greedy search on a single upper layer (`ef = 1`) over any [`GraphView`].
#[inline]
pub fn greedy_search_layer<G: GraphView + ?Sized>(
    graph: &G,
    kernel: DistanceKernelFn,
    query: &[f32],
    mut curr_obj: u32,
    curr_dist: &mut f32,
    layer: usize,
    nb_buf: &mut Vec<u32>,
) -> u32 {
    let metric = graph.metric();
    loop {
        let mut changed = false;
        graph.neighbors(layer, curr_obj, nb_buf);
        for &nb in nb_buf.iter() {
            let d = compute_dist(kernel, metric, query, graph.vector(nb));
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

/// Beam search on `layer` (`SEARCH-LAYER`, Algorithm 2) over any [`GraphView`].
#[allow(clippy::too_many_arguments)]
pub fn search_layer<G: GraphView + ?Sized>(
    graph: &G,
    kernel: DistanceKernelFn,
    query: &[f32],
    entry_id: u32,
    ef: usize,
    layer: usize,
    max_nodes: usize,
    scratch: &mut SearchScratch,
    nb_buf: &mut Vec<u32>,
) -> Vec<(NotNan<f32>, u32)> {
    let metric = graph.metric();
    scratch.prepare(max_nodes);
    scratch.mark_visited(entry_id);

    let d_ep = to_not_nan(compute_dist(kernel, metric, query, graph.vector(entry_id)));
    scratch.candidates.push(Reverse((d_ep, entry_id)));
    scratch.results.push((d_ep, entry_id));

    while let Some(Reverse((c_dist, c_id))) = scratch.candidates.pop() {
        let f_dist = scratch.results.peek().map_or(d_ep, |&(d, _)| d);
        if c_dist > f_dist && scratch.results.len() >= ef {
            break;
        }
        graph.neighbors(layer, c_id, nb_buf);
        for &nb in nb_buf.iter() {
            if (nb as usize) < max_nodes && scratch.mark_visited(nb) {
                let d = to_not_nan(compute_dist(kernel, metric, query, graph.vector(nb)));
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

/// Full HNSW k-NN search over any [`GraphView`], returning `(internal_node_id, distance)`
/// sorted by ascending distance.
///
/// Assumes `query` is already validated (and normalized if `metric == Cosine`).
pub fn search_graph_raw<G: GraphView + ?Sized>(
    graph: &G,
    kernel: DistanceKernelFn,
    query: &[f32],
    ef_search: usize,
    scratch: &mut SearchScratch,
    nb_buf: &mut Vec<u32>,
) -> Vec<(u32, f32)> {
    let Some((mut curr_obj, max_lvl)) = graph.entry_point() else {
        return Vec::new();
    };
    let metric = graph.metric();
    let mut curr_dist = compute_dist(kernel, metric, query, graph.vector(curr_obj));
    for lc in (1..=max_lvl).rev() {
        curr_obj = greedy_search_layer(graph, kernel, query, curr_obj, &mut curr_dist, lc, nb_buf);
    }
    let layer0_res = search_layer(
        graph,
        kernel,
        query,
        curr_obj,
        ef_search.max(1),
        0,
        graph.len(),
        scratch,
        nb_buf,
    );
    layer0_res
        .into_iter()
        .map(|(d, nid)| (nid, d.into_inner()))
        .collect()
}
