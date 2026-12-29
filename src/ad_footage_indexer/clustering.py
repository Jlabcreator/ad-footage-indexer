"""Hybrid perceptual-hash + multimodal embedding retake clustering & best-take selection."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from ad_footage_indexer.config import ClusteringConfig
from ad_footage_indexer.schemas import LocalCVMetrics, LocalMediaMeta, VLMAnnotation


@dataclass
class ClusterAssignment:
    asset_id: str
    cluster_id: str
    cluster_size: int
    is_cluster_best: bool


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _phash_int(hex_str: str) -> int | None:
    if not hex_str:
        return None
    try:
        return int(hex_str, 16)
    except ValueError:
        return None


def _take_rank_key(
    media: LocalMediaMeta,
    cv: LocalCVMetrics,
    ann: VLMAnnotation,
) -> tuple[Any, ...]:
    """Higher tuple = better representative take within a duplicate/retake cluster."""
    return (
        0 if ann.is_reject else 1,
        ann.usable_score,
        ann.hook_score,
        round(cv.sharpness_score, 2),
        -round(cv.shake_score, 2),
        media.width * media.height,
    )


def cluster_retakes(
    items: list[tuple[str, LocalMediaMeta, LocalCVMetrics, VLMAnnotation, list[float] | None]],
    cfg: ClusteringConfig,
) -> dict[str, ClusterAssignment]:
    """Cluster near-duplicate retakes using pHash Hamming distance + Gemini Embedding 2 cosine similarity.

    Returns a mapping of asset_id -> ClusterAssignment.
    """
    n = len(items)
    if n == 0:
        return {}

    uf = _UnionFind(n)
    categories = [ann.category for _, _, _, ann, _ in items]

    # Group indices by category (or all together) to avoid cross-product false merges and accelerate O(N^2)
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, cat in enumerate(categories):
        key = cat if cfg.require_same_category else "__all__"
        groups[key].append(idx)

    # Signal 1: Perceptual hash Hamming distance within each group
    phashes = [_phash_int(cv.phash_hex) for _, _, cv, _, _ in items]
    max_hamming = cfg.phash_max_distance
    if max_hamming >= 0:
        for idxs in groups.values():
            valid = [(i, phashes[i]) for i in idxs if phashes[i] is not None]
            m = len(valid)
            for a_pos in range(m):
                ia, ha = valid[a_pos]
                assert ha is not None
                for b_pos in range(a_pos + 1, m):
                    ib, hb = valid[b_pos]
                    assert hb is not None
                    if (ha ^ hb).bit_count() <= max_hamming:
                        uf.union(ia, ib)

    # Signal 2: Chunked cosine similarity on L2-normalized Gemini Embedding 2 vectors
    sim_threshold = cfg.embedding_similarity_threshold
    for idxs in groups.values():
        vec_indices: list[int] = []
        vec_list: list[np.ndarray] = []
        expected_dim: int | None = None
        for i in idxs:
            vec = items[i][4]
            if vec:
                arr = np.asarray(vec, dtype=np.float32)
                if expected_dim is None:
                    expected_dim = arr.shape[0]
                if arr.shape[0] == expected_dim:
                    norm = float(np.linalg.norm(arr))
                    if norm > 1e-8:
                        vec_indices.append(i)
                        vec_list.append(arr / norm)

        m = len(vec_list)
        if m < 2:
            continue
        mat = np.vstack(vec_list)  # (m, D), L2-normalized
        chunk = 512
        for start in range(0, m, chunk):
            end = min(m, start + chunk)
            sims = mat[start:end] @ mat.T  # (chunk, m)
            rows_hit, cols_hit = np.where(sims >= sim_threshold)
            for r_local, c_global in zip(rows_hit.tolist(), cols_hit.tolist()):
                r_global = start + r_local
                if c_global > r_global:
                    uf.union(vec_indices[r_global], vec_indices[c_global])

    # Collect connected components
    comp_map: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_map[uf.find(i)].append(i)

    # Sort clusters largest-first, then by smallest asset_id for deterministic IDs
    ordered_comps = sorted(
        comp_map.values(),
        key=lambda members: (-len(members), min(items[m][0] for m in members)),
    )

    assignments: dict[str, ClusterAssignment] = {}
    for c_num, members in enumerate(ordered_comps, start=1):
        cluster_id = f"clu_{c_num:05d}"
        best_idx = max(
            members,
            key=lambda i: _take_rank_key(items[i][1], items[i][2], items[i][3]),
        )
        c_size = len(members)
        for i in members:
            aid = items[i][0]
            assignments[aid] = ClusterAssignment(
                asset_id=aid,
                cluster_id=cluster_id,
                cluster_size=c_size,
                is_cluster_best=(i == best_idx),
            )

    return assignments


def select_l1_phash_pre_dedup(
    items: list[tuple[str, str, LocalMediaMeta, LocalCVMetrics]],
    max_distance: int = 4,
    max_duration_diff_sec: float = 2.5,
) -> dict[str, str]:
    """Offline L1.5 conservative pHash pre-dedup before cloud upload.

    Items are (asset_id, local_rel_path, media, cv).
    Only merges near-identical burst retakes inside the exact same parent folder,
    with identical media_type & orientation, pHash Hamming distance <= max_distance,
    and (for videos) duration difference <= max_duration_diff_sec.

    Returns a mapping {skipped_asset_id: representative_asset_id}.
    """
    n = len(items)
    if n < 2 or max_distance < 0:
        return {}

    uf = _UnionFind(n)
    groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    phashes: list[int | None] = []
    for idx, (_aid, rel_path, media, cv) in enumerate(items):
        phashes.append(_phash_int(cv.phash_hex))
        norm_rel = rel_path.replace("\\", "/")
        parent = norm_rel.rsplit("/", 1)[0] if "/" in norm_rel else ""
        groups[(parent, media.media_type, media.orientation)].append(idx)

    for idxs in groups.values():
        valid = [i for i in idxs if phashes[i] is not None]
        m = len(valid)
        if m < 2:
            continue
        for a_pos in range(m):
            ia = valid[a_pos]
            ha = phashes[ia]
            assert ha is not None
            ma = items[ia][2]
            for b_pos in range(a_pos + 1, m):
                ib = valid[b_pos]
                hb = phashes[ib]
                assert hb is not None
                if (ha ^ hb).bit_count() > max_distance:
                    continue
                mb = items[ib][2]
                if ma.media_type == "video" and abs(ma.duration_sec - mb.duration_sec) > max_duration_diff_sec:
                    continue
                uf.union(ia, ib)

    comp_map: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_map[uf.find(i)].append(i)

    def _l1_rep_key(i: int) -> tuple[Any, ...]:
        aid, _rel, media, cv = items[i]
        return (
            0 if cv.is_black_or_blank else 1,
            round(cv.sharpness_score, 2),
            -round(cv.shake_score, 2),
            media.width * media.height,
            aid,
        )

    skipped_to_rep: dict[str, str] = {}
    for members in comp_map.values():
        if len(members) < 2:
            continue
        best_idx = max(members, key=_l1_rep_key)
        rep_id = items[best_idx][0]
        for i in members:
            if i != best_idx:
                skipped_to_rep[items[i][0]] = rep_id
    return skipped_to_rep
