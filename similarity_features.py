"""Sequence-similarity features: what do this peptide's closest relatives do?

The dataset is strongly homologous, roughly half of the test peptides have a
training peptide within 10% edit distance, because the sequences come in
mutational series (GLLKRIKVLL / GLLKRIKFLL / GLLKRIKWLL ...).

Copying the nearest neighbour's label outright scores R^2 below zero, because a
single substitution can move the activity by an order of magnitude. What the
neighbourhood *does* carry is rank information (Spearman ~0.52 on log labels),
so the neighbourhood is summarised here as features and the downstream model is
left to decide how much to trust them.

These are target-derived features, so they leak unless the neighbour pool is
restricted to the current training fold. `SimilarityTargetEncoder` enforces
that: `fit` takes the training rows, and `transform` takes a similarity block
measured against exactly those rows, with `exclude_self` set for training rows.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from rapidfuzz import process as rf_process
from rapidfuzz.distance import Levenshtein

AA = "ACDEFGHIKLMNPQRSTVWY"


# --------------------------------------------------------------------------- #
# Similarity measures
# --------------------------------------------------------------------------- #

def edit_similarity(queries: Sequence[str], references: Sequence[str],
                    workers: int = -1) -> np.ndarray:
    """1 - normalised Levenshtein distance, as a (n_query, n_ref) matrix."""
    return rf_process.cdist(
        list(queries), list(references),
        scorer=Levenshtein.normalized_similarity,
        workers=workers, dtype=np.float32)


def kmer_matrix(seqs: Sequence[str], k: int = 2) -> np.ndarray:
    """L2-normalised k-mer count vectors (dense; 400 columns for k=2)."""
    index = {}
    for i, kmer in enumerate(_all_kmers(k)):
        index[kmer] = i
    out = np.zeros((len(seqs), len(index)), dtype=np.float32)
    for row, seq in enumerate(seqs):
        for pos in range(len(seq) - k + 1):
            j = index.get(seq[pos:pos + k])
            if j is not None:
                out[row, j] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


def _all_kmers(k: int) -> List[str]:
    kmers = [""]
    for _ in range(k):
        kmers = [p + a for p in kmers for a in AA]
    return kmers


def kmer_similarity(queries: Sequence[str], references: Sequence[str],
                    k: int = 2) -> np.ndarray:
    """Cosine similarity over k-mer counts, an alignment-free second view."""
    return kmer_matrix(queries, k) @ kmer_matrix(references, k).T


# --------------------------------------------------------------------------- #
# Neighbourhood target encoding
# --------------------------------------------------------------------------- #

class SimilarityTargetEncoder:
    """Summarises the labels of a peptide's most similar training peptides.

    Labels are averaged in log10 space because the target spans four orders of
    magnitude and behaves multiplicatively (it is a serial-dilution readout).
    Neighbour weights are sim**power, so the weighting sharpens as `power` grows.
    """

    def __init__(self, ks: Tuple[int, ...] = (1, 3, 5, 10, 25),
                 powers: Tuple[float, ...] = (4.0, 16.0),
                 thresholds: Tuple[float, ...] = (0.7, 0.8, 0.9),
                 prefix: str = "nn"):
        self.ks = ks
        self.powers = powers
        self.thresholds = thresholds
        self.prefix = prefix
        self.y_log_: np.ndarray | None = None
        self.global_mean_: float = 0.0

    def fit(self, y: np.ndarray) -> "SimilarityTargetEncoder":
        """`y` are the raw labels of the reference (training-fold) rows."""
        self.y_log_ = np.log10(np.asarray(y, dtype=float))
        self.global_mean_ = float(self.y_log_.mean())
        return self

    @property
    def feature_names(self) -> List[str]:
        names = [f"{self.prefix}_sim_top1"]
        names += [f"{self.prefix}_sim_top{k}_mean" for k in self.ks if k > 1]
        for p in self.powers:
            for k in self.ks:
                names.append(f"{self.prefix}_wlab_k{k}_p{int(p)}")
        names += [f"{self.prefix}_wstd_k{k}" for k in (5, 10) if k in self.ks]
        names += [f"{self.prefix}_lab_min_k5", f"{self.prefix}_lab_max_k5",
                  f"{self.prefix}_lab_range_k5"]
        names += [f"{self.prefix}_count_ge_{t}" for t in self.thresholds]
        names += [f"{self.prefix}_wlab_all", f"{self.prefix}_sim_mean_all"]
        return names

    def transform(self, sim: np.ndarray, exclude_self: bool = False
                  ) -> np.ndarray:
        """`sim` is (n_query, n_reference) against the rows passed to `fit`.

        Set `exclude_self=True` when the queries *are* the reference rows, so a
        peptide never sees its own label. The diagonal is then masked out.
        """
        if self.y_log_ is None:
            raise RuntimeError("fit() must be called before transform()")
        sim = np.asarray(sim, dtype=np.float64).copy()
        if exclude_self:
            n = min(sim.shape)
            sim[np.arange(n), np.arange(n)] = -np.inf

        y_log = self.y_log_
        max_k = max(self.ks)
        # Partial sort: indices of the max_k most similar references per row.
        top_idx = np.argpartition(-sim, kth=min(max_k, sim.shape[1] - 1),
                                  axis=1)[:, :max_k]
        rows = np.arange(sim.shape[0])[:, None]
        top_sim = sim[rows, top_idx]
        order = np.argsort(-top_sim, axis=1)
        top_sim = np.take_along_axis(top_sim, order, axis=1)
        top_idx = np.take_along_axis(top_idx, order, axis=1)
        top_lab = y_log[top_idx]

        cols: List[np.ndarray] = [top_sim[:, 0]]
        for k in self.ks:
            if k > 1:
                cols.append(top_sim[:, :k].mean(axis=1))

        for p in self.powers:
            for k in self.ks:
                w = np.clip(top_sim[:, :k], 0.0, None) ** p
                wsum = w.sum(axis=1)
                wsum[wsum == 0] = 1e-12
                val = (w * top_lab[:, :k]).sum(axis=1) / wsum
                val = np.where(wsum <= 1e-11, self.global_mean_, val)
                cols.append(val)

        for k in (5, 10):
            if k in self.ks:
                cols.append(top_lab[:, :k].std(axis=1))

        cols.append(top_lab[:, :5].min(axis=1))
        cols.append(top_lab[:, :5].max(axis=1))
        cols.append(top_lab[:, :5].max(axis=1) - top_lab[:, :5].min(axis=1))

        finite = np.where(np.isfinite(sim), sim, -np.inf)
        for t in self.thresholds:
            cols.append((finite >= t).sum(axis=1).astype(float))

        # Whole-pool weighted average: a smooth prior that degrades gracefully
        # when the peptide has no close relatives at all.
        w_all = np.where(np.isfinite(sim), np.clip(sim, 0.0, None), 0.0) ** 16.0
        wsum = w_all.sum(axis=1)
        safe = np.where(wsum == 0, 1e-12, wsum)
        wlab_all = (w_all * y_log[None, :]).sum(axis=1) / safe
        cols.append(np.where(wsum == 0, self.global_mean_, wlab_all))
        cols.append(np.where(np.isfinite(sim), sim, 0.0).mean(axis=1))

        return np.column_stack(cols)


def build_similarity_blocks(all_seqs: Sequence[str]) -> Dict[str, np.ndarray]:
    """Full square similarity matrices for every sequence (train + test).

    Computed once up front; folds then slice out the blocks they are allowed
    to use. Two complementary views are returned:
      edit  -- normalised Levenshtein, sensitive to position and length
      kmer2, dipeptide cosine, insensitive to indels and reordering
    """
    seqs = list(all_seqs)
    return {
        "edit": edit_similarity(seqs, seqs),
        "kmer2": kmer_similarity(seqs, seqs, k=2),
    }
