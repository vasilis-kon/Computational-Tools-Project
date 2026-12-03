"""Comparing and scoring partitions (taken from scripts/rq4_tools.py and the former RQ4 notebooks).

The adjusted Rand index is part of the Louvain implementation in the notebook; this module holds the other
comparison measures, artist purity, modularity of a partition on a sparse graph, and the neighbour vote that
gives non-graph tracks a Louvain group.
"""

import numpy as np
import pandas as pd
from scipy import sparse


def contingency(a, b):
    """Contingency table of two labelings (rows: labels of a, columns: labels of b)."""
    _, a = np.unique(a, return_inverse=True); _, b = np.unique(b, return_inverse=True)
    t = np.zeros((a.max() + 1, b.max() + 1)); np.add.at(t, (a, b), 1)
    return t


def nmi(a, b):
    """Normalised mutual information (arithmetic mean normalisation, as scikit-learn's default)."""
    t = contingency(a, b); n = t.sum(); p = t / n
    pa, pb = p.sum(1), p.sum(0)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum(); hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return float(mi / ((ha + hb) / 2)) if ha + hb > 0 else 1.0


def pair_overlap(a, b):
    """Pair counting: P(same in b | same in a) and P(same in a | same in b).

    High first / low second means b splits a's groups less than a splits b's, i.e. b is coarser.
    """
    t = contingency(a, b); c2 = lambda x: x * (x - 1) / 2
    both = c2(t).sum(); same_a = c2(t.sum(1)).sum(); same_b = c2(t.sum(0)).sum()
    return float(both / same_a), float(both / same_b)


def effective_number(labels):
    """exp(entropy) of the cluster sizes: the number of equal-sized clusters with the same entropy."""
    _, labels = np.unique(labels, return_inverse=True)
    p = np.bincount(labels) / len(labels); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def need80(shares):
    """Number of groups needed to cover 80% of a group (shares sum to 1)."""
    s = np.sort(shares)[::-1]
    return int(np.searchsorted(np.cumsum(s), 0.8) + 1)


def artist_purity(labels, artist, min_tracks=5):
    """Mean over artists (with >= min_tracks tracks, artist >= 0) of the share of their tracks in their most common group.

    Returns (purity, number of artists)."""
    t = pd.DataFrame({"artist": artist, "group": labels})
    t = t[t["artist"] >= 0]
    size = t.groupby("artist").size(); t = t[t["artist"].isin(size[size >= min_tracks].index)]
    return float((t.groupby(["artist", "group"]).size().groupby("artist").max() / t.groupby("artist").size()).mean()), t["artist"].nunique()


def inside_expected(A, labels):
    """Share of edge weight inside groups and the share expected by chance (same degrees), on a symmetric sparse matrix.

    Modularity (gamma = 1) is the difference of the two.
    """
    _, lab = np.unique(labels, return_inverse=True); k = lab.max() + 1
    M = sparse.csr_matrix((np.ones(len(lab)), (np.arange(len(lab)), lab)), shape=(len(lab), k))
    B = (M.T @ A @ M).toarray(); tot = B.sum()
    return float(np.trace(B) / tot), float(((B.sum(1) / tot) ** 2).sum())


def modularity_sparse(A, labels):
    """Modularity (gamma = 1) of a partition on a symmetric sparse matrix."""
    ins, exp_ = inside_expected(A, labels)
    return ins - exp_


def knn_to_ref(Q, R, k, block=1000):
    """Exact k nearest rows of R (by dot product) for every row of Q, in blocks of rows of Q."""
    idx = np.empty((len(Q), k), dtype=np.int32); sim = np.empty((len(Q), k), dtype=np.float32)
    for s0 in range(0, len(Q), block):
        S = Q[s0:s0 + block] @ R.T
        c = np.argpartition(-S, k - 1, axis=1)[:, :k]
        idx[s0:s0 + block] = c; sim[s0:s0 + block] = np.take_along_axis(S, c, axis=1)
    return idx, sim


def vote(idx, sim, lab_ref, n_groups):
    """Group with the largest summed (clipped) similarity among the neighbours, and its share of the weight."""
    W = np.zeros((len(idx), n_groups), dtype=np.float32)
    np.add.at(W, (np.repeat(np.arange(len(idx)), idx.shape[1]), lab_ref[idx].ravel()), np.maximum(sim, 0).ravel())
    best = W.argmax(1)
    return best, W[np.arange(len(W)), best] / np.maximum(W.sum(1), 1e-12)
