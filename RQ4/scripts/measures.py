"""Measures of listening diversity and of cluster cohesion (from the former RQ4_extension/02-03 and RQ4_pipeline/03-04).

Conventions: a user sample is an int array `items` of shape (users, 2, n) holding item ids; axis 1 is
0 = recommended, 1 = organic; the n tracks are the user's first n distinct tracks of that stream in time order.
Every measure returns (organic, recommended) arrays over users; higher means broader.
"""

import warnings

import numpy as np
from scipy import stats

from data import rank_in_group


# ----------------------------------------------------------------------------- user samples
def build_sample(uid_idx, item, stream, n_users, in_universe, n_tracks):
    """First n_tracks distinct tracks per user and stream, for users with at least n_tracks in both streams.

    uid_idx, item, stream: one value per real listen (sorted by user, then time); stream: 1 organic, 0 recommended,
    -1 excluded. in_universe: boolean array over item ids. Returns (users, items of shape (U, 2, n_tracks)).
    """
    m = in_universe[item] & (stream >= 0)
    ui, it, og = uid_idx[m].astype(np.int64), item[m].astype(np.int64), stream[m].astype(np.int64)
    _, fi = np.unique((ui << 33) | (it << 1) | og, return_index=True); fi.sort()
    ui, it, og = ui[fi], it[fi], og[fi]
    g = ui * 2 + og; rk = rank_in_group(g)
    cnt = np.bincount(g, minlength=2 * n_users).reshape(n_users, 2); elig = (cnt >= n_tracks).all(axis=1)
    sel = (rk < n_tracks) & elig[ui]; gs, its = g[sel], it[sel]
    o = np.argsort(gs, kind="stable"); gs, its = gs[o], its[o]
    return gs[::n_tracks][::2] // 2, its.reshape(-1, 2, n_tracks)


# ----------------------------------------------------------------------------- diversity measures
def entropy_bits(p):
    return -(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0)).sum(-1)


def genre_counts(items, lab_item, K):
    """(users, 2, K) counts of each user's tracks per group; lab_item maps item id -> group 0..K-1."""
    U = items.shape[0]; G = lab_item[items].astype(np.int64)
    idx = (np.arange(U)[:, None, None] * 2 + np.arange(2)[None, :, None]) * K + G
    return np.bincount(idx.ravel(), minlength=U * 2 * K).reshape(U, 2, K)


def hard_measures(items, lab_item, K):
    """Distinct genres, genre entropy and novel-genre share (share of a stream's tracks in genres absent from the other stream)."""
    cnt = genre_counts(items, lab_item, K); n = items.shape[2]; ent = entropy_bits(cnt / n); dist = (cnt > 0).sum(-1)
    return {"distinct genres": (dist[:, 1], dist[:, 0]), "genre entropy (bits)": (ent[:, 1], ent[:, 0]),
            "novel-genre share": ((cnt[:, 1] * (cnt[:, 0] == 0)).sum(-1) / n, (cnt[:, 0] * (cnt[:, 1] == 0)).sum(-1) / n)}


def spread_measure(items, table, rowmap):
    """1 - mean pairwise cosine of a user's tracks; table holds unit vectors, rowmap maps item id -> row of table."""
    U, _, n = items.shape; rows = rowmap[items]; S = np.empty((U, 2, table.shape[1]), dtype=np.float32)
    for s0 in range(0, U, 400): S[s0:s0 + 400] = table[rows[s0:s0 + 400]].sum(axis=2)
    sp = 1 - ((S.astype(np.float64) ** 2).sum(-1) - n) / (n * (n - 1)); return sp[:, 1], sp[:, 0]


def artist_measure(items, art_of_item):
    """Number of distinct artists (an unknown artist counts as the track's own artist)."""
    A = np.sort(art_of_item[items], axis=2); d = 1 + (np.diff(A, axis=2) != 0).sum(axis=2); return d[:, 1], d[:, 0]


def soft_measure(items, Msoft, item_row):
    """Entropy of the user's average soft membership vector (Msoft: rows = embedding rows)."""
    U = items.shape[0]; out = np.empty((U, 2))
    for s0 in range(0, U, 500): out[s0:s0 + 500] = entropy_bits(Msoft[item_row[items[s0:s0 + 500]]].mean(axis=2))
    return out[:, 1], out[:, 0]


def n_distinct(L_):
    """Distinct labels per row."""
    A = np.sort(L_, axis=1); return 1 + (np.diff(A, axis=1) != 0).sum(axis=1)


def cum_distinct(items, lab, K):
    """(users, 2, n): distinct groups seen after 1, 2, ..., n tracks of each stream."""
    G = lab[items].astype(np.int64); U, _, n = G.shape; seen = np.zeros((U, 2, K), bool); out = np.empty((U, 2, n))
    for j in range(n): np.put_along_axis(seen, G[:, :, j:j + 1], True, axis=2); out[:, :, j] = seen.sum(-1)
    return out


# ----------------------------------------------------------------------------- summary statistic
def summarise(per_run, sample, family, definition, measure, rng, n_boot):
    """P(recommended > organic) per user (ties count half), averaged over runs, with a bootstrap interval over users.

    per_run: list of (organic, recommended) arrays over users, one per random start / seed.
    """
    z = np.mean([(r > o) + 0.5 * (r == o) for o, r in per_run], axis=0)
    boot = z[rng.integers(0, len(z), (n_boot, len(z)))].mean(axis=1)
    ps = [((r > o) + 0.5 * (r == o)).mean() for o, r in per_run]
    o0, r0 = per_run[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: pw = stats.wilcoxon(r0 - o0).pvalue
        except ValueError: pw = np.nan
    return dict(sample=sample, family=family, definition=definition, measure=measure, users=len(z),
                organic_median=np.mean([np.median(o) for o, _ in per_run]), recommended_median=np.mean([np.median(r) for _, r in per_run]),
                organic_mean=np.mean([o.mean() for o, _ in per_run]), recommended_mean=np.mean([r.mean() for _, r in per_run]),
                P=z.mean(), lo=np.quantile(boot, 0.025), hi=np.quantile(boot, 0.975), P_min=min(ps), P_max=max(ps), p_wilcoxon_first_run=pw)


def direction(df):
    """'narrower' / 'broader' / 'no clear difference' from the bootstrap interval of P."""
    return np.where(df.hi < 0.5, "narrower", np.where(df.lo > 0.5, "broader", "no clear difference"))


# ----------------------------------------------------------------------------- listening-space measures
def pair_cos(Yu, a, b, exclude, art, alb):
    """Cosines of the row pairs (a, b) of Yu, optionally without same-artist (and same-album) pairs."""
    ok = a != b
    if exclude in ("artist", "artist or album"): ok &= ~((art[a] == art[b]) & (art[a] >= 0))
    if exclude == "artist or album": ok &= ~((alb[a] == alb[b]) & (alb[a] >= 0))
    return np.einsum("ij,ij->i", Yu[a[ok]], Yu[b[ok]])


def cohesion(Yu, lab, rng, art, alb, exclude="none", n_pairs=6000):
    """Size-weighted mean over groups of (mean cosine of random pairs inside the group - mean cosine of random pairs).

    Returns (weighted lift, lift per group; NaN for groups without a valid pair)."""
    k = int(lab.max()) + 1; lift = np.full(k, np.nan)
    a, b = rng.integers(0, len(Yu), 300_000), rng.integers(0, len(Yu), 300_000); base = pair_cos(Yu, a, b, exclude, art, alb).mean()
    for c in range(k):
        idx = np.flatnonzero(lab == c)
        if len(idx) < 2: continue
        v = pair_cos(Yu, rng.choice(idx, n_pairs), rng.choice(idx, n_pairs), exclude, art, alb)
        if len(v): lift[c] = v.mean() - base
    share = np.bincount(lab, minlength=k) / len(lab); ok = ~np.isnan(lift)
    return float((lift[ok] * share[ok]).sum() / share[ok].sum()), lift


def eta2(score, lab):
    """Share of the variance of `score` that lies between the groups of `lab`."""
    mu = score.mean(); tot = ((score - mu) ** 2).sum()
    return sum(((lab == c).sum() * (score[lab == c].mean() - mu) ** 2) for c in np.unique(lab)) / tot
