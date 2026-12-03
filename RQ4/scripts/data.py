"""Reading Yambda-50M and small array utilities, shared by all sections of RQ4/RQ4_analysis.ipynb.

The code is taken from the former RQ4 notebooks and scripts/rq4_tools.py; only the reading of the events is
done once for the whole notebook (it used to be repeated in five notebooks).
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from streams import stream_labels


def read_listens(data_dir, real_pct, stream_mode, warmup_days):
    """All listens of Yambda-50M with stream labels, then real listens only.

    Returns a dict with, for every real listen (>= real_pct played), sorted by user, then time:
      uid, item, ts (int32); lab: stream under the shared rule (1 organic, 0 recommended, -1 excluded);
      lab_nw: the same rule without the warm-up; org: the raw is_organic flag of the listen (the old per-listen rule).
    and, over ALL listen events of any length: listen_count (listens per item id) and n_listen_events.
    The stream rule needs listens of any length (warm-up), which is why it is applied before the filter.
    """
    tbl = pq.read_table(data_dir / "flat/50m/multi_event.parquet",
                        columns=["uid", "item_id", "timestamp", "is_organic", "played_ratio_pct"],
                        filters=[("event_type", "=", "listen")])
    U_, I_, T_ = tbl["uid"].to_numpy(), tbl["item_id"].to_numpy(), tbl["timestamp"].to_numpy()
    O_, R_ = tbl["is_organic"].to_numpy().astype(np.int8), tbl["played_ratio_pct"].to_numpy(); del tbl
    if not np.all((U_[1:] > U_[:-1]) | ((U_[1:] == U_[:-1]) & (T_[1:] >= T_[:-1]))):     # the file is sorted by user, then time; sort only if not
        order = np.lexsort((T_, U_)); U_, I_, T_, O_, R_ = U_[order], I_[order], T_[order], O_[order], R_[order]; del order
    listen_count = np.bincount(I_)
    UIDX_ = np.r_[0, np.cumsum(U_[1:] != U_[:-1])].astype(np.int32)                      # compact user index 0..n-1
    LAB = stream_labels(UIDX_, I_, O_, R_, T_, real_pct, stream_mode, warmup_days)
    LAB_NW = stream_labels(UIDX_, I_, O_, R_, T_, real_pct, stream_mode, 0); del UIDX_
    real = R_ >= real_pct
    out = dict(uid=U_[real].astype(np.int32), item=I_[real].astype(np.int32), ts=T_[real].astype(np.int32),
               lab=LAB[real], lab_nw=LAB_NW[real], org=O_[real], listen_count=listen_count, n_listen_events=len(I_))
    return out


def item_map(path, col, L):
    """item_id -> first artist / album id (-1 if unknown), as an array of length L."""
    mp = pd.read_parquet(path).drop_duplicates("item_id"); arr = np.full(L, -1, dtype=np.int64)
    ids = mp["item_id"].to_numpy(); ok = ids < L; arr[ids[ok]] = mp[col].to_numpy()[ok]
    return arr


def rank_in_sorted_groups(g):
    """Position of every element inside its run of equal values (g must be sorted / grouped)."""
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    return np.arange(len(g)) - np.repeat(start, np.diff(np.r_[start, len(g)]))


def rank_in_group(g):
    """Position of every element among the elements with the same value of g, in original order (g need not be sorted)."""
    order = np.argsort(g, kind="stable"); gs = g[order]
    start = np.r_[0, np.flatnonzero(gs[1:] != gs[:-1]) + 1]
    rank = np.empty(len(g), dtype=np.int64); rank[order] = np.arange(len(gs)) - np.repeat(start, np.diff(np.r_[start, len(gs)]))
    return rank


def session_ids(uid, ts, gap_s):
    """Session id per listen: a new session starts with a new user or after a gap longer than gap_s seconds."""
    new_sess = np.r_[True, uid[1:] != uid[:-1]] | np.r_[True, (ts[1:].astype(np.int64) - ts[:-1]) > gap_s]
    return np.cumsum(new_sess).astype(np.int64) - 1


def session_tokens(sid, item, cap):
    """Sessions as token lists: each track once per session in order of first play, at most `cap` tracks,
    sessions with at least 2 tracks. Returns (tokens, compact session index per token)."""
    item = item.astype(np.int64)
    _, first = np.unique(sid * (int(item.max()) + 1) + item, return_index=True); first.sort()
    s_, it_ = sid[first], item[first]
    keep = rank_in_sorted_groups(s_) < cap; s_, it_ = s_[keep], it_[keep]
    _, inv, cnt = np.unique(s_, return_inverse=True, return_counts=True)
    ok = (cnt >= 2)[inv]
    return it_[ok], np.unique(inv[ok], return_inverse=True)[1]


def cut_to_budget(tok, sess, budget, rng):
    """Random whole sessions until `budget` tokens are reached. Returns (tokens, session index, session start offsets)."""
    n_s = sess.max() + 1; lens = np.bincount(sess, minlength=n_s); shuffled = rng.permutation(n_s)
    chosen = np.sort(shuffled[np.cumsum(lens[shuffled]) <= budget]); m = np.isin(sess, chosen)
    tok, sess = tok[m], np.unique(sess[m], return_inverse=True)[1]
    starts = np.r_[0, np.flatnonzero(sess[1:] != sess[:-1]) + 1, len(tok)]
    return tok, sess, starts
