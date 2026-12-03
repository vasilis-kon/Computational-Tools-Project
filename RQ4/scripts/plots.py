"""Plot helpers for RQ4/RQ4_analysis.ipynb (forest plot of P(recommended > organic), annotated heatmap)."""

import numpy as np

FAMILY_COL = {"no clustering": "#264653", "artist IDs": "#6c757d", "sound pseudo-genres (hard)": "#2a9d8f",
              "sound pseudo-genres (soft)": "#e9c46a", "listening pseudo-genres (hard)": "#e76f51", "sound groups (Louvain)": "#8e44ad"}


def forest(res, sample_name, ax, fontsize=6.5):
    """One row per (family, definition, measure): bootstrap interval of P (line), P (dot), range over runs (ticks)."""
    d = res[res["sample"] == sample_name].reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    for yi, r_ in zip(y, d.itertuples()):
        c = FAMILY_COL.get(r_.family, "k"); ax.plot([r_.lo, r_.hi], [yi, yi], color=c, lw=2); ax.plot(r_.P, yi, "o", color=c, ms=5)
        ax.plot([r_.P_min, r_.P_max], [yi, yi], "|", color="k", ms=5, lw=0)
    ax.axvline(0.5, color="k", lw=1)
    ax.set_yticks(y); ax.set_yticklabels([f"{r_.family}: {r_.definition}, {r_.measure}" for r_ in d.itertuples()], fontsize=fontsize)
    ax.set(title=sample_name, xlabel="P(recommended > organic) per user: right of 0.5 = recommended broader, left = narrower")


def annotated_heatmap(ax, M, xlabels, ylabels, fmt="{:.2f}", cmap="viridis"):
    """imshow of a 2-d array with the value written in every cell."""
    M = np.asarray(M); im = ax.imshow(M, cmap=cmap, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8, color="w" if v < M.mean() else "k")
    ax.set_xticks(range(len(xlabels))); ax.set_xticklabels(xlabels); ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels)
    return im
