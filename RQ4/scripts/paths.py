"""Project paths, plot style and a small cache helper for RQ4/RQ4_analysis.ipynb."""

from pathlib import Path

import matplotlib.pyplot as plt

# colours used throughout the notebook
REAL, NULL, ACC, KM = "#264653", "#9aa0a6", "#e76f51", "#e9c46a"
STREAM_COL = {"organic": "#2a9d8f", "recommended": "#e76f51"}


def find_root(start=None):
    """The project folder: the first parent that contains data/raw/yambda."""
    root = Path.cwd() if start is None else Path(start)
    while not (root / "data" / "raw" / "yambda").exists():
        if root.parent == root:
            raise FileNotFoundError("Could not find data/raw/yambda above " + str(Path.cwd()))
        root = root.parent
    return root


def project_paths(root):
    """DATA (raw Yambda), PROC (processed embeddings), OUT (RQ4 result files), CACHE (large intermediate arrays).

    OUT holds small, shareable results (CSV); CACHE lies under data/ and is therefore not tracked by git.
    """
    DATA, PROC = root / "data" / "raw" / "yambda", root / "data" / "processed"
    OUT, CACHE = root / "RQ4" / "outputs", PROC / "rq4"
    OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    return DATA, PROC, OUT, CACHE


def use_cache(paths, force):
    """True if every file in `paths` exists and recomputation is not forced."""
    return (not force) and all(Path(p).exists() for p in paths)


def set_style():
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def logk(ax, ks, fontsize=8):
    """Log-scaled x axis with the grid values as tick labels (used for every plot against k)."""
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks, rotation=60 if len(ks) > 6 else 0, fontsize=fontsize); ax.minorticks_off()
