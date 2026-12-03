# RQ4: are the pseudo-genres real structure or an artefact of k-means?

Everything for RQ4 is in one notebook, `RQ4_analysis.ipynb`, which runs from top to bottom. It replaces the ten notebooks in
`RQ4_kmeans/`, `RQ4_pipeline/` and `RQ4_extension/` (left in place for reference) and merges their overlapping parts.

| § | Content | Former notebook(s) |
|---|---|---|
| 1 | Data (read once) | — |
| 2 | Method A: spherical k-means, choice of k, null model, stability, artist purity, export | `RQ4_kmeans/RQ4_kmeans_k_selection` |
| 3 | Method B: own Louvain on a kNN graph of the audio embeddings, tests, d/k/γ sweep, extension to all tracks | `RQ4_pipeline/99`, `00` |
| 4 | k-means vs Louvain: agreement, splits and merges, criteria, borders | `RQ4_pipeline/01` |
| 5 | Both partitions in the co-listening graph, controls, Louvain on the listening graph | `RQ4_extension/01`, `RQ4_pipeline/02` |
| 6 | Sound vs listening: item2vec, CCA, cohesion, listening clusters, organic vs recommended | `RQ4_extension/02`, `RQ4_pipeline/03` |
| 7 | Main question under every genre definition, including Louvain groups | `RQ4_extension/03`, `RQ4_pipeline/04` |
| 8 | Evidence ledger and answer | — |

## Running
- Parameters are in the first code cell. `FULL_RUN = False` (default) skips only the selection sweeps (k grid and null model for
  k-means, d/k/γ sweep for Louvain, second item2vec training) and uses the values they select; `FULL_RUN = True` runs them too.
- Caches: k-means pseudo-genres and Louvain groups in `RQ4/outputs/`, listening embeddings in `data/processed/rq4/` (not tracked
  by git). They are reused on later runs; `FORCE_RECOMPUTE = True` ignores them.
- Prerequisites: `data/processed/emb50m_*.npy` (`scripts/extract_embeddings_50m.py`) and the raw Yambda-50M files in `data/raw/yambda/`.
  Packages: numpy, pandas, scipy, pyarrow, matplotlib, scikit-learn, networkx, gensim.

## Code layout
The graded methods are written out in the notebook: spherical k-means, Louvain (PCA, parallel analysis, exact kNN, modularity,
local moving, aggregation), the co-listening graph, item2vec training and CCA. Helpers are in `scripts/`:

| Module | Content |
|---|---|
| `paths.py` | project paths, plot style, cache check |
| `streams.py` | the shared stream rule (copy of `scripts/streams.py`) |
| `data.py` | reading the listens, item → artist/album maps, sessions |
| `partitions.py` | NMI, contingency tables, artist purity, modularity of a partition on a sparse graph, neighbour vote |
| `measures.py` | user samples and diversity measures for the main question, cohesion, η² |
| `plots.py` | forest plot, annotated heatmap |
| `test_louvain.py` | the 17 tests of the Louvain implementation, run from the notebook against the notebook's own functions |

## Outputs (`RQ4/outputs/`)
`kmeans_pseudogenres_k32.csv.gz`, `kmeans_centroids_k32.csv.gz`, `louvain_groups.csv.gz` (group per track and seed),
`compare_*.csv`, `listening_graph_*.csv`, `graph_check_results.csv`, `listening_space_*.csv`, `sound_vs_listening_shared_directions.csv`,
`genre_definitions_*.csv`, `main_question_discovery.csv`.
