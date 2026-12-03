# Project notes: do recommendations broaden or narrow listening? (Yambda)

Last updated: 2026-12-03. Hand-in: 4 December 2026.
**To continue in a new session: give Claude this file and say "continue from PROJECT_NOTES.md".**

## 1. Question and data
- Question: for the same users, is what the recommender plays (`is_organic = 0`) broader or narrower than what they choose themselves (`is_organic = 1`)?
- Data: Yambda (Yandex Music), Hugging Face `yandex/yambda`, fixed revision `dd6f3a19eef5866e346c3270e098baa641a44948`. All IDs are anonymous: no names, no genres.
  Content information only through artist/album ID mappings and 128-dim audio embeddings.
- Requirement from the course (as understood): use 2-3 course methods. Confirm the formal brief (report length, whether a distributed framework is required, which outside method).

## 2. Files in this project
| Path | What |
|---|---|
| `scripts/download_yambda.py` | downloads 50M events + artist/album mappings; `--embeddings` adds the 13.8 GB embeddings. Resumable, 30 s timeout, retries, progress. |
| `scripts/download_yambda_500m.py` | NEW: downloads `flat/500m/multi_event.parquet` (3.84 GB); `--check` only compares the size on the server. |
| `scripts/extract_embeddings_50m.py` | keeps the 848k tracks of Yambda-50M as float32 in `data/processed/emb50m_*.npy` |
| `scripts/profile_yambda.py` | day-one profile, writes `outputs/day1_profile.txt` |
| `scripts/peek_data.py` | prints the first rows of each file |
| `scripts/streams.py` | NEW: `stream_labels()`, the shared stream rule used by all notebooks and the profile (see section 3) |
| `notebooks/01_initial_analysis.ipynb` | first organic-vs-recommended comparison |
| `notebooks/02_broaden_or_narrow_three_methods.ipynb` | diversity, MinHash/LSH (own), A-Priori/PCY (own) |
| `notebooks/03_embeddings_sound_analysis.ipynb` | embeddings: audio spread, own spherical k-means pseudo-genres, session coherence, user similarity |
| `RQ4/RQ4_analysis.ipynb` | **NEW (2026-12-03): all of RQ4 in one notebook that runs end to end** (k-means, Louvain + 17 tests, comparison, co-listening graph, sound vs listening, main question under every genre definition, evidence ledger). `FULL_RUN = False` (default, about 15 min, 5 min with caches) skips only the selection sweeps; `True` runs them (about 80-90 min). See `RQ4/README.md` |
| `RQ4/scripts/` | helpers for the RQ4 notebook (paths, data loading, partition measures, main-question measures, plots, own copy of `streams.py`) and `test_louvain.py` (the 17 Louvain tests, run from the notebook) |
| `RQ4/outputs/` | RQ4 results: k-means pseudo-genres (k = 32), `louvain_groups.csv.gz`, all result CSVs. Listening-embedding caches are in `data/processed/rq4/` |
| `RQ4_kmeans/`, `RQ4_pipeline/` (incl. `99_louvain_sound_graph.ipynb`, formerly `notebooks/04`), `RQ4_extension/` | the ten former RQ4 notebooks, superseded by `RQ4/` but kept for reference; their numbers are those of the earlier runs |
| `scripts/louvain.py`, `scripts/rq4_tools.py` | Peter's Louvain as a module and helpers for the former RQ4_pipeline (not used by `RQ4/`) |
| `data/raw/yambda/` | raw files (50M events, mappings, embeddings) |
| `data/processed/` | extracted 50M embeddings |

Run everything from any folder with `python ...` (`uv` is not installed). Notebooks find the project root themselves. The RQ4 notebook needs `gensim` (>= 4.4) in addition to numpy, pandas, scipy, pyarrow, matplotlib, scikit-learn and networkx.

## 3. Findings on Yambda-50M (10,000 users, 46.5M listens, 301 days)
- `is_organic`: 1 = organic, 0 = recommended (dataset card). Behaviour supports it: 65% of first listens of a (user, track) come via recommendation, 77% of organic listens are repeats.
- Streams are balanced (51.7% organic) and mostly separate in time (only 12.9% of sessions contain both).
- Fair comparison rules used everywhere: real listens only (>= 50% played), distinct tracks (not raw plays), same users in both streams, equal-sized samples, equal basket-size distributions.
- **Stream rule (since 2026-11-16):** each (user, track) belongs to one stream only, the stream of its first real listen; tracks heard in the user's first 60 days are excluded (`STREAM_MODE`, `WARMUP_DAYS` in each notebook; `"listen"` restores the old per-listen rule). Excludes 59% of (user, track) pairs; default samples shrink from about 5,500 to about 3,500 users.
- Results (all associations, not causation):
  - **Artists: recommended is broader.** 78 vs 61 distinct artists per 100 tracks, 6.15 vs 5.38 bits entropy, for 78-83% of users. Same direction in 9 configurations (old rule: 78 vs 65).
  - **Sound: recommended is narrower.** Audio spread 0.680 vs 0.727; 14 vs 16 pseudo-genres (k=32); 8% vs 13% of tracks in genres the user never picks in the other stream. Same sign in 10 configurations incl. old rule and popularity controls (the top-20% control keeps only 185 users).
  - **Within a session, recommended is more varied** (coherence 0.418 vs 0.464).
  - **User similarity:** artist sets: users less alike in the recommended stream (mean Jaccard 0.0126 vs 0.0150, similar pairs about equal; under the old rule this was mixed). Audio centroids: less alike on average, but 78% of users have a closer "twin" there. Frequent itemsets: half as many frequent pairs in the recommended stream (458 vs 910) but with higher lift (median 9.1 vs 4.6).
  - Working interpretation (hypothesis): "broader in artists, narrower in sound".
- Own implementations, each validated: MinHash/LSH vs exact Jaccard (S-curve matches theory, recall 0.87-0.90 with 4% of pairs checked), A-Priori and PCY vs a naive counter (identical; PCY counts about 100x fewer candidates), spherical k-means vs scikit-learn (same mean cosine 0.683 vs 0.682, ARI about 0.7).
- Effect sizes are modest (+28% artists, -6% audio spread, about 2 genres of 16); the tiny p-values come from the sample size.
- `reports/*.html` still show the numbers of the old per-listen rule.
- **RQ4 (pseudo-genres real or a k-means artefact?)**, numbers from `RQ4/RQ4_analysis.ipynb` (run 2026-12-02/03, macOS; they supersede the RQ4_pipeline numbers):
  - k-means (k = 32): no elbow, silhouette about 0.2 (null 0.01), seed ARI 0.58-0.69, artist purity 0.75 vs 0.17 shuffled; k = 32 is a convenient point in a plateau of about 16-64. Labels identical to the old `RQ4_kmeans` export.
  - Louvain on a kNN graph of the audio embeddings (top 50k tracks, d = 30, k = 20, γ = 1): 26-28 groups, Q 0.85, seed ARI 0.77, artist purity 0.85 (k-means 0.79); all 17 tests pass. This run reproduces Peter's original macOS run exactly; the former Windows re-run in `RQ4_pipeline` gave seed ARI 0.80 (floating-point rounding). Other tracks get a group by a 20-neighbour vote (97.5-97.9% accurate on held-out graph tracks).
  - Louvain vs k-means: ARI 0.40-0.45 / NMI 0.61-0.63 (k-means self-agreement 0.62-0.69, Louvain 0.77); 8 one-to-one matches (26% of tracks); core tracks agree 73%, border tracks 38%.
  - Co-listening graph: Louvain groups Q 0.59 vs k-means 0.52 at the same number of groups, equal without same-artist/album links (0.38 vs 0.37); k-means keeps 66-78% of Q without those links (k = 8-64); sound groups capture 60-69% of the modularity of Louvain on the listening graph itself (Q 0.85, about 104 communities).
  - Sound vs listening: audio predicts 42% of the item2vec listening variance (40% for unseen artists); every group cohesive in listening space (k-means 0.20-0.32, Louvain 0.27); recommended stream more aligned with sound than organic for both partitions.
  - Main question with every genre definition incl. Louvain: recommended narrower in sound (37 of 38 sound/listening comparisons, P 0.34-0.48; Louvain P 0.41-0.44, as large as k-means or slightly larger), broader in artists (P 0.80). Grows with N (N = 100: all 38 narrower).
  - Answer: not an artefact of k-means, but regions of a continuous sound space; aggregate statements are robust, single pseudo-genres fragile.
  - Small open points from an independent review of `RQ4/` (not fixed yet): k-means labels are refitted every run although docs call them cached; `32` hard-coded in a few places instead of `K_CHOSEN`; discovery curves (7.5) now use the main sample instead of all embedded tracks; a few printed tables of the old extension notebooks dropped (data still in the CSVs); some "Reading" numbers off by 0.01.
  - Complete run with `FULL_RUN = True` and `FORCE_RECOMPUTE = True` on 2026-12-03: no errors; the k-means sweep reproduces the `RQ4_kmeans` numbers, the Louvain sweep again selects d = 30, k = 20, γ = 1, the second item2vec training gives the same R² (0.416 vs 0.416), and all directions in section 7 are unchanged. Close the lid only with Amphetamine's closed-display mode: macOS sleep pauses long runs.

## 4. Machine limits
15.2 GB RAM (only about 5.5 GB free with other apps open), 16 logical CPUs, about 93 GB free disk, Windows. Close heavy apps before big runs and keep one run under about 8 GB.

## 5. NEXT: scaling to Yambda-500M
Download first: `python scripts/download_yambda_500m.py` (then `--check` is not needed). Everything else (mappings, embeddings) is already local.

Why partitioning is needed: 466M listens would need an estimated 30 GB or more in memory (not measured). All our computations are per user or per session, so we split by user (partitions of about 2,500-10,000 users), compute small additive results per partition and merge (MapReduce/SON idea).

Phase 0: download; extract embeddings for the roughly 3M tracks of 500M; check whether the 50M users are a subset of the 500M users (if yes: the 500M pipeline must reproduce the 50M results for those users, an exact correctness test).
Phase 1: move heavy code from the notebooks into one shared module + scripts; read the parquet one user partition at a time; store per-partition results as Parquet; notebooks only plot.
Phase 2: per method
- Diversity / audio spread: per user; the popularity count (users per track) is additive, collect it in a first pass.
- Frequent itemsets: SON (local threshold, candidate union, one exact counting pass); matching basket sizes across streams needs a global count per size first.
- MinHash/LSH: dense all-pairs matrix is infeasible (about 3.5 billion entries for roughly 60,000 users, estimated, vs about 35 million now); LSH banding scales; compute the exact baseline in blocks to measure recall; likely a more selective (b, r) setting because candidates grow about 100x.
- k-means: fit on a sample, assign all tracks; fits in memory.
Phase 3: scaling experiments: 50M vs 500M, partition sizes, 1-4 workers; record wall time and peak memory per method. Hypotheses: counting methods about linear, exact Jaccard about quadratic, LSH in between.
Phase 4: check that conclusions hold at 500M (effect sizes and confidence intervals), plot scaling curves.

## 6. Open decisions
- Confirm formal requirements with the official brief (distributed framework? report length? outside method?).
- Which 2-3 methods are the formal course methods in the report (currently: MinHash/LSH, A-Priori/PCY, k-means).
- Which research question(s) are core vs stretch (the original summary suggested RQ6, drift over time, as stretch).
- Graph analysis (Louvain, Week 7) is done for RQ4 (`RQ4/`). Optional extras not done: ALS as outside method, drift over time.
- RQ4: decide whether to fix the review points listed in section 3 and whether to delete the superseded `RQ4_kmeans/`, `RQ4_pipeline/`, `RQ4_extension/` folders.
