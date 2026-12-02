# RQ3 pipeline: frequent track pairs and sound similarity

RQ3 in the code is RQ1 in the report. It asks whether tracks that are played together sound alike, and whether this differs between organic (self-chosen) and recommended listening.

| Notebook | What it does | Run time |
|---|---|---|
| `01_method_a_frequent_pairs` | Method A (Andrej): session baskets, then frequent track pairs with our own A-Priori and PCY at five support thresholds, checked against a naive count | ~2 min |
| `02_method_b_sound_neighbours` | Method B (Viktor): session coherence against shuffled sessions, nearest neighbours in sound space, and the sound similarity of method A's pairs. Also draws Figure 1 of the report | ~1 min |

Run 01 first, because part 3 of 02 reads the pairs file that 01 writes. Both notebooks need the Yambda-50M files from `scripts/download_yambda.py`, the embeddings from `scripts/extract_embeddings_50m.py` and about 8 GB of free memory.

The code for method A is in `rq3_method_a/`: `baskets.py` builds the baskets, `itemsets.py` has the naive count, A-Priori and PCY, and `run.py` runs the support sweep. Notebook 01 runs the two scripts and uses `itemsets.py` directly for a small example. Both notebooks use the stream rule in `scripts/streams.py`, like the other RQs.

## Settings

A listen is real if at least 50 % of the track was played. A track belongs to the stream of its first real listen, and tracks a user heard in their first 60 days are left out. A basket holds the distinct tracks of one user in one session and one stream, at most the first 15, and a new session starts after 30 minutes without listening. Each user has at most 100 baskets per stream, both streams have the same number of baskets of each size, and only tracks with an audio embedding are used. The main support threshold is 0.01 % (at least 26 baskets), a pair must be played by at least 5 users, and the seed is 42.

## Main results (Yambda-50M)

| | Organic | Recommended |
|---|---|---|
| Frequent pairs | 7,020 | 546 |
| Median lift of the frequent pairs | 295 | 16 |
| Session coherence, real sessions | 0.464 | 0.419 |
| Session coherence, shuffled sessions | 0.242 | 0.303 |
| Coherence excess over shuffled | 0.203 | 0.096 |
| Median cosine of the frequent pairs (random pairs about 0.12) | 0.75 | 0.71 |

A-Priori and PCY return exactly the pairs of the naive count, and at the main threshold PCY counts 37 (organic) and 335 (recommended) times fewer candidate pairs than A-Priori. In both streams, tracks played together sound more alike than the user's taste or chance would give. Recommended listening covers a smaller part of the sound space for each user but mixes more within a session. Organic listening has far more track combinations that come back in many sessions.

## Robustness

The appendix of the report repeats both notebooks with seed 7 and with the old per-listen stream rule (`listen`). To do the same, change `STREAM_MODE` and `SEED` at the top of both notebooks, and point `PAIRS_FILE` in section 7 of 02 to the matching file in `data/processed/`. Notebook 02 then overwrites its files in `outputs/`.

## Output files

01 writes `outputs/rq3_baskets_funnel_50m_discovery_embedded_seed42.csv` and `outputs/rq3_method_a_sweep_50m_discovery_embedded_seed42.csv`. 02 writes `outputs/rq3_method_b_*_50m.csv` and `outputs/rq3_figure1_coherence.pdf`. The baskets and the pairs file go to `data/processed/`, which is not on GitHub. The `*_all_seed42.csv` files in `outputs/` come from an earlier run without the embedding filter (`--tracks all`). The report uses the `embedded` files.
