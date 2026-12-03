"""Verification of the Louvain implementation in RQ4/RQ4_analysis.ipynb (Peter's 17 tests, unchanged).

The implementation lives in the notebook, so the tests are run from there:

    import test_louvain
    test_louvain.run_all(globals())

`run_all` copies the notebook's functions (Graph, louvain, modularity, ...) into this module and calls every
`test_*` function, so the tests check exactly the code in the notebook. networkx and scikit-learn are used only
here, as reference implementations ("oracles"), and are imported inside the tests.
"""

from __future__ import annotations   # type hints name the notebook's Graph, which is injected only at run time

import time

import numpy as np

# names of the notebook's implementation that the tests use
IMPLEMENTATION = ["Graph", "graph_from_edges", "build_knn_graph", "degrees", "total_weight", "connected_components",
                  "modularity", "insertion_gain", "local_moving", "relabel", "aggregate", "louvain", "preprocess", "fit_pca",
                  "l2_normalize", "knn_cosine", "cluster", "adjusted_rand_index"]


def random_graph(n: int, p: float, seed: int, self_loops: bool = True) -> Graph:
    """Random weighted graph (Erdos-Renyi with weights in (0, 1]), optionally with a few self-loops."""
    r = np.random.default_rng(seed)
    edges = [(i, j, float(r.uniform(0.1, 1.0))) for i in range(n) for j in range(i + 1, n) if r.random() < p]
    if self_loops:
        edges += [(i, i, float(r.uniform(0.1, 1.0))) for i in range(n) if r.random() < 0.2]
    return graph_from_edges(n, edges)


def to_networkx(g: Graph):
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(g.n))
    for i, nbrs in enumerate(g.adj):
        for j, w in nbrs.items():
            if j >= i:
                G.add_edge(i, j, weight=w)
    return G


def as_communities(labels: np.ndarray) -> list[set[int]]:
    return [set(np.flatnonzero(labels == c).tolist()) for c in np.unique(labels)]


def cliques(sizes: list[int], ring: bool) -> tuple[Graph, np.ndarray]:
    """Cliques with unit weights, joined by one edge each in a chain (or a ring). Returns graph and true labels."""
    edges, truth, start, firsts = [], [], 0, []
    for c, s in enumerate(sizes):
        members = list(range(start, start + s))
        edges += [(a, b, 1.0) for x, a in enumerate(members) for b in members[x + 1:]]
        truth += [c] * s
        firsts.append(start)
        start += s
    for c in range(len(sizes) - 1 + int(ring)):
        a = firsts[c] + 1
        b = firsts[(c + 1) % len(sizes)]
        edges.append((a, b, 1.0))
    return graph_from_edges(start, edges), np.array(truth)
def test_modularity_matches_networkx():
    import networkx as nx
    for seed in range(10):
        g = random_graph(30, 0.15, seed)
        labels = np.random.default_rng(seed).integers(0, 4, g.n)
        for gamma in (0.5, 1.0, 2.0):
            ref = nx.community.modularity(to_networkx(g), as_communities(labels), weight="weight", resolution=gamma)
            assert abs(modularity(g, labels, gamma) - ref) < 1e-12


def test_delta_q_matches_recomputation():
    for seed in range(20):
        r = np.random.default_rng(seed)
        g = random_graph(20, 0.25, seed)
        m, k = total_weight(g), degrees(g)
        labels = r.integers(0, 5, g.n)
        gamma = float(r.choice([0.5, 1.0, 2.0]))
        for _ in range(20):
            i, target = int(r.integers(g.n)), int(r.integers(5))
            own = labels[i]
            # bookkeeping exactly as in local_moving
            k_i_to = {}
            for j, w in g.adj[i].items():
                if j != i:
                    k_i_to[labels[j]] = k_i_to.get(labels[j], 0.0) + w
            sigma = {c: k[labels == c].sum() for c in range(5)}
            sigma[own] -= k[i]
            predicted = (insertion_gain(k_i_to.get(target, 0.0), sigma[target], k[i], m, gamma)
                         - insertion_gain(k_i_to.get(own, 0.0), sigma[own], k[i], m, gamma))
            after = labels.copy(); after[i] = target
            assert abs(predicted - (modularity(g, after, gamma) - modularity(g, labels, gamma))) < 1e-12


def test_aggregation_preserves_modularity():
    for seed in range(10):
        g = random_graph(40, 0.1, seed)
        labels = relabel(np.random.default_rng(seed).integers(0, 6, g.n))
        agg = aggregate(g, labels)
        assert abs(total_weight(agg) - total_weight(g)) < 1e-12
        assert np.allclose(degrees(agg), [degrees(g)[labels == c].sum() for c in range(agg.n)])
        for gamma in (0.5, 1.0, 2.0):
            assert abs(modularity(g, labels, gamma) - modularity(agg, np.arange(agg.n), gamma)) < 1e-12
def test_two_cliques_one_edge():
    g, truth = cliques([6, 6], ring=False)
    res = louvain(g, 1.0, seed=0)
    assert res.labels.max() + 1 == 2
    assert adjusted_rand_index(res.labels, truth) == 1.0


def test_ring_of_cliques():
    g, truth = cliques([5] * 8, ring=True)
    res = louvain(g, 1.0, seed=0)
    assert res.labels.max() + 1 == 8
    assert adjusted_rand_index(res.labels, truth) == 1.0


def test_isolated_node():
    import networkx as nx
    g, _ = cliques([5, 5], ring=False)
    g = Graph(g.adj + [dict()])                      # node 10 has no edges
    res = louvain(g, 1.0, seed=0)
    assert np.sum(res.labels == res.labels[10]) == 1
    ref = nx.community.modularity(to_networkx(g), as_communities(res.labels), weight="weight")
    assert abs(res.modularity - ref) < 1e-12


def test_disconnected_graph():
    g1, _ = cliques([4, 4], ring=False)
    g2 = random_graph(15, 0.3, seed=3, self_loops=False)
    g = Graph(g1.adj + [{j + g1.n: w for j, w in nbrs.items()} for nbrs in g2.adj])
    _, comp = connected_components(g)
    res = louvain(g, 1.0, seed=0)
    for c in np.unique(res.labels):
        assert len(np.unique(comp[res.labels == c])) == 1


def test_zero_weight_graph():
    g = Graph([dict() for _ in range(5)])
    res = louvain(g, 1.0, seed=0)
    assert res.modularity == 0.0 and np.array_equal(res.labels, np.arange(5))


def test_karate_club():
    import networkx as nx
    G = nx.karate_club_graph()                       # unweighted here: networkx also ships edge weights
    g = graph_from_edges(G.number_of_nodes(), [(a, b, 1.0) for a, b in G.edges()])
    ours = max(louvain(g, 1.0, seed=s).modularity for s in range(5))
    ref = max(nx.community.modularity(G, nx.community.louvain_communities(G, weight=None, seed=s), weight=None)
              for s in range(5))
    print(f"karate club: our Q = {ours:.4f}, networkx Q = {ref:.4f}")
    assert ours >= 0.41 and abs(ours - ref) < 0.01


def test_q_monotone():
    for seed in range(10):
        res = louvain(random_graph(60, 0.08, seed), 1.0, seed=seed)
        assert all(b >= a - 1e-12 for a, b in zip(res.q_trace, res.q_trace[1:]))
        assert abs(res.q_trace[-1] - res.modularity) < 1e-10


def test_same_seed_same_output():
    g = random_graph(80, 0.06, seed=1)
    assert np.array_equal(louvain(g, 1.0, seed=7).labels, louvain(g, 1.0, seed=7).labels)


def test_relabel_contiguous():
    out = relabel(np.array([7, 7, 3, 9, 3]))
    assert out.tolist() == [0, 0, 1, 2, 1]
def test_pca_matches_sklearn():
    from sklearn.decomposition import PCA
    X = np.random.default_rng(0).normal(size=(300, 12)) @ np.random.default_rng(1).normal(size=(12, 12))
    ours = fit_pca(X, 8)
    ref = PCA(n_components=8, svd_solver="full").fit_transform(X)
    assert np.allclose(np.abs(ours.scores), np.abs(ref), atol=1e-8)
    assert np.allclose(fit_pca(X, 5).scores, ours.scores[:, :5])          # nested


def test_knn_matches_exhaustive():
    from sklearn.neighbors import NearestNeighbors
    Zn = l2_normalize(np.random.default_rng(0).normal(size=(500, 10)))
    idx, sims = knn_cosine(Zn, 7, chunk_mb=1)                             # small chunks: several blocks
    S = Zn @ Zn.T; np.fill_diagonal(S, -np.inf)
    assert np.array_equal(idx, np.argsort(-S, axis=1, kind="stable")[:, :7])
    _, ref = NearestNeighbors(n_neighbors=8, metric="cosine").fit(Zn).kneighbors(Zn)
    assert all(set(a) == set(b[1:]) for a, b in zip(idx.tolist(), ref.tolist()))


def test_knn_graph_properties():
    Zn = l2_normalize(np.random.default_rng(2).normal(size=(300, 5)))
    idx, sims = knn_cosine(Zn, 10)
    g = build_knn_graph(idx, sims)
    for i, nbrs in enumerate(g.adj):
        assert i not in nbrs
        assert all(w > 0 and g.adj[j][i] == w for j, w in nbrs.items())
        assert len(nbrs) >= int((sims[i] > 0).sum())


def test_ari_matches_sklearn():
    from sklearn.metrics import adjusted_rand_score
    r = np.random.default_rng(0)
    for _ in range(20):
        a, b = r.integers(0, 5, 200), r.integers(0, 7, 200)
        b[:100] = a[:100]
        assert abs(adjusted_rand_index(a, b) - adjusted_rand_score(a, b)) < 1e-12


def test_pipeline_blobs():
    r = np.random.default_rng(0)
    centres = r.normal(size=(5, 20)) * 4
    truth = np.repeat(np.arange(5), 200)
    X = centres[truth] + r.normal(size=(1000, 20))
    Xp, _ = preprocess(X, l2=False)
    Z = fit_pca(Xp, 10).scores
    res = cluster(Z, d=10, k=15, resolution=1.0, seed=0)
    ari = adjusted_rand_index(res.labels, truth)
    print(f"blobs: {res.n_clusters} clusters, ARI = {ari:.3f}")
    assert ari > 0.9
    assert np.array_equal(res.labels, cluster(Z, 10, 15, 1.0, 0).labels)


def run_all(namespace):
    """Run every test against the implementation found in `namespace` (the notebook's globals()). Raises on failure."""
    missing = [n for n in IMPLEMENTATION if n not in namespace]
    if missing:
        raise NameError(f"the notebook does not define {missing}")
    globals().update({n: namespace[n] for n in IMPLEMENTATION})
    tests = [f for name, f in list(globals().items()) if name.startswith("test_") and callable(f)]
    for f in tests:
        t0 = time.time(); f()
        print(f"passed {f.__name__}  ({time.time() - t0:.2f} s)")
    print(f"{len(tests)} of {len(tests)} tests passed")
    return len(tests)
