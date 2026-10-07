"""Zone-splitting asset pairs (exp4-collapse, 2026-10-07).

On the Anaheim artery instances a *pair* of assets can disconnect the zone set
when both are under renovation at once, although neither does so alone
(decision #16 removed the single through-road bridges only). At eta_ren = 0.05
the TAP still converges, but all cut-off demand is squeezed through two
5 %-capacity links and the BPR term explodes: ana40 pair (26, 33) costs
82.7 B EUR per epoch against 0.02 B for each asset alone. A TAP scan of every
pair on ana20/40/80/150 found exactly the pairs this structural test returns
(and nothing else above 0.43 B/epoch), so the pair list can be computed from
the graph alone.

Test: remove every directed edge of both assets from the full edge list
(centroid connectors included), take the strongly connected components, and
count the distinct components the zone nodes fall into; a pair splits the
zones when that count exceeds the intact network's. Zone nodes are the
centroids (< ``first_thru_node``); on networks without a zone/thru split
(Sioux Falls) every node counts as a zone.

Closure for the diagnostic metric and the MASK arm = renovation only
(kappa = 2: ``h > 0`` or action 2 this epoch); restriction (eta_load = 0.5)
is not part of the rule.
"""
from __future__ import annotations

import itertools

import numpy as np


def zone_nodes(net) -> np.ndarray:
    ft = int(getattr(net, 'first_thru_node', 0) or 0)
    n_nodes = int(np.max(net.edge_list)) + 1
    return np.arange(ft) if ft > 0 else np.arange(n_nodes)


def n_zone_components(net, removed_edges) -> int:
    """Number of strongly connected components the zone nodes fall into after
    removing the given directed edge indices."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    E = np.asarray(net.edge_list)
    n_nodes = int(E.max()) + 1
    keep = np.ones(len(E), dtype=bool)
    removed = np.fromiter((int(e) for e in removed_edges), dtype=np.int64,
                          count=-1) if len(removed_edges) else np.zeros(0, np.int64)
    keep[removed] = False
    G = coo_matrix((np.ones(int(keep.sum())), (E[keep, 0], E[keep, 1])),
                   shape=(n_nodes, n_nodes))
    _, labels = connected_components(G, directed=True, connection='strong')
    return len(set(labels[zone_nodes(net)].tolist()))


def _asset_edge_sets(net) -> list[set[int]]:
    ae = getattr(net, 'asset_edges', None)
    if ae is None:
        ae = np.asarray(net.asset_indices)[:, None]
    ae = np.asarray(ae)
    return [{int(e) for e in row if int(e) >= 0} for row in ae]


def zone_splitting_pairs(net) -> list[tuple[int, int]]:
    """Sorted (i, j), i < j, whose joint closure splits the zones."""
    sets = _asset_edge_sets(net)
    base = n_zone_components(net, [])
    out = []
    for i, j in itertools.combinations(range(len(sets)), 2):
        if n_zone_components(net, sets[i] | sets[j]) > base:
            out.append((i, j))
    return out


def partner_matrix(pairs, n: int) -> np.ndarray:
    """(N, N) bool, symmetric: P[i, j] = {i, j} is a zone-splitting pair."""
    P = np.zeros((n, n), dtype=bool)
    for i, j in pairs:
        P[i, j] = P[j, i] = True
    return P


def pair_hit(closed: np.ndarray, partner: np.ndarray) -> bool:
    """True when any zone-splitting pair is closed at once (``closed`` is the
    (N,) post-decision closure indicator)."""
    if partner is None or not partner.any():
        return False
    c = np.asarray(closed, dtype=bool)
    return bool(partner[np.ix_(c, c)].any())


def count_pair_hits(h_rows: np.ndarray, a_rows: np.ndarray, partner: np.ndarray,
                    T: int | None = None, t_rows: np.ndarray | None = None) -> int:
    """Epochs (t < T when given) of an episode trace in which a zone-splitting
    pair is closed post-decision: closed = (h > 0) | (a == 2)."""
    h_rows = np.asarray(h_rows); a_rows = np.asarray(a_rows)
    n = 0
    for k in range(len(h_rows)):
        if T is not None and t_rows is not None and int(t_rows[k]) >= int(T):
            continue
        if T is not None and t_rows is None and k >= int(T):
            continue
        n += int(pair_hit((h_rows[k] > 0) | (a_rows[k] == 2), partner))
    return n
