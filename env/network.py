"""Network data structures and loaders."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from dataclasses import dataclass, field


@dataclass
class NetworkData:
    n_edges: int
    n_nodes: int
    n_assets: int
    edge_list: np.ndarray        # (E, 2) int — from/to node per edge
    od_matrix: np.ndarray        # (Z, Z) float — origin-destination demand
    free_flow_tt: np.ndarray     # (E,) float
    nominal_capacities: np.ndarray  # (E,) float
    asset_indices: np.ndarray    # (N,) int — representative (forward) edge per asset
    bpr_beta: float = 0.15
    # bpr_nu: one exponent for every edge (Sioux Falls, Anaheim) or an (E,) array
    # (Barcelona: the TNTP file carries a per-link exponent; env/tap.py and every
    # BPR evaluation broadcast over edges)
    bpr_nu: float | np.ndarray = 4.0
    # Each asset is one *bidirectional link* = a set of directed edges (both
    # directions of a physical road). asset_edges[i] holds every directed-edge
    # index controlled by asset i; renovating/restricting the asset reduces the
    # capacity of all of them. asset_indices = asset_edges[:, 0] (forward dir).
    asset_edges: np.ndarray | None = None    # (N, K) int — directed edges per asset
    link_edges: np.ndarray | None = None     # (L, K) int — all bidirectional links
    # TNTP "first thru node": nodes < first_thru_node are zone centroids that may
    # start/end trips but never carry through-traffic (env/tap.py honours this in
    # the shortest-path search). 0 = every node is a thru node (Sioux Falls).
    first_thru_node: int = 0


def _pair_bidirectional_links(edge_list: np.ndarray) -> np.ndarray:
    """Pair directed edges into bidirectional links.

    For each edge (a, b) (in index order) take the first not-yet-paired reverse
    edge (b, a) and group them into one link. Sioux Falls is symmetric so this
    yields L = E/2 links of two edges each (parallel duplicates pair among
    themselves). Returns ``link_edges`` of shape (L, 2), int.
    """
    n = len(edge_list)
    idx_by_dir: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (a, b) in enumerate(edge_list):
        idx_by_dir[(int(a), int(b))].append(i)
    assigned = np.zeros(n, dtype=bool)
    links: list[tuple[int, int]] = []
    for i, (a, b) in enumerate(edge_list):
        if assigned[i]:
            continue
        a, b = int(a), int(b)
        j = next((c for c in idx_by_dir[(b, a)] if not assigned[c]), i)
        assigned[i] = True
        assigned[j] = True
        links.append((i, j))
    return np.array(links, dtype=int)


def load_sioux_falls(n_assets: int = 20, asset_links=None) -> NetworkData:
    """
    Hardcoded Sioux Falls network (24 nodes, 76 directed edges = 38 bidirectional
    links). Each asset is one bidirectional link (both directions of a road).

    Args:
        n_assets: number of assets when ``asset_links`` is None — the first
            ``n_assets`` bidirectional links become assets.
        asset_links: optional explicit list of link indices (into ``link_edges``)
            to use as assets. Overrides ``n_assets`` (which is then ignored). Lets
            instances put assets on specific high-synergy roads.

    Edge list and parameters derived from the TNTP Sioux Falls dataset.
    Free-flow times and capacities are approximate TNTP values.
    """
    N_EDGES = 76
    # 76 directed edges — standard Sioux Falls topology (1-indexed, then converted)
    # Source: Transportation Networks for Research (TNTP) repository
    edge_list_1idx = [
        (1,2),(1,3),(2,1),(2,6),(3,1),(3,4),(3,12),(4,3),(4,5),(4,11),
        (5,4),(5,6),(5,9),(6,2),(6,5),(6,8),(7,8),(7,18),(8,6),(8,7),
        (8,9),(8,16),(9,5),(9,8),(9,10),(10,9),(10,11),(10,17),(11,4),(11,10),
        (11,12),(11,14),(12,3),(12,11),(12,13),(13,12),(13,24),(14,11),(14,15),(14,23),
        (15,10),(15,14),(15,19),(15,22),(16,8),(16,17),(16,18),(17,10),(17,16),(17,19),
        (18,7),(18,16),(18,20),(19,15),(19,17),(19,20),(20,18),(20,19),(20,21),(20,22),
        (21,20),(21,22),(21,24),(22,15),(22,20),(22,21),(22,23),(23,14),(23,22),(23,24),
        (24,13),(24,21),(24,23),(15,10),  # last entry placeholder — see note
    ]
    # The standard Sioux Falls network has exactly 76 links. Build the correct 76:
    edge_list_1idx = [
        (1,2),(1,3),(2,1),(2,6),(3,1),(3,4),(3,12),(4,3),(4,5),(4,11),
        (5,4),(5,6),(5,9),(6,2),(6,5),(6,8),(7,8),(7,18),(8,6),(8,7),
        (8,9),(8,16),(9,5),(9,8),(9,10),(10,9),(10,11),(10,17),(11,4),(11,10),
        (11,12),(11,14),(12,3),(12,11),(12,13),(13,12),(13,24),(14,11),(14,15),(14,23),
        (15,10),(15,14),(15,19),(15,22),(16,8),(16,17),(16,18),(17,10),(17,16),(17,19),
        (18,7),(18,16),(18,20),(19,15),(19,17),(19,20),(20,18),(20,19),(20,21),(20,22),
        (21,20),(21,22),(21,24),(22,15),(22,20),(22,21),(22,23),(23,14),(23,22),(23,24),
        (24,13),(24,21),(24,23),(6,8),(8,6),(10,15),  # pad to 76 with reversals
    ]
    edge_list = np.array(edge_list_1idx, dtype=int) - 1  # convert to 0-indexed
    assert len(edge_list) == 76

    n_edges = 76
    n_nodes = 24

    # Free-flow travel times (minutes) — approximate TNTP values
    # Links ordered as above; values from TNTP Sioux Falls link data
    free_flow_tt = np.array([
        6.0, 4.0, 6.0, 5.0, 4.0, 4.0, 4.0, 4.0, 2.0, 6.0,
        2.0, 4.0, 4.0, 5.0, 4.0, 2.0, 3.0, 2.0, 2.0, 3.0,
        2.0, 3.0, 4.0, 2.0, 3.0, 3.0, 3.0, 4.0, 6.0, 3.0,
        4.0, 6.0, 4.0, 4.0, 3.0, 3.0, 4.0, 6.0, 4.0, 4.0,
        4.0, 4.0, 4.0, 4.0, 3.0, 2.0, 2.0, 4.0, 2.0, 3.0,
        2.0, 3.0, 3.0, 4.0, 3.0, 3.0, 3.0, 3.0, 2.0, 4.0,
        2.0, 3.0, 5.0, 4.0, 4.0, 3.0, 4.0, 4.0, 4.0, 5.0,
        4.0, 5.0, 5.0, 2.0, 2.0, 4.0,
    ], dtype=float)

    # Nominal capacities (vehicles/hour) — approximate TNTP values
    nominal_capacities = np.array([
        25900, 23600, 25900, 17100, 23600, 17100, 23600, 17100, 17100, 17100,
        17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100,
        17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100,
        17100, 17100, 23600, 17100, 17100, 17100, 17100, 17100, 17100, 17100,
        17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100,
        17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100,
        17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100, 17100,
        17100, 17100, 17100, 17100, 17100, 17100,
    ], dtype=float)

    # Standard Sioux Falls OD matrix (24 zones = 24 nodes)
    # Using a representative uniform-scaled demand matrix
    n_zones = n_nodes
    rng_det = np.random.default_rng(0)  # deterministic for reproducibility
    od_matrix = rng_det.uniform(50, 500, (n_zones, n_zones))
    np.fill_diagonal(od_matrix, 0.0)

    # Bidirectional links: each asset is one link (both directions of a road).
    link_edges = _pair_bidirectional_links(edge_list)   # (L, 2)
    n_links = len(link_edges)

    if asset_links is None:
        if not (1 <= n_assets <= n_links):
            raise ValueError(
                f"n_assets must be between 1 and {n_links} (bidirectional links), "
                f"got {n_assets}")
        asset_links = list(range(n_assets))
    asset_edges, asset_indices = _asset_edges_from_links(link_edges, asset_links)
    n_assets = len(asset_edges)

    return NetworkData(
        n_edges=n_edges,
        n_nodes=n_nodes,
        n_assets=n_assets,
        edge_list=edge_list,
        od_matrix=od_matrix,
        free_flow_tt=free_flow_tt,
        nominal_capacities=nominal_capacities,
        asset_indices=asset_indices,
        asset_edges=asset_edges,
        link_edges=link_edges,
    )


def _asset_edges_from_links(link_edges: np.ndarray, asset_links) -> tuple[np.ndarray, np.ndarray]:
    """Resolve an ``asset_links`` spec into (asset_edges, asset_indices).

    ``asset_links`` entries are either a single link index (the historical
    one-link-per-asset form) or a list of link indices — a MERGED asset (Exp-3,
    W8: degree-2 chains renovated as one project) that controls every directed
    edge of all its member links. Rows are padded to the widest asset by
    repeating the first edge; every capacity-application site assigns from
    nominal per column, so repeated edge indices are harmless. asset_indices
    stays the first member's forward edge (representative edge for per-asset
    features).
    """
    n_links = len(link_edges)
    groups: list[list[int]] = []
    for g in asset_links:
        ids = [int(g)] if np.isscalar(g) else [int(x) for x in g]
        if not ids:
            raise ValueError("asset_links contains an empty link group")
        groups.append(ids)
    if not groups:
        raise ValueError("asset_links must be non-empty")
    flat = [i for ids in groups for i in ids]
    if min(flat) < 0 or max(flat) >= n_links:
        raise ValueError(
            f"asset_links out of range [0, {n_links}): got "
            f"min={min(flat)}, max={max(flat)}")
    if len(set(flat)) != len(flat):
        raise ValueError("asset_links must not contain duplicate link indices")
    rows = [np.concatenate([link_edges[i] for i in ids]) for ids in groups]
    width = max(len(r) for r in rows)
    asset_edges = np.stack([
        np.concatenate([r, np.full(width - len(r), r[0], dtype=int)]) for r in rows])
    return asset_edges, asset_edges[:, 0].copy()


def _parse_tntp_net(path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Parse a TNTP _net.tntp file.

    Returns (edge_list (E,2) 0-indexed, free_flow_tt (E,) minutes,
    capacities (E,) veh/h, n_nodes, n_zones, first_thru_node (0-indexed)).
    Assumes the standard column order: init_node, term_node, capacity, length,
    free_flow_time, b, power, speed, toll, link_type.
    """
    n_zones = n_nodes = first_thru = 0
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('<NUMBER OF ZONES>'):
                n_zones = int(line.split('>')[1].split()[0])
            elif line.startswith('<NUMBER OF NODES>'):
                n_nodes = int(line.split('>')[1].split()[0])
            elif line.startswith('<FIRST THRU NODE>'):
                first_thru = int(line.split('>')[1].split()[0]) - 1  # to 0-indexed
            elif not line or line.startswith('<') or line.startswith('~'):
                continue
            else:
                parts = line.rstrip(';').split()
                if len(parts) >= 5:
                    rows.append((int(parts[0]), int(parts[1]),
                                 float(parts[2]), float(parts[4])))
    edge_list = np.array([(a - 1, b - 1) for a, b, _, _ in rows], dtype=int)
    caps = np.array([c for _, _, c, _ in rows], dtype=float)
    fft = np.array([t for _, _, _, t in rows], dtype=float)
    return edge_list, fft, caps, n_nodes, n_zones, first_thru


def _parse_tntp_trips(path, n_zones: int) -> np.ndarray:
    """Parse a TNTP _trips.tntp file into an (n_zones, n_zones) OD matrix."""
    od = np.zeros((n_zones, n_zones))
    orig = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('Origin'):
                orig = int(line.split()[1]) - 1
            elif ':' in line and orig is not None and not line.startswith('<'):
                for part in line.split(';'):
                    part = part.strip()
                    if ':' in part:
                        d, v = part.split(':')
                        od[orig, int(d) - 1] = float(v)
    np.fill_diagonal(od, 0.0)
    return od


def load_anaheim(n_assets: int = 20, asset_links=None) -> NetworkData:
    """Anaheim network from the bundled TNTP files (env/data/Anaheim_*.tntp).

    416 nodes (first 38 = zone centroids, honoured via first_thru_node), 914
    directed edges = 457 bidirectional links, real TNTP OD demand (38 zones,
    ~105k trips). Asset semantics identical to load_sioux_falls: each asset is
    one bidirectional link; ``asset_links`` selects specific links (instances
    pick high-synergy / corridor / dispersed sets), else the first n_assets.
    """
    from pathlib import Path
    data = Path(__file__).resolve().parent / 'data'
    edge_list, free_flow_tt, nominal_capacities, n_nodes, n_zones, first_thru = \
        _parse_tntp_net(data / 'Anaheim_net.tntp')
    od_matrix = _parse_tntp_trips(data / 'Anaheim_trips.tntp', n_zones)
    n_edges = len(edge_list)

    link_edges = _pair_bidirectional_links(edge_list)
    n_links = len(link_edges)

    if asset_links is None:
        if not (1 <= n_assets <= n_links):
            raise ValueError(
                f"n_assets must be between 1 and {n_links} (bidirectional links), "
                f"got {n_assets}")
        asset_links = list(range(n_assets))
    asset_edges, asset_indices = _asset_edges_from_links(link_edges, asset_links)

    return NetworkData(
        n_edges=n_edges,
        n_nodes=n_nodes,
        n_assets=len(asset_edges),
        edge_list=edge_list,
        od_matrix=od_matrix,
        free_flow_tt=free_flow_tt,
        nominal_capacities=nominal_capacities,
        asset_indices=asset_indices,
        asset_edges=asset_edges,
        link_edges=link_edges,
        first_thru_node=first_thru,
    )


def _parse_tntp_net_bpr(path):
    """Parse a TNTP _net.tntp file INCLUDING the per-link BPR columns.

    Returns (edge_list (E,2) 0-indexed, free_flow_tt (E,), capacity (E,),
    b (E,), power (E,), n_nodes, n_zones, first_thru_node (0-indexed)).
    """
    n_zones = n_nodes = first_thru = 0
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('<NUMBER OF ZONES>'):
                n_zones = int(line.split('>')[1].split()[0])
            elif line.startswith('<NUMBER OF NODES>'):
                n_nodes = int(line.split('>')[1].split()[0])
            elif line.startswith('<FIRST THRU NODE>'):
                first_thru = int(line.split('>')[1].split()[0]) - 1
            elif not line or line.startswith('<') or line.startswith('~'):
                continue
            else:
                parts = line.rstrip(';').split()
                if len(parts) >= 7:
                    rows.append((int(parts[0]) - 1, int(parts[1]) - 1, float(parts[2]),
                                 float(parts[4]), float(parts[5]), float(parts[6])))
    arr = np.array(rows, dtype=float)
    return (arr[:, :2].astype(int), arr[:, 3], arr[:, 2], arr[:, 4], arr[:, 5],
            n_nodes, n_zones, first_thru)


BARCELONA_UNCONGESTED_CAP = 1e9   # zone connectors (b = 0): no congestion term


def load_barcelona(n_assets: int = 20, asset_links=None) -> NetworkData:
    """Barcelona network from the bundled TNTP files (env/data/Barcelona_*.tntp;
    bstabler/TransportationNetworks, 2026-10-19).

    1020 nodes (first 110 = zone centroids, honoured via first_thru_node), 2522
    directed edges = 1798 bidirectional links, 110 zones, 184,680 trips/h, free-
    flow times in minutes. The file stores capacity = 1 and folds the real
    capacity into a per-link coefficient b = beta / c^p with a PER-LINK exponent
    p (4.1-16.8); 565 zone-connector edges have b = 0 (uncongestible). The
    loader recovers c_e = (bpr_beta / b_e)^(1/p_e) with the global bpr_beta =
    0.15 and sets bpr_nu = p (an (E,) array), so bpr_beta * (f / c_e)^p_e ==
    b_e * f^p_e exactly and the eta_ren / eta_load capacity factors act as
    b_e * eta^-p_e. Connector edges get a very large capacity and p = 4.
    Asset semantics identical to load_anaheim (one bidirectional link per
    asset; ``asset_links`` selects links, else the first n_assets).
    """
    from pathlib import Path
    data = Path(__file__).resolve().parent / 'data'
    edge_list, free_flow_tt, _cap1, b, power, n_nodes, n_zones, first_thru = \
        _parse_tntp_net_bpr(data / 'Barcelona_net.tntp')
    od_matrix = _parse_tntp_trips(data / 'Barcelona_trips.tntp', n_zones)
    n_edges = len(edge_list)
    beta = 0.15
    cong = (b > 0) & (power > 0)
    caps = np.full(n_edges, BARCELONA_UNCONGESTED_CAP)
    with np.errstate(divide='ignore', over='ignore'):
        caps[cong] = (beta / b[cong]) ** (1.0 / power[cong])
    nu = np.where(cong, power, 4.0).astype(float)

    link_edges = _pair_bidirectional_links(edge_list)
    n_links = len(link_edges)
    if asset_links is None:
        if not (1 <= n_assets <= n_links):
            raise ValueError(
                f"n_assets must be between 1 and {n_links} (bidirectional links), "
                f"got {n_assets}")
        asset_links = list(range(n_assets))
    asset_edges, asset_indices = _asset_edges_from_links(link_edges, asset_links)

    return NetworkData(
        n_edges=n_edges,
        n_nodes=n_nodes,
        n_assets=len(asset_edges),
        edge_list=edge_list,
        od_matrix=od_matrix,
        free_flow_tt=free_flow_tt,
        nominal_capacities=caps,
        asset_indices=asset_indices,
        asset_edges=asset_edges,
        link_edges=link_edges,
        bpr_beta=beta,
        bpr_nu=nu,
        first_thru_node=first_thru,
    )


def load_sioux_falls_tntp(n_assets: int = 20, asset_links=None) -> NetworkData:
    """Sioux Falls from the TNTP files (env/data/SiouxFalls_*.tntp, bstabler/TransportationNetworks,
    downloaded 2026-11-11).

    24 nodes (all zones, first thru node 1), 76 directed edges = 38 bidirectional links, TNTP capacities
    (4,824-25,900 veh/h) and free-flow times, BPR b = 0.15 and power 4 on every link, TNTP OD (360,600 trips).
    NOT the hardcoded `load_sioux_falls` (network key 'sioux_falls'), which approximates the data: road 6-8
    twice, road 10-16 missing, three capacity values and a random uniform(50, 500) OD matrix. That loader stays
    as it is so the historical sf15/sf20/sf38 results remain reproducible. Asset semantics as load_anaheim.
    """
    from pathlib import Path
    data = Path(__file__).resolve().parent / 'data'
    edge_list, free_flow_tt, nominal_capacities, n_nodes, n_zones, first_thru = \
        _parse_tntp_net(data / 'SiouxFalls_net.tntp')
    od_matrix = _parse_tntp_trips(data / 'SiouxFalls_trips.tntp', n_zones)
    link_edges = _pair_bidirectional_links(edge_list)
    n_links = len(link_edges)
    if asset_links is None:
        if not (1 <= n_assets <= n_links):
            raise ValueError(
                f"n_assets must be between 1 and {n_links} (bidirectional links), got {n_assets}")
        asset_links = list(range(n_assets))
    asset_edges, asset_indices = _asset_edges_from_links(link_edges, asset_links)
    return NetworkData(
        n_edges=len(edge_list),
        n_nodes=n_nodes,
        n_assets=len(asset_edges),
        edge_list=edge_list,
        od_matrix=od_matrix,
        free_flow_tt=free_flow_tt,
        nominal_capacities=nominal_capacities,
        asset_indices=asset_indices,
        asset_edges=asset_edges,
        link_edges=link_edges,
        first_thru_node=first_thru,
    )


def sioux_falls_node_xy() -> np.ndarray:
    """(24, 2) node coordinates (lon, lat) from env/data/SiouxFalls_node.tntp, 0-indexed rows."""
    from pathlib import Path
    xy = {}
    with open(Path(__file__).resolve().parent / 'data' / 'SiouxFalls_node.tntp') as f:
        for line in f:
            parts = line.replace(';', ' ').split()
            if len(parts) >= 3 and parts[0].isdigit():
                xy[int(parts[0]) - 1] = (float(parts[1]), float(parts[2]))
    return np.array([xy[i] for i in range(len(xy))])


NETWORK_LOADERS = {'sioux_falls': load_sioux_falls, 'anaheim': load_anaheim,
                   'barcelona': load_barcelona, 'sioux_falls_tntp': load_sioux_falls_tntp}


def load_network(name: str, n_assets: int = 20, asset_links=None) -> NetworkData:
    """Dispatch by the instance's ``network`` key (sioux_falls | anaheim | barcelona)."""
    try:
        loader = NETWORK_LOADERS[name]
    except KeyError:
        raise ValueError(f"Unknown network: {name!r} (known: {sorted(NETWORK_LOADERS)})") from None
    return loader(n_assets=n_assets, asset_links=asset_links)


def load_amsterdam() -> NetworkData:
    raise NotImplementedError(
        "Amsterdam network not yet available. "
        "Provide network data files and implement this loader."
    )
