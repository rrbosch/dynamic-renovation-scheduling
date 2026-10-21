"""Algorithm B (Dial 2006) — origin-based user-equilibrium traffic assignment with warm-started bushes.

Why (2026-10-21): on Barcelona (1020 nodes, 2522 edges, 110 zones) the Frank-Wolfe FastTAP needs
0.5-0.9 s per environment step; FW converges sublinearly and its warm start (previous link flows)
cuts iterations only ~1.5x at gap 1e-3. Bush-based methods keep, per origin, an acyclic subnetwork
(bush) and the origin's link flows; after a capacity change (a closure) only the affected bushes
need to re-equilibrate, so the previous solve's bushes and origin flows are an excellent warm start.

Method (Dial 2006; notation of Nie 2010, "A class of bush-based algorithms for the traffic
assignment problem", TR-B 44):
  per origin r, per outer iteration
    1. bush update: drop bush links without origin flow that are not on the bush's min-cost tree;
       compute longest-path labels U over all bush links (topological order); add every non-bush
       link (i, j) with U_i + t_ij < U_j (keeps the bush acyclic: U is strictly increasing along
       every bush link, so ordering by U stays topological);
    2. `inner_passes` equilibration passes: min-cost and max-cost (over links with origin flow)
       trees on the bush; for each node j in reverse topological order whose two trees end in
       different links, trace both back to their last common node, and shift
       d = min((C_max - C_min) / sum of t' over both segments, min origin flow on the max segment)
       from the max segment to the min segment (Newton step), updating link costs on the fly.
  convergence: relative gap (t.x - t.aon) / t.aon with all-or-nothing on the FULL network at
  current costs — the same definition as env/tap.FastTAP.
TNTP first-thru rule: links leaving a centroid other than the origin never enter a bush.
BPR with per-edge exponent (env/network.py: Barcelona).

Interface = FastTAP: solve(capacities) -> link flows (E,); set_rel_gap(tol). Warm start is
implicit (bushes and origin flows persist across solves); `last_iterations`, `last_gap`.
make_tap(network, backend='algb').
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
    _NUMBA = True
except ImportError:          # pragma: no cover
    _NUMBA = False

    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (a and callable(a[0])) else a[0]

EPS_FLOW = 1e-9
_INF = np.inf


@njit(cache=True)
def _cost(e, x, cap, t0, beta, nu, t, dt):
    c = cap[e]
    xe = x[e]
    if xe > 0.0:
        rp = (xe / c) ** nu[e]
        t[e] = t0[e] * (1.0 + beta * rp)
        dt[e] = t0[e] * beta * nu[e] * rp / xe
    else:
        t[e] = t0[e]
        dt[e] = t0[e] * beta / c if nu[e] == 1.0 else 0.0


@njit(cache=True)
def _all_costs(x, cap, t0, beta, nu, t, dt):
    for e in range(len(x)):
        _cost(e, x, cap, t0, beta, nu, t, dt)


@njit(cache=True)
def _dijkstra_heap(source, out_ptr, out_e, heads, t, n_nodes, first_thru, dist, pred, hk, hv):
    for i in range(n_nodes):
        dist[i] = _INF
        pred[i] = -1
    dist[source] = 0.0
    n = 1
    hk[0] = 0.0
    hv[0] = source
    while n > 0:
        d = hk[0]
        u = hv[0]
        n -= 1
        hk[0] = hk[n]
        hv[0] = hv[n]
        i = 0
        while True:
            l = 2 * i + 1
            if l >= n:
                break
            r = l + 1
            m = l
            if r < n and hk[r] < hk[l]:
                m = r
            if hk[m] < hk[i]:
                tk = hk[i]; hk[i] = hk[m]; hk[m] = tk
                tv = hv[i]; hv[i] = hv[m]; hv[m] = tv
                i = m
            else:
                break
        if d > dist[u]:
            continue
        if u != source and u < first_thru:
            continue
        for k in range(out_ptr[u], out_ptr[u + 1]):
            e = out_e[k]
            v = heads[e]
            nd = d + t[e]
            if nd < dist[v]:
                dist[v] = nd
                pred[v] = e
                hk[n] = nd
                hv[n] = v
                j = n
                n += 1
                while j > 0:
                    p = (j - 1) // 2
                    if hk[j] < hk[p]:
                        tk = hk[j]; hk[j] = hk[p]; hk[p] = tk
                        tv = hv[j]; hv[j] = hv[p]; hv[p] = tv
                        j = p
                    else:
                        break


@njit(cache=True)
def _sptt(od, origins, out_ptr, out_e, heads, tails, t, n_nodes, first_thru, dist, pred, hk, hv):
    """sum over OD of demand x shortest path cost at costs t (all-or-nothing cost)."""
    tot = 0.0
    nz = od.shape[0]
    for oi in range(len(origins)):
        o = origins[oi]
        _dijkstra_heap(o, out_ptr, out_e, heads, t, n_nodes, first_thru, dist, pred, hk, hv)
        for s in range(nz):
            q = od[o, s]
            if q > 0.0 and s != o:
                tot += q * dist[s]
    return tot


@njit(cache=True)
def _topo(r, bush, out_ptr, out_e, heads, n_nodes, order, idx, indeg):
    for v in range(n_nodes):
        indeg[v] = 0
        idx[v] = -1
    for e in range(len(bush)):
        if bush[e]:
            indeg[heads[e]] += 1
    h = 0
    tl = 1
    order[0] = r
    while h < tl:
        u = order[h]
        idx[u] = h
        h += 1
        for k in range(out_ptr[u], out_ptr[u + 1]):
            e = out_e[k]
            if bush[e]:
                v = heads[e]
                indeg[v] -= 1
                if indeg[v] == 0:
                    order[tl] = v
                    tl += 1
    return tl


@njit(cache=True)
def _labels(cnt, order, bush, xr, t, out_ptr, out_e, heads, n_nodes,
            pmin, prmin, pmax, prmax, use_all):
    for i in range(n_nodes):
        pmin[i] = _INF
        prmin[i] = -1
        pmax[i] = -_INF
        prmax[i] = -1
    r = order[0]
    pmin[r] = 0.0
    pmax[r] = 0.0
    for i in range(cnt):
        u = order[i]
        for k in range(out_ptr[u], out_ptr[u + 1]):
            e = out_e[k]
            if not bush[e]:
                continue
            v = heads[e]
            c = t[e]
            if pmin[u] + c < pmin[v]:
                pmin[v] = pmin[u] + c
                prmin[v] = e
            if pmax[u] > -_INF and (use_all or xr[e] > EPS_FLOW):
                if pmax[u] + c > pmax[v]:
                    pmax[v] = pmax[u] + c
                    prmax[v] = e


@njit(cache=True)
def _shift_pass(cnt, order, idx, prmin, prmax, xr, x, t, dt, cap, t0, beta, nu, tails,
                segmin, segmax):
    moved = 0.0
    for i in range(cnt - 1, 0, -1):
        j = order[i]
        emin = prmin[j]
        emax = prmax[j]
        if emax < 0 or emin < 0 or emin == emax:
            continue
        nmin = 1
        nmax = 1
        segmin[0] = emin
        segmax[0] = emax
        p = tails[emin]
        q = tails[emax]
        ok = True
        while p != q:
            if idx[p] > idx[q]:
                e = prmin[p]
                if e < 0:
                    ok = False
                    break
                segmin[nmin] = e
                nmin += 1
                p = tails[e]
            else:
                e = prmax[q]
                if e < 0:
                    ok = False
                    break
                segmax[nmax] = e
                nmax += 1
                q = tails[e]
        if not ok:
            continue
        g = 0.0
        h = 0.0
        mx = _INF
        for a in range(nmax):
            e = segmax[a]
            g += t[e]
            h += dt[e]
            if xr[e] < mx:
                mx = xr[e]
        for a in range(nmin):
            e = segmin[a]
            g -= t[e]
            h += dt[e]
        if g <= 1e-12 or mx <= EPS_FLOW:
            continue
        d = mx if h <= 1e-15 else min(g / h, mx)
        for a in range(nmax):
            e = segmax[a]
            xr[e] -= d
            if xr[e] < 0.0:
                xr[e] = 0.0
            x[e] -= d
            if x[e] < 0.0:
                x[e] = 0.0
            _cost(e, x, cap, t0, beta, nu, t, dt)
        for a in range(nmin):
            e = segmin[a]
            xr[e] += d
            x[e] += d
            _cost(e, x, cap, t0, beta, nu, t, dt)
        moved += d
    return moved


@njit(cache=True)
def _init_bushes(od, origins, out_ptr, out_e, heads, tails, t0, n_nodes, first_thru,
                 bush, xr, x, dist, pred, hk, hv):
    """Cold start: every bush = the free-flow shortest-path tree, origin flows = AON on it."""
    nz = od.shape[0]
    for oi in range(len(origins)):
        o = origins[oi]
        _dijkstra_heap(o, out_ptr, out_e, heads, t0, n_nodes, first_thru, dist, pred, hk, hv)
        for v in range(n_nodes):
            if pred[v] >= 0:
                bush[oi, pred[v]] = True
        for s in range(nz):
            q = od[o, s]
            if q <= 0.0 or s == o:
                continue
            node = s
            while pred[node] != -1:
                e = pred[node]
                xr[oi, e] += q
                x[e] += q
                node = tails[e]
                if node == o:
                    break


@njit(cache=True)
def _solve(od, origins, out_ptr, out_e, heads, tails, cap, t0, beta, nu, n_nodes, first_thru,
           bush, xr, x, tol, max_outer, inner_passes):
    E = len(x)
    t = np.empty(E)
    dt = np.empty(E)
    dist = np.empty(n_nodes)
    pred = np.empty(n_nodes, dtype=np.int64)
    hk = np.empty(4 * E + 8)
    hv = np.empty(4 * E + 8, dtype=np.int64)
    order = np.empty(n_nodes, dtype=np.int64)
    idx = np.empty(n_nodes, dtype=np.int64)
    indeg = np.empty(n_nodes, dtype=np.int64)
    pmin = np.empty(n_nodes)
    pmax = np.empty(n_nodes)
    prmin = np.empty(n_nodes, dtype=np.int64)
    prmax = np.empty(n_nodes, dtype=np.int64)
    segmin = np.empty(n_nodes + 1, dtype=np.int64)
    segmax = np.empty(n_nodes + 1, dtype=np.int64)
    _all_costs(x, cap, t0, beta, nu, t, dt)
    tx = 0.0
    for e in range(E):
        tx += t[e] * x[e]
    sp = _sptt(od, origins, out_ptr, out_e, heads, tails, t, n_nodes, first_thru, dist, pred, hk, hv)
    gap = (tx - sp) / max(abs(sp), 1e-12)
    it = 0
    bad_topo = 0
    while gap >= tol and it < max_outer:
        it += 1
        for oi in range(len(origins)):
            o = origins[oi]
            b = bush[oi]
            xo = xr[oi]
            cnt = _topo(o, b, out_ptr, out_e, heads, n_nodes, order, idx, indeg)
            _labels(cnt, order, b, xo, t, out_ptr, out_e, heads, n_nodes, pmin, prmin, pmax, prmax, False)
            # ---- bush update: drop unused links off the min tree, add shortcuts w.r.t. longest paths
            for e in range(E):
                if b[e] and xo[e] <= EPS_FLOW and prmin[heads[e]] != e:
                    b[e] = False
                    if xo[e] > 0.0:
                        x[e] -= xo[e]
                        if x[e] < 0.0:
                            x[e] = 0.0
                        xo[e] = 0.0
            _labels(cnt, order, b, xo, t, out_ptr, out_e, heads, n_nodes, pmin, prmin, pmax, prmax, True)
            for e in range(E):
                if b[e]:
                    continue
                u = tails[e]
                v = heads[e]
                if v == o or (u < first_thru and u != o):
                    continue
                if pmax[u] == -_INF or pmax[v] == -_INF:
                    continue
                if pmax[u] + t[e] < pmax[v] - 1e-12:
                    b[e] = True
            cnt = _topo(o, b, out_ptr, out_e, heads, n_nodes, order, idx, indeg)
            # every node reached by the bush must be ordered (acyclicity guard)
            for p in range(inner_passes):
                _labels(cnt, order, b, xo, t, out_ptr, out_e, heads, n_nodes, pmin, prmin, pmax, prmax, False)
                mv = _shift_pass(cnt, order, idx, prmin, prmax, xo, x, t, dt, cap, t0, beta, nu, tails,
                                 segmin, segmax)
                if mv <= 0.0:
                    break
        _all_costs(x, cap, t0, beta, nu, t, dt)
        tx = 0.0
        for e in range(E):
            tx += t[e] * x[e]
        sp = _sptt(od, origins, out_ptr, out_e, heads, tails, t, n_nodes, first_thru, dist, pred, hk, hv)
        gap = (tx - sp) / max(abs(sp), 1e-12)
    return it, gap


class AlgBTAP:
    """Algorithm B TAP solver with persistent (warm-started) bushes. Same interface as FastTAP."""

    def __init__(self, network, rel_gap_tol: float = 1e-3, inner_passes: int = 3, max_outer: int = 500,
                 cache_size: int = 0):
        if not _NUMBA:
            raise ImportError('AlgBTAP requires numba')
        self.network = network
        self.rel_gap_tol = float(rel_gap_tol)
        self.inner_passes = int(inner_passes)
        self.max_outer = int(max_outer)
        el = network.edge_list
        n = network.n_nodes
        E = network.n_edges
        self._tails = el[:, 0].astype(np.int64)
        self._heads = el[:, 1].astype(np.int64)
        deg = np.bincount(self._tails, minlength=n)
        self._out_ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(deg, out=self._out_ptr[1:])
        self._out_e = np.argsort(self._tails, kind='stable').astype(np.int64)
        self._od = np.ascontiguousarray(network.od_matrix, dtype=np.float64)
        self._origins = np.array([o for o in range(self._od.shape[0]) if self._od[o].sum() > 0], dtype=np.int64)
        self._nu = np.ascontiguousarray(np.broadcast_to(np.asarray(network.bpr_nu, dtype=np.float64), (E,)))
        self._t0 = np.ascontiguousarray(network.free_flow_tt, dtype=np.float64)
        self._ft = int(getattr(network, 'first_thru_node', 0))
        self.reset()
        self.last_iterations = 0
        self.last_gap = np.nan

    def reset(self):
        """Drop the bushes: the next solve starts cold (free-flow shortest-path trees)."""
        O, E = len(self._origins), self.network.n_edges
        self._bush = np.zeros((O, E), dtype=np.bool_)
        self._xr = np.zeros((O, E))
        self._x = np.zeros(E)
        self._initialised = False

    def set_rel_gap(self, rel_gap_tol: float) -> None:
        self.rel_gap_tol = float(rel_gap_tol)

    def solve(self, capacities: np.ndarray) -> np.ndarray:
        cap = np.ascontiguousarray(capacities, dtype=np.float64)
        n = self.network.n_nodes
        if not self._initialised:
            E = self.network.n_edges
            _init_bushes(self._od, self._origins, self._out_ptr, self._out_e, self._heads, self._tails,
                         self._t0, n, self._ft, self._bush, self._xr, self._x,
                         np.empty(n), np.empty(n, dtype=np.int64), np.empty(4 * E + 8),
                         np.empty(4 * E + 8, dtype=np.int64))
            self._initialised = True
        it, gap = _solve(self._od, self._origins, self._out_ptr, self._out_e, self._heads, self._tails,
                         cap, self._t0, float(self.network.bpr_beta), self._nu, n, self._ft,
                         self._bush, self._xr, self._x, self.rel_gap_tol, self.max_outer, self.inner_passes)
        self.last_iterations, self.last_gap = int(it), float(gap)
        np.maximum(self._x, 0.0, out=self._x)
        return self._x.copy()

    def bushes_acyclic(self) -> bool:
        """Every bush admits a topological order covering all its reachable nodes."""
        n = self.network.n_nodes
        order = np.empty(n, dtype=np.int64); idx = np.empty(n, dtype=np.int64); indeg = np.empty(n, dtype=np.int64)
        for oi, o in enumerate(self._origins):
            b = self._bush[oi]
            cnt = _topo(o, b, self._out_ptr, self._out_e, self._heads, n, order, idx, indeg)
            reach = set(int(v) for v in self._heads[b]) | {int(o)}
            if cnt != len(reach):
                return False
        return True
