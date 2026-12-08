"""Compact PatternTable (2026-11-13): one growing uint8 matrix instead of one ndarray per row.

Must keep ids, order and rows identical to the list-based table, load snapshots pickled in the old
format, and pickle without spare capacity.
"""
from __future__ import annotations

import pickle

import numpy as np

from agents.ga.patterns import PatternTable


def _reference_ids(rows):
    ids, out = {np.zeros(rows.shape[1], np.uint8).tobytes(): 0}, []
    for r in rows:
        k = r.tobytes()
        if k not in ids:
            ids[k] = len(ids)
        out.append(ids[k])
    return out


def test_ids_rows_match_list_reference_across_growth():
    rng = np.random.default_rng(3)
    rows = rng.integers(0, 3, size=(5000, 20)).astype(np.uint8)
    rows[::7] = rows[3]                                     # duplicates
    t = PatternTable(20)
    assert [t.id_for(r) for r in rows] == _reference_ids(rows)
    assert len(t) == len(set(map(bytes, rows))) + (0 if any(not r.any() for r in rows) else 1)
    g = np.array([t.id_for(r) for r in rows])
    assert (t.rows(g) == rows).all()
    assert (t.row(int(g[11])) == rows[11]).all()
    assert t.rows(np.array([], dtype=np.int64)).shape == (0, 20)


def test_old_format_pickle_state_loads():
    rng = np.random.default_rng(4)
    rows = rng.integers(0, 3, size=(1500, 20)).astype(np.uint8)
    t = PatternTable(20)
    ids = [t.id_for(r) for r in rows]
    old = {'n_assets': 20, '_ids': dict(t._ids), '_rows': [t._buf[i].copy() for i in range(len(t))]}
    o = PatternTable.__new__(PatternTable)
    o.__setstate__(old)
    assert len(o) == len(t) and [o.id_for(r) for r in rows] == ids
    nxt = o.id_for(np.full(20, 2, np.uint8))
    assert nxt == len(t)


def test_pickle_roundtrip_trims_capacity():
    t = PatternTable(20)
    for k in range(10):
        t.id_for(np.full(20, k % 3, np.uint8) * (np.arange(20) == k))
    p = pickle.loads(pickle.dumps(t))
    assert len(p) == len(t) and p._buf.shape[0] == len(t)
    assert p.id_for(np.full(20, 1, np.uint8)) == len(t)    # grows again after load


def test_compact_table_keeps_solved_values_by_row():
    from agents.ga.patterns import PatternCostCache

    class _Solver:                                       # deterministic cost of a row
        def cost_from_config(self, row):
            return float(np.dot(np.asarray(row, float), np.arange(1, row.size + 1)))

    rng = np.random.default_rng(5)
    rows = rng.integers(0, 3, size=(4000, 20)).astype(np.uint8)
    t = PatternTable(20)
    cache = PatternCostCache(t, _Solver())
    gids = [t.id_for(r) for r in rows]
    solved = sorted(set(gids[::9]))
    for g in solved:
        cache.solve(g)
    by_row = {t.row(g).tobytes(): cache.value(g) for g in solved}
    order = [t.row(g).tobytes() for g in cache._values]          # insertion order (training order)
    dropped = cache.compact_table()
    assert dropped > 0 and len(t) == len(cache._values)
    assert {t.row(g).tobytes(): v for g, v in cache._values.items()} == by_row | {np.zeros(20, np.uint8).tobytes(): 0.0}
    assert [t.row(g).tobytes() for g in cache._values] == order
    for r in rows[::9]:                                          # solved rows: same id, cached
        assert cache.has(t.id_for(r))
    n = len(t)
    new = t.id_for(np.full(20, 2, np.uint8))                     # unsolved rows get fresh ids
    assert new == n or cache.has(new)
