"""Separate interleaved snapshot series written into ONE run dir by two processes (2026-11-03).

exp5-bcn80diag RAW_T s43 / SYMN_T s43: two training processes wrote the same run dir
(snapshot pairs t_7214s / t_7222s, ..., t_101009s @ episode 48160 / t_101027s @ 47856), so the
post-hoc validation selection would pick the best snapshot of TWO runs. This script assigns every
interval snapshot to a series and moves all series but one into <run_dir>/snapshots_orphan/<k>/.

Chaining rule: a process snapshots when `elapsed - last >= interval`, checked once per update, so
the successor of a snapshot in its own series lies at least `interval` seconds later with a small
overshoot, and its episode count is larger. Walking the snapshots in time order, each one joins
the feasible chain (gap >= interval - tol, more episodes) with the smallest gap; a snapshot with no
feasible chain opens a new one. Tagged snapshots (meta phase != 'interval') are never moved.

Kept series: the one whose last snapshot is the newest (the writer that is still running / ran
longest), or --keep <k>. Dry run by default; --apply moves.

Usage (from ~/Code_v2):
  python hpc/split_snapshot_series.py results/exp5_bcn80diag/bcn80_mk_RAW_T_s43            # report
  python hpc/split_snapshot_series.py results/exp5_bcn80diag/bcn80_mk_RAW_T_s43 --apply    # move
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def load_snapshots(run_dir: Path) -> list[dict]:
    out = []
    for d in sorted((run_dir / 'snapshots').glob('t_*s')):
        meta = d / 'meta.json'
        if not meta.exists():
            continue
        m = json.loads(meta.read_text())
        out.append({'dir': d, 'elapsed': float(m['elapsed_seconds']), 'episode': int(m['episode']),
                    'phase': m.get('phase', 'interval')})
    return sorted(out, key=lambda s: s['elapsed'])


def _predicted_episode(c: list[dict], t: float) -> float:
    """Episode count chain c would have at elapsed t, from its last episode rate."""
    last = c[-1]
    if len(c) >= 2:
        prev = c[-2]
        rate = (last['episode'] - prev['episode']) / max(last['elapsed'] - prev['elapsed'], 1e-9)
    else:
        rate = last['episode'] / max(last['elapsed'], 1e-9)
    return last['episode'] + rate * (t - last['elapsed'])


def chain(snaps: list[dict], interval: float, tol: float = 1.0) -> list[list[dict]]:
    """Greedy time-ordered chaining (see module docstring). Interval snapshots only.

    Among the feasible chains (gap >= interval - tol, more episodes) a snapshot joins the one whose
    episode trend predicts its episode count best; the smallest gap only breaks ties. (2026-11-03:
    a pure smallest-gap rule crossed the RAW_T s43 writers where their snapshot times were 13 s
    apart; their episode counts differed by ~1,900, so the trend separates them.)"""
    chains: list[list[dict]] = []
    for s in snaps:
        if s['phase'] != 'interval':
            continue
        best, best_key = None, None
        for c in chains:
            gap = s['elapsed'] - c[-1]['elapsed']
            if gap < interval - tol or s['episode'] <= c[-1]['episode']:
                continue
            key = (abs(s['episode'] - _predicted_episode(c, s['elapsed'])), gap)
            if best is None or key < best_key:
                best, best_key = c, key
        if best is None:
            chains.append([s])
        else:
            best.append(s)
    return chains


def interval_of(run_dir: Path) -> float:
    cfg = json.loads((run_dir / 'config.json').read_text())
    tr = cfg.get('training', {})
    if float(tr.get('snapshot_dense_interval_seconds', 0) or 0) > 0:
        raise SystemExit('dense snapshot schedule: chaining by a fixed interval does not apply')
    return float(tr.get('snapshot_interval_seconds', 7200.0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('run_dir')
    ap.add_argument('--apply', action='store_true', help='move the other series (default: report only)')
    ap.add_argument('--keep', type=int, default=None, help='series index to keep (default: newest last snapshot)')
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    snaps = load_snapshots(run_dir)
    interval = interval_of(run_dir)
    chains = chain(snaps, interval)
    if not chains:
        print('no interval snapshots'); return 1
    keep = a.keep if a.keep is not None else max(range(len(chains)), key=lambda k: chains[k][-1]['elapsed'])
    print(f'{run_dir}: {len(snaps)} snapshots, interval {interval:.0f} s, {len(chains)} series')
    for k, c in enumerate(chains):
        gaps = [c[i + 1]['elapsed'] - c[i]['elapsed'] - interval for i in range(len(c) - 1)]
        # trend check: worst |episode - prediction from the two snapshots before it| along the chain
        errs = [abs(c[i]['episode'] - _predicted_episode(c[:i], c[i]['elapsed'])) for i in range(2, len(c))]
        print(f'  series {k}{" (KEEP)" if k == keep else ""}: {len(c)} snapshots, '
              f'first t={c[0]["elapsed"]:.0f}s ep={c[0]["episode"]}, last t={c[-1]["elapsed"]:.0f}s '
              f'ep={c[-1]["episode"]}, overshoot max {max(gaps, default=0):.0f}s, '
              f'episode-trend error max {max(errs, default=0):.0f}')
    if len(chains) == 1:
        print('single series: nothing to do'); return 0
    if not a.apply:
        print('dry run: re-run with --apply to move the other series to snapshots_orphan/')
        return 0
    for k, c in enumerate(chains):
        if k == keep:
            continue
        dest = run_dir / 'snapshots_orphan' / f'series{k}'
        dest.mkdir(parents=True, exist_ok=True)
        for s in c:
            shutil.move(str(s['dir']), str(dest / s['dir'].name))
        print(f'  moved series {k} ({len(c)} snapshots) -> {dest}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
