"""hpc/split_snapshot_series.py: two processes writing one run dir (exp5-bcn80diag s43, 2026-11-03)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / 'hpc') not in sys.path:
    sys.path.insert(0, str(ROOT / 'hpc'))
import split_snapshot_series as sss  # noqa: E402


def _run_dir(tmp_path, series, interval=7200.0, tagged=()):
    rd = tmp_path / 'run'
    (rd / 'snapshots').mkdir(parents=True)
    (rd / 'config.json').write_text(json.dumps({'training': {'snapshot_interval_seconds': interval}}))
    for el, ep in [p for s in series for p in s] + list(tagged):
        d = rd / 'snapshots' / f't_{int(el)}s'
        d.mkdir()
        phase = 'TS' if (el, ep) in tagged else 'interval'
        (d / 'meta.json').write_text(json.dumps({'episode': ep, 'elapsed_seconds': el, 'phase': phase}))
    return rd


def _series(start, overshoots, ep0, rate, n, interval=7200.0):
    out, t = [], start
    for k in range(n):
        if k:
            t += interval + overshoots[k % len(overshoots)]
        out.append((t, int(ep0 + rate * t)))
    return out


def test_two_interleaved_series_are_separated(tmp_path):
    a = _series(7214.0, [15, 40, 3], 0, 0.477, 12)
    b = _series(7222.0, [31, 9, 60], 0, 0.474, 9)          # stops earlier (dead writer)
    rd = _run_dir(tmp_path, [a, b])
    chains = sss.chain(sss.load_snapshots(rd), 7200.0)
    got = sorted([[s['elapsed'] for s in c] for c in chains], key=len)
    assert got == [[t for t, _ in b], [t for t, _ in a]]
    assert sss.main([str(rd)]) == 0                           # dry run moves nothing
    assert len(list((rd / 'snapshots').glob('t_*s'))) == 21
    assert sss.main([str(rd), '--apply']) == 0
    kept = sorted(float(p.name[2:-1]) for p in (rd / 'snapshots').glob('t_*s'))
    assert kept == [t for t, _ in a]                          # the series that ran longest
    assert len(list((rd / 'snapshots_orphan').rglob('t_*s'))) == 9


def test_single_series_and_tagged_snapshots_untouched(tmp_path):
    a = _series(7214.0, [20], 0, 0.5, 5)
    rd = _run_dir(tmp_path, [a], tagged=[(3000.0, 1500)])
    assert len(sss.chain(sss.load_snapshots(rd), 7200.0)) == 1
    assert sss.main([str(rd), '--apply']) == 0
    assert len(list((rd / 'snapshots').glob('t_*s'))) == 6
    assert not (rd / 'snapshots_orphan').exists()


def test_lagging_writer_does_not_cross_series(tmp_path):
    """RAW_T s43 on Snellius (2026-11-03): writer B (faster, ~1,900 episodes ahead) lagged after
    t = 267048 and later continued; its next snapshot came 13 s before writer A's would have. The
    smallest-gap rule attached it to A; the episode trend must keep it on B. Real counts up to
    281482, B's continuation synthetic on its own trend."""
    a = [(252514.0, 121888), (259733.0, 125536), (267061.0, 129104), (274275.0, 130672), (281482.0, 134288)]
    b = [(252621.0, 123808), (259826.0, 127392), (267048.0, 131008),
         (274262.0, 134600), (281470.0, 138200), (288680.0, 141800), (295890.0, 145400),
         (303100.0, 149000), (310336.0, 153248)]
    rd = _run_dir(tmp_path, [a, b])
    chains = sss.chain(sss.load_snapshots(rd), 7200.0)
    got = sorted([[s['elapsed'] for s in c] for c in chains], key=len)
    assert got == [[t for t, _ in a], [t for t, _ in b]]
    assert sss.main([str(rd), '--apply']) == 0
    kept = sorted(float(q.name[2:-1]) for q in (rd / 'snapshots').glob('t_*s'))
    assert kept == [t for t, _ in b]                          # the live writer
