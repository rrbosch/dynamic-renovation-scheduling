"""hpc/resume_missing_eval.py (2026-11-02): fills exactly the missing episode ids of a run.

Trainer.evaluate(resume=True) reruns ids c..n-1 after c completed episodes, which is wrong when a
walltime kill left holes (parallel episodes finish out of order). The driver must (a) run only the
missing ids, (b) reproduce the shared-CRN episodes bit for bit, and (c) keep both CSVs aligned.
Cheap setup: reactive heuristic on a bcn20 duration-ladder instance with the null TAP.
"""
from __future__ import annotations

import csv
import json
import shutil
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
INST = ROOT / 'instances' / 'synthesis' / 'instance_syn_bcn20_gamma_cv50_dur40.json'


def _rows(p: Path) -> dict[int, list[list[str]]]:
    out: dict[int, list[list[str]]] = {}
    with open(p, newline='') as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            out.setdefault(int(row[0]), []).append(row)
    return out


def _drop(p: Path, drop: set[int]) -> None:
    with open(p, newline='') as f:
        rows = list(csv.reader(f))
    with open(p, 'w', newline='') as f:
        csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if int(r[0]) not in drop])


@pytest.mark.skipif(not INST.exists(), reason='synthesis duration ladder not generated')
@pytest.mark.parametrize('workers', [1, 3])
def test_resume_fills_holes_bit_identically(tmp_path, workers):
    from hpc.resume_missing_eval import main, present_episodes
    name = f'_test/resume_{uuid.uuid4().hex[:8]}'
    cfg = {'network': 'barcelona', 'tap_backend': 'null', 'seed': 42,
           'instance': str(INST.relative_to(ROOT)).replace('\\', '/'), 'run_name': name,
           'training': {'n_episodes': 1, 'n_eval_episodes': 5, 'final_eval_episodes': 5,
                        'n_workers': workers, 'eval_seed': 42},
           'agent': {'agent_type': 'reactive', 'extra': {}}}
    cp = tmp_path / 'cfg.json'
    cp.write_text(json.dumps(cfg), encoding='utf8')
    run_dir = ROOT / 'results' / name
    try:
        main(['--config', str(cp)])                          # from empty: runs 0..4
        assert present_episodes(run_dir) == set(range(5))
        full = _rows(run_dir / 'eval_episodes.csv')
        _drop(run_dir / 'eval_episodes.csv', {0, 2, 3})
        if (run_dir / 'agent_metrics.csv').exists():
            _drop(run_dir / 'agent_metrics.csv', {0, 2, 3})
        main(['--config', str(cp)])                          # refills exactly 0, 2, 3
        again = _rows(run_dir / 'eval_episodes.csv')
        assert sorted(again) == list(range(5))
        assert all(len(again[e]) == len(full[e]) for e in range(5))     # no duplicates
        for e in range(5):
            assert again[e] == full[e], f'episode {e} not reproduced'
        main(['--config', str(cp)])                          # complete: no-op
        assert _rows(run_dir / 'eval_episodes.csv') == again
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
