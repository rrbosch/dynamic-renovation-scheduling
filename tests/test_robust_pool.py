"""training/robust_pool.py (2026-11-13): a lost worker raises instead of hanging the pool.

multiprocessing.Pool replaces a worker killed from outside (OOM killer) and waits forever for its
task; robust_imap_unordered must (a) yield every result that does arrive, (b) keep the other workers
running and replace the dead one while tasks remain, (c) raise WorkerLostError naming each lost
task at the end, (d) behave like imap_unordered when nothing fails.
"""
from __future__ import annotations

import os
import time

import pytest

from training.robust_pool import WorkerLostError, robust_imap_unordered


def _square(x):
    time.sleep(0.05)
    return x * x


def _die_on(x):
    if x == 3:
        os._exit(137)                       # what an OOM SIGKILL looks like to the parent: no answer
    time.sleep(0.05)
    return x * x


def _raise_on(x):
    if x == 2:
        raise ValueError('boom in task 2')
    return x * x


def test_normal_matches_imap_unordered():
    out = sorted(robust_imap_unordered(_square, range(7), 3))
    assert out == [x * x for x in range(7)]


def test_lost_worker_raises_after_the_others_finish():
    got = []
    t0 = time.time()
    with pytest.raises(WorkerLostError) as ei:
        for r in robust_imap_unordered(_die_on, range(8), 3, labels=[f'episode {i}' for i in range(8)]):
            got.append(r)
    assert sorted(got) == [x * x for x in range(8) if x != 3]     # replacement worker ran the rest
    assert [lab for lab, _ in ei.value.failures] == ['episode 3']
    assert 'exit code 137' in ei.value.failures[0][1]
    assert time.time() - t0 < 60                                   # no hang


def test_task_exception_is_collected_with_traceback():
    got = []
    with pytest.raises(WorkerLostError) as ei:
        for r in robust_imap_unordered(_raise_on, range(5), 2):
            got.append(r)
    assert sorted(got) == [0, 1, 9, 16]
    lab, why = ei.value.failures[0]
    assert lab == 2 and 'ValueError: boom in task 2' in why


def test_more_workers_than_tasks_and_empty():
    assert sorted(robust_imap_unordered(_square, [4, 5], 8)) == [16, 25]
    assert list(robust_imap_unordered(_square, [], 4)) == []


def test_trainer_evaluate_parallel_equals_serial():
    """Trainer.evaluate through the robust pool: same per-episode CSV rows as the serial path."""
    import csv
    import json
    import shutil
    import uuid
    from pathlib import Path
    from experiments.configs import ExperimentConfig, build_experiment
    root = Path(__file__).resolve().parent.parent
    inst = root / 'instances' / 'synthesis' / 'instance_syn_bcn20_gamma_cv50_dur40.json'
    if not inst.exists():
        pytest.skip('synthesis duration ladder not generated')
    rows = {}
    for w in (1, 3):
        name = f'_test/robust_pool_{uuid.uuid4().hex[:8]}'
        cfg = {'network': 'barcelona', 'tap_backend': 'null', 'seed': 42,
               'instance': inst.relative_to(root).as_posix(), 'run_name': name,
               'training': {'n_episodes': 1, 'n_eval_episodes': 4, 'final_eval_episodes': 4,
                            'n_workers': w, 'eval_seed': 42},
               'agent': {'agent_type': 'reactive', 'extra': {}}}
        try:
            env, agent, trainer = build_experiment(ExperimentConfig.from_json(json.dumps(cfg)))
            res = trainer.evaluate(4, save_episodes=True)
            with open(root / 'results' / name / 'eval_episodes.csv', newline='') as f:
                rows[w] = sorted(csv.reader(f))
            rows[f'cost{w}'] = res['mean_cost']
        finally:
            shutil.rmtree(root / 'results' / name, ignore_errors=True)
    assert rows[1] == rows[3]
    assert rows['cost1'] == rows['cost3']
