"""Shared t=0 solves for GA planner configs (agents/ga/init_snapshot.py).

For a GA config with ``agent.extra.init_plan_path`` set, run that config's t=0 round
ONCE — exactly as an evaluation episode would (same env build, same root state, same
horizon, init pool = init_frac * total_budget_s) — and write the snapshot to
``init_plan_path``. Every evaluation episode of every config pointing at that file then
starts from it.

Bundles run several solves side by side (each solve is single-threaded), so one
16-core job serves up to 16 snapshots:

    python experiments/ga_init_solve.py --config configs/x.json            # one solve
    python experiments/ga_init_solve.py --bundle hpc/registries/syn1_init.json --task 0

A bundle is a JSON list of tasks; each task is {"solves": [{"config": ..., "seed": opt},
...], "procs": 16}. ``seed`` (optional) overrides the agent seed and writes to
``<init_plan_path stem>_seed<k>.pkl`` — replicate solves that measure the GA's own
run-to-run variance at t=0; they are not used by the evaluation configs.
Existing snapshots are skipped (restart-safe) unless --force.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def snapshot_path(raw: dict, seed: int | None) -> Path:
    p = Path(raw['agent']['extra']['init_plan_path'])
    if seed is not None:
        p = p.with_name(f'{p.stem}_seed{int(seed)}{p.suffix}')
    return p if p.is_absolute() else ROOT / p


def solve(config_path: str, seed: int | None = None, force: bool = False) -> dict:
    import os
    os.chdir(ROOT)
    from experiments.configs import ExperimentConfig, build_experiment
    from agents.ga.init_snapshot import export_snapshot
    raw = json.loads((ROOT / config_path).read_text(encoding='utf8'))
    ex = raw['agent']['extra']
    if raw['agent'].get('agent_type') != 'ga' or not ex.get('init_plan_path'):
        raise SystemExit(f'{config_path}: not a GA config with init_plan_path')
    out = snapshot_path(raw, seed)
    if out.exists() and not force:
        return {'config': config_path, 'out': str(out), 'skipped': True}
    raw = json.loads(json.dumps(raw))
    raw['agent']['extra']['init_plan_path'] = ''          # this run IS the solve
    if seed is not None:
        raw['seed'] = int(seed)
    raw['run_name'] = f'_ga_init_solve/{Path(config_path).stem}'
    raw.setdefault('training', {})['n_workers'] = 1
    env, agent, trainer = build_experiment(ExperimentConfig.from_json(json.dumps(raw)))
    tail = int(trainer.config.T_tail / env.config.dt)
    H = env.config.T + tail                                # = Trainer.evaluate's eval_length
    base_seed = int(trainer.eval_seed)                     # = Trainer.evaluate's key
    env.begin_episode('evaluation', 0, base_seed)
    state = env.reset()
    agent.on_episode_start('evaluation', 0, base_seed, env, H)
    t0 = time.time()
    agent.act(state)                                       # the t=0 round, full init pool
    # (init_plan_path is not part of the fingerprint, so the evaluation configs — which
    # differ from this solve only in that field — accept the snapshot)
    info = export_snapshot(agent, state, out, meta={
        'config': config_path, 'seed': raw['seed'], 'wall_s': time.time() - t0,
        'instance': raw['instance'], 'built': time.strftime('%Y-%m-%dT%H:%M:%S')})
    summary = {'config': config_path, 'out': str(out), 'seed': raw['seed'],
               'wall_s': round(time.time() - t0, 1), **info,
               'generations': agent.step_metrics.get('ga_generations')}
    out.with_suffix('.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary


def _solve_star(args):
    try:
        return solve(*args)
    except Exception as e:                                 # keep the other solves running
        import traceback
        traceback.print_exc()
        return {'config': args[0], 'error': repr(e)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--config')
    g.add_argument('--bundle')
    ap.add_argument('--task', type=int, default=None)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    if a.config:
        print(json.dumps(solve(a.config, a.seed, a.force), indent=1))
        return
    tasks = json.loads((ROOT / a.bundle).read_text(encoding='utf8'))
    task = tasks[a.task]
    jobs = [(s['config'], s.get('seed'), a.force) for s in task['solves']]
    procs = min(int(task.get('procs', 16)), len(jobs))
    print(f'[ga_init_solve] task {a.task}: {len(jobs)} solves on {procs} processes', flush=True)
    with get_context('spawn').Pool(procs) as pool:
        results = pool.map(_solve_star, jobs, chunksize=1)
    for r in results:
        print(json.dumps(r), flush=True)
    # only a failed PRIMARY solve fails the task (evaluation arrays depend on it via
    # afterok); a failed replicate (seed override) is reported but does not block them
    primary_failed = [r for (cfg, seed, _), r in zip(jobs, results) if 'error' in r and seed is None]
    if primary_failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
