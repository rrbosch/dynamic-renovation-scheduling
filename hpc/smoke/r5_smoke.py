"""R5 rollout-wrapper smoke + timing (Tier 0, 2026-12-08).

Builds the exp3 R5 wrapper (sequential MC rollout, h=5, adaptive Wilcoxon, 'policy' init)
around one base policy and runs evaluation episode 0 (phase 'evaluation', eval_seed 42) for
--steps decision epochs (0 = the whole T + tail episode), checking every executed action is
an env action in {0..3} and feasible. Prints seconds per decision epoch.

  python -P hpc/smoke/r5_smoke.py --base T        --instance bcnmixed20g [--steps 6]
  python -P hpc/smoke/r5_smoke.py --base PADC_CO_T --instance bcnmixed20g
  python -P hpc/smoke/r5_smoke.py --base heuristic --instance bcnmixed20g
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

R5 = {'rollout_selection': 'adaptive', 'p_threshold': 0.02, 'min_rollouts': 20,
      'max_rollouts': 100, 'rollout_batch': 5, 'initial_action': 'policy',
      'rollout_horizon': 5, 'action_threshold': 0.5}


def base_spec(base: str, instance: str, seed: int, ns: str) -> tuple[dict, str, str]:
    """(rollout_policy spec, network, tap backend) of one base policy."""
    if base == 'heuristic':
        bh = json.loads((ROOT / 'results' / ns / 'best_heuristic.json').read_text())[instance]
        rd = ROOT / bh['run_dir']
        cfg = json.loads((rd / 'config.json').read_text())
        params = {k: v for k, v in json.loads((rd / 'best_params.json').read_text()).items()
                  if k != 'best_value'}
        return {'agent_type': bh['heuristic'], **params}, cfg['network'], cfg['tap_backend']
    rd = ROOT / 'results' / ns / f'{instance}_{base}_s{seed}'
    sel = json.loads((rd / 'selected.json').read_text())
    cfg = json.loads((rd / 'config.json').read_text())
    load = sel['agent_path'] if sel.get('tag') != 'final_val' else str((rd / 'agent').relative_to(ROOT))
    src = ROOT / 'hpc' / 'smoke' / f'_src_{rd.name}.json'
    src.write_text(json.dumps(cfg, indent=2))          # the run's own config (never edited in place)
    return ({'agent_type': 'pretrained', 'config': str(src.relative_to(ROOT)), 'load_path': load},
            cfg['network'], cfg['tap_backend'])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--instance', default='bcnmixed20g')
    ap.add_argument('--namespace', default=None)
    ap.add_argument('--seed', type=int, default=44)
    ap.add_argument('--steps', type=int, default=6)
    a = ap.parse_args()
    ns = a.namespace or a.instance
    from experiments.configs import ExperimentConfig, build_experiment
    spec, network, backend = base_spec(a.base, a.instance, a.seed, ns)
    cfg = ExperimentConfig.from_json(json.dumps({
        'network': network, 'tap_backend': backend, 'seed': a.seed,
        'instance': f'instances/instance_{a.instance}.json',
        'run_name': f'_smoke_r5/{a.instance}_{a.base}_R5',
        'training': {'n_episodes': 0, 'n_eval_episodes': 1, 'n_workers': 1, 'eval_seed': 42,
                     'final_eval_episodes': 1, 'posthoc_eval': False},
        'agent': {'agent_type': 'sequential_rollout', 'extra': {'rollout_policy': spec, **R5}}}))
    t0 = time.time()
    env, agent, _trainer = build_experiment(cfg)
    print(f'build {time.time() - t0:.1f}s; base={type(agent.rollout_policy).__name__} '
          f'actor_arch={getattr(agent.rollout_policy, "actor_arch", "-")}', flush=True)
    env.begin_episode('evaluation', 0, 42)
    s = env.reset()
    n_steps = a.steps or (env.config.T + getattr(env, 'tail_epochs', 0))
    times, n_act, n_dev = [], 0, 0
    for t in range(n_steps):
        t1 = time.time()
        act = np.asarray(agent.act(s))
        dt = time.time() - t1
        base_act = np.asarray(agent.rollout_policy.act(s))
        feas = env.feasible_actions(s)
        assert act.shape == (env.config.n_assets,) and act.min() >= 0 and act.max() <= 3, act
        assert feas[np.arange(len(act)), act].all(), ('infeasible', t, act)
        assert base_act.max() <= 3, ('base returned a code, not an env action', base_act)
        n_act += int((act > 0).sum()); n_dev += int((act != base_act).sum())
        s, cost, _done = env.step(s, act)
        times.append(dt)
        print(f't={t:3d} {dt:7.1f}s acting={int((act > 0).sum())} '
              f'deviations_from_base={int((act != base_act).sum())} '
              f'candidates={agent.step_metrics.get("n_candidates", "?")} cost={cost / 1e6:.1f}M', flush=True)
    tt = np.array(times)
    print(f'SUMMARY base={a.base} instance={a.instance} steps={len(tt)} mean={tt.mean():.1f}s '
          f'median={np.median(tt):.1f}s max={tt.max():.1f}s actions={n_act} deviations={n_dev}')


if __name__ == '__main__':
    main()
