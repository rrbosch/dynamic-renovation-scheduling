"""Held-out evaluation of an Optuna-tuned heuristic, decoupled from the tuning run.

Rebuilds the heuristic from <optuna-dir>/best_params.json on the instance/network
recorded in <optuna-dir>/config.json and evaluates it on the shared-CRN
"evaluation" episodes (eval_seed, strict TAP tolerance), writing a standalone
eval_episodes.csv. Use when the tuning run's own held-out CSV is missing or
STALE — e.g. the 2026-08-21 exp2 re-tuning reused run dirs whose old
eval_episodes.csv was picked up by the resume logic, so the new params were
never evaluated (EXPERIMENTS.md W4).

  python experiments/eval_tuned_heuristic.py --optuna-dir results/exp2/ana20_optuna_valuedensity \
      [--n-episodes 50] [--eval-seed 42] [--workers 8]

Output: results/<run_name>/heldout/eval_episodes.csv (+ summary on stdout).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
from experiments.configs import ExperimentConfig, build_experiment
from utils.logging import write_episode_csv
from utils.metrics import cost_summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--optuna-dir', required=True)
    ap.add_argument('--n-episodes', type=int, default=50)
    ap.add_argument('--eval-seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    od = Path(args.optuna_dir)
    src = json.loads((od / 'config.json').read_text())
    params = {k: v for k, v in json.loads((od / 'best_params.json').read_text()).items()
              if k != 'best_value' and not k.startswith('_')}
    heuristic = src['agent']['extra'].get('heuristic_type', 'valuedensity')

    raw = {
        'network': src['network'], 'tap_backend': src.get('tap_backend', 'fast'),
        'seed': src.get('seed', 42), 'instance': src['instance'],
        'run_name': src['run_name'] + '/heldout',
        'training': {'n_episodes': 0, 'time_budget': 0, 'n_eval_episodes': args.n_episodes,
                     'n_workers': args.workers, 'eval_seed': args.eval_seed},
        'agent': {'agent_type': heuristic, 'extra': params},
    }
    env, agent, trainer = build_experiment(ExperimentConfig.from_json(json.dumps(raw)))
    out_dir = Path(trainer.logger.run_dir)
    print(f"{heuristic} on {src['instance']} | params {params} | eval_seed={args.eval_seed} "
          f"| TAP rel_gap={getattr(env.tap_fn, 'rel_gap_tol', 'n/a')}")
    res = trainer.evaluate(n_episodes=args.n_episodes)
    gamma = env.config.gamma
    totals = [sum(gamma ** int(s['t']) * float(s['cost']) for s in ep) for ep in res['episodes']]
    write_episode_csv(out_dir / 'eval_episodes.csv', res['episodes'])
    s = cost_summary(totals, cvar_alpha=0.1)
    print(f"held-out: n={s['n']} mean={s['mean']/1e6:,.0f}M p50={s['p50']/1e6:,.0f}M "
          f"p90={s['p90']/1e6:,.0f}M cvar10={s['cvar']/1e6:,.0f}M CV={s['cv']:.2f}")
    print(f"wrote {out_dir / 'eval_episodes.csv'}")


if __name__ == '__main__':
    main()
