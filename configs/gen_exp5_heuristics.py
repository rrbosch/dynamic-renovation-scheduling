"""exp5-heuristics: Optuna-tuned heuristic baselines on the Barcelona markov instances (2026-10-21).

Why (RL Paper/PAPER_PLAN.md decisions #22-#23): the paper reports one "best heuristic" per
instance next to the perfect-information floor. A range of heuristics is tuned on every exp5
instance; the best one is SELECTED on the validation episodes (eval_seed + 1000, 10 episodes,
the PPO selection rule of decision #14) and REPORTED on the 50 test episodes (eval_seed 42,
the exp5 ladder's CRN episodes) -- never chosen on the test episodes.

Heuristics = every tunable `optuna_heuristic` type in experiments/configs.py: reactive, paced,
reactiveperasset, leadtime, netconcurrency, holding, valuedensity, worstfirst (default
parameter spaces). One tuning seed per (instance, heuristic): Optuna's TPE + Wilcoxon pruner on
30 shared-CRN tuning episodes at the training TAP gap 1e-2; validation and test passes at the
strict gap (OptunaHeuristicTrainer.evaluate restores 1e-3). Network/TAP exactly as exp5
(barcelona, Algorithm B). The tuner is single-process, so each task uses 1 of its 16 cores.

Run:      python configs/gen_exp5_heuristics.py [--budget-hours 24] [--early-stop-hours 4]
Dispatch: WALLTIME=36:00:00 bash hpc/submit.sh hpc/registries/exp5_heuristics.json 0-23
Select:   python experiments/select_best_heuristic.py --namespace exp5_heuristics
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from gen_exp5 import INSTANCES_5, NETWORK, TAP_BACKEND, _verify_instances   # noqa: E402

NS = 'exp5_heuristics'
PREFIX = 'exp5h'
SEED = 42                      # = exp5 eval_seed: the tuned heuristic's test pass uses its CRN episodes
HEURISTICS = ('reactive', 'paced', 'reactiveperasset', 'leadtime',
              'netconcurrency', 'holding', 'valuedensity', 'worstfirst')
N_TUNING_EPISODES = 30
N_VALIDATION = 10              # decision #14 / #23: eval_seed + 1000, 10 episodes
N_TEST = 50


def heuristic_config(inst: str, heuristic: str, budget_s: int, early_s: int,
                     n_tune: int = N_TUNING_EPISODES, n_val: int = N_VALIDATION,
                     n_test: int = N_TEST, run_name: str | None = None) -> dict:
    return {
        'network': NETWORK,
        'tap_backend': TAP_BACKEND,
        'seed': SEED,
        'instance': f'instances/instance_{inst}.json',
        'training': {
            'time_budget': budget_s,
            'early_stopping_seconds': early_s,
            'n_workers': 1,
            'eval_seed': SEED,
            'tap_rel_gap': 0.01,
            'tap_cache_size': 50000,
            'final_eval_episodes': n_test,
            'validation_eval_episodes': n_val,
            'validation_seed_offset': 1000,
        },
        'agent': {
            'agent_type': 'optuna_heuristic',
            'extra': {'heuristic_type': heuristic, 'n_tuning_episodes': n_tune},
        },
        'run_name': run_name or f'{NS}/{inst}_{heuristic}',
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--budget-hours', type=float, default=24.0)
    ap.add_argument('--early-stop-hours', type=float, default=4.0)
    a = ap.parse_args()
    _verify_instances()
    budget_s, early_s = int(round(a.budget_hours * 3600)), int(round(a.early_stop_hours * 3600))
    reg = []
    for inst in INSTANCES_5:
        for h in HEURISTICS:
            stem = f'{PREFIX}_{inst}_{h}'
            cfg = heuristic_config(inst, h, budget_s, early_s)
            (HERE / f'{stem}.json').write_text(json.dumps(cfg, indent=2) + '\n')
            reg.append({'config': f'configs/{stem}.json', 'run_name': None, 'seed': None, 'block': h})
    out = ROOT / 'hpc' / 'registries' / f'{NS}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    print(f'wrote {len(reg)} configs -> {out.name} ({len(HEURISTICS)} heuristics x '
          f'{len(INSTANCES_5)} instances; {a.budget_hours:.0f} h tuning, early stop {a.early_stop_hours:.0f} h)')
    print(f'dispatch: WALLTIME=36:00:00 bash hpc/submit.sh hpc/registries/{out.name} 0-{len(reg) - 1}')
    print(f'select:   python experiments/select_best_heuristic.py --namespace {NS}')


if __name__ == '__main__':
    main()
