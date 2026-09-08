"""exp3 block D' — clairvoyant PLBE-GA floors (agents/ga, mode='clairvoyant').

One run per instance (deterministic given the CRN episodes): the GA planner in
clairvoyant mode replays each evaluation episode's exact noise and optimizes
the joint plan with the PLBE machinery (exact closure-pattern cache, XGBoost
pinball(0.2) surrogate, elimination pruning, constructive permutation seeds),
then replays the plan. Same per-episode budget and run layout as the DP/BCD
clairvoyant (block D), separate arm name `clairvoyant_ga` so both can sit in
`process_results.py` side by side.

Run:      python configs/gen_exp3_clair_ga.py
Dispatch: bash hpc/submit.sh hpc/registries/exp3_clair_ga.json 0-7   (58 h walltime)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from gen_exp3_configs import INSTANCES, _short  # noqa: E402

CLAIR_BUDGET_S = {20: 7_200, 40: 7_200, 80: 14_400, 150: 28_800}   # as block D


def _n_of(inst: str) -> int:
    return int(inst.split('ana')[1].split('_')[0])


def _arm_clairvoyant_ga(inst: str) -> dict:
    return {
        'network': 'anaheim',
        'tap_backend': 'fast',
        'seed': 42,
        'instance': f'instances/instance_{inst}.json',
        'training': {'n_episodes': 1, 'n_eval_episodes': 50, 'n_workers': 16,
                     'eval_seed': 42},
        'agent': {
            'agent_type': 'ga',
            'extra': {
                'mode': 'clairvoyant',
                'total_budget_s': CLAIR_BUDGET_S[_n_of(inst)],
                'budget_mode': 'wallclock',
                'stall_generations': 300,
                'pop_size': 32,
                'search_fidelity': 'exact',
                'search_tap_rel_gap': 0.01,
                'surrogate_quantile': 0.2,
                'surrogate_min_train': 500,
                'surrogate_retrain_interval': 1000,
                'n_constructive_seeds': 3,
                'seed_lookup': 'f1',
                'dp_n_grid': 64,
                'dp_nf_max': 12,
                'adaptive_operators': True,
                'attribution_bias': True,
                'report_bounds': True,
            },
        },
    }


def main():
    reg = []
    for inst in INSTANCES:
        cfg = _arm_clairvoyant_ga(inst)
        name = f'exp3_{_short(inst)}_clairvoyant_ga'
        cfg['run_name'] = f'exp3/{_short(inst)}_clairvoyant_ga'
        (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{name}.json', 'run_name': None,
                    'seed': None, 'block': 'D_ga'})
    out = ROOT / 'hpc' / 'registries' / 'exp3_clair_ga.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    print(f'wrote {len(reg)} configs -> {out.name}: clairvoyant_ga 0-{len(reg) - 1}')
    print(f'dispatch: bash hpc/submit.sh hpc/registries/exp3_clair_ga.json 0-{len(reg) - 1}')


if __name__ == '__main__':
    main()
