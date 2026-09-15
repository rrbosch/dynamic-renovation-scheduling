"""exp_clairvoyant -- perfect-information floors for the 8 Exp-3 instances,
on the same 5-day compute footing as the RL arms (user, 2026-09-15).

Two solvers, one run per instance each (deterministic given the CRN episodes,
eval_seed 42, 50 shared episodes on 16 workers):
  block GA  (0-7)   `clairvoyant_ga`  -- the PLBE-GA in clairvoyant mode
                    (agents/ga, XGBoost pinball(0.2) surrogate, elimination
                    pruning, permutation constructive seeds, BCD-free)
  block DP  (8-15)  `clairvoyant`     -- the DP + block-coordinate-descent solver
                    (agents/clairvoyant.py, markov-aware since a716af3)
Budget: 50 episodes / 16 workers = 4 waves, so each EPISODE gets 27 h of
wall-clock (97,200 s) -> 108 h per run + bounds, inside the 120 h walltime;
that is the 16-core x 5-day envelope of one exp3b training run. The GA also
stops on 300 stalled generations (converged); BCD stops at its coordinate
optimum (usually well before the cap at N <= 40).
Results land in results/exp_clairvoyant/<inst>_<arm>/; process them next to an
RL namespace with
  python experiments/process_results.py --namespace exp3b --baseline T
and read the floors from results/exp_clairvoyant (separate namespace by design).

Run:      python configs/gen_exp_clairvoyant.py
Dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp_clairvoyant.json 0-15
          (0-7 = GA only, 8-15 = DP/BCD only)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from gen_exp3_configs import INSTANCES, _short  # noqa: E402

NS = 'exp_clairvoyant'
EPISODE_BUDGET_S = 97_200      # 27 h per episode x 4 waves = 108 h per run (120 h walltime)


def _base(inst: str) -> dict:
    return {
        'network': 'anaheim',
        'tap_backend': 'fast',
        'seed': 42,
        'instance': f'instances/instance_{inst}.json',
        'training': {'n_episodes': 1, 'n_eval_episodes': 50, 'n_workers': 16,
                     'eval_seed': 42},
    }


def _arm_ga(inst: str) -> dict:
    cfg = _base(inst)
    cfg['agent'] = {
        'agent_type': 'ga',
        'extra': {
            'mode': 'clairvoyant',
            'total_budget_s': EPISODE_BUDGET_S,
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
    }
    return cfg


def _arm_dp(inst: str) -> dict:
    cfg = _base(inst)
    cfg['agent'] = {'agent_type': 'clairvoyant',
                    'extra': {'use_dp': True, 'time_budget_s': EPISODE_BUDGET_S}}
    return cfg


def main():
    reg = []

    def emit(inst, arm, cfg, block):
        name = f'{NS}_{_short(inst)}_{arm}'
        cfg['run_name'] = f'{NS}/{_short(inst)}_{arm}'
        (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{name}.json', 'run_name': None,
                    'seed': None, 'block': block})

    for inst in INSTANCES:
        emit(inst, 'clairvoyant_ga', _arm_ga(inst), 'GA')
    n_ga = len(reg)
    for inst in INSTANCES:
        emit(inst, 'clairvoyant', _arm_dp(inst), 'DP')
    out = ROOT / 'hpc' / 'registries' / f'{NS}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    print(f'wrote {len(reg)} configs -> {out.name}: GA 0-{n_ga - 1}, DP/BCD {n_ga}-{len(reg) - 1}; '
          f'{EPISODE_BUDGET_S / 3600:.0f} h per episode')
    print(f'dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{NS}.json 0-{len(reg) - 1}')


if __name__ == '__main__':
    main()
