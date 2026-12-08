"""sf20-padc: the best exp5-perasset arm on Sioux Falls sf20, against heuristics re-tuned on the same code (2026-11-08).

Why (RL Paper/notes/exp5-perasset+heuristics-results-2026-11-08.md): on Barcelona the per-asset actor + per-asset
critic (PADC) closes the flat-actor gap (1.14-1.21x the floor) but only TIES the tuned best heuristic, because
the tuned heuristics sit at 1.14-1.20x the floor there - little headroom. sf20 is the instance with the largest
measured heuristic-floor gap (valuedensity 4,012 M vs the DP floor 1,659 M = 2.42x; flat PPO with a surrogate
curriculum reached 2,936 M, the round-5 portfolio 2,450 M). Question: does PADC beat the tuned heuristics where
there is room to beat them?

Instance: instances/instance_sf20.json as it is (Gamma dynamics, traffic_cost_factor 1, scalar risk base - the
instance the 2.42x gap was measured on; the archived tuned heuristics replay on today's code within 0-1.4 % per
episode, 2026-11-08). NOT the paper's current cost model (no per-asset risk rule #15, tcf 1 instead of 10).

Entries (namespace sf20_padc, seeds 42-43 = classification, seed policy 2026-10-13):
   0-1   PADC_CO_T   exp5-perasset PADC_CO_T (best arm at bcn40 and bcn80): per-asset actor with the coordination
                     step, per-asset critic, linear reward
   2-9   8 heuristics (exp5-heuristics protocol #23: 24 h Optuna with a 4 h early stop, 30 tuning episodes,
                     validation = eval_seed + 1000 x 10 episodes, test = 50 shared-CRN episodes)
  10     DP/BCD clairvoyant floor (exp5 settings: 27 h per episode, 16 workers)
  11-12  PADC_T      (optional) best arm at bcn20 (N = 20, the only PADC variant run at that size)

TAP: 'fast' (the backend the archived sf20 runs used) at its default strict tolerance everywhere - no
train_tap_rel_gap, no tap_rel_gap. Sioux Falls solves take milliseconds, and a TAP built at one tolerance and
then loosened or tightened leaves the no-closure travel baseline at the construction tolerance (the exp5-heuristics
bug, 1.395 M EUR/step on Barcelona); with one tolerance throughout it cannot occur.

Run:      python configs/gen_sf20_padc.py [--budget-hours 110]
Dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/sf20_padc.json 0-1     (PADC_CO_T)
          WALLTIME=36:00:00  bash hpc/submit.sh hpc/registries/sf20_padc.json 2-9     (heuristics)
          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/sf20_padc.json 10      (floor)
          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/sf20_padc.json 11-12   (PADC_T, optional)
Process:  python experiments/select_best_heuristic.py --namespace sf20_padc
          python experiments/process_results.py --namespace sf20_padc --policy selected
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import gen_exp5_perasset as _gp                                   # noqa: E402
import gen_exp5_heuristics as _gh                                 # noqa: E402

NS = 'sf20_padc'
PREFIX = 'sf20p'
INST = 'sf20'
NETWORK = 'sioux_falls'
TAP_BACKEND = 'fast'
SEEDS = (42, 43)
FLOOR_EPISODE_S = 97200                    # = exp5 floors (27 h per episode)


def _to_sf20(cfg: dict, run_name: str) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg['network'] = NETWORK
    cfg['tap_backend'] = TAP_BACKEND
    cfg['instance'] = f'instances/instance_{INST}.json'
    tr = cfg['training']
    for k in ('train_tap_rel_gap', 'tap_rel_gap'):  # one strict tolerance throughout (see docstring)
        tr.pop(k, None)
    cfg['run_name'] = run_name
    return cfg


def ppo_config(arm: str, seed: int, budget_s: int) -> dict:
    base = _gp.arm_config('bcn20_mk', arm, seed, budget_s)       # the exp5-perasset arm, exactly
    return _to_sf20(base, f'{NS}/{INST}_{arm}_s{seed}')


def heuristic_config(heuristic: str) -> dict:
    base = _gh.heuristic_config('bcn20_mk', heuristic, 24 * 3600, 4 * 3600)
    return _to_sf20(base, f'{NS}/{INST}_{heuristic}')


def floor_config() -> dict:
    return {'network': NETWORK, 'tap_backend': TAP_BACKEND, 'seed': 42,
            'instance': f'instances/instance_{INST}.json',
            'training': {'n_episodes': 1, 'n_eval_episodes': 50, 'n_workers': 16, 'eval_seed': 42},
            'agent': {'agent_type': 'clairvoyant', 'extra': {'use_dp': True, 'time_budget_s': FLOOR_EPISODE_S}},
            'run_name': f'{NS}/{INST}_clairvoyant'}


def build(budget_s: int) -> list[tuple[str, dict, str]]:
    out = [(f'{PREFIX}_{INST}_PADC_CO_T_s{s}', ppo_config('PADC_CO_T', s, budget_s), 'PADC_CO_T') for s in SEEDS]
    out += [(f'{PREFIX}_{INST}_{h}', heuristic_config(h), 'heuristic') for h in _gh.HEURISTICS]
    out += [(f'{PREFIX}_{INST}_clairvoyant', floor_config(), 'floor')]
    out += [(f'{PREFIX}_{INST}_PADC_T_s{s}', ppo_config('PADC_T', s, budget_s), 'PADC_T') for s in SEEDS]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--budget-hours', type=float, default=110.0)
    a = ap.parse_args()
    entries = build(int(round(a.budget_hours * 3600)))
    reg = []
    for stem, cfg, block in entries:
        (HERE / f'{stem}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{stem}.json', 'run_name': None, 'seed': None, 'block': block})
    out = ROOT / 'hpc' / 'registries' / f'{NS}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    for i, (stem, _c, block) in enumerate(entries):
        print(f'{i:3d}  {block:10s} {stem}')
    print(f'wrote {len(entries)} configs -> {out.relative_to(ROOT)} ({a.budget_hours:.0f} h PPO budget)')


if __name__ == '__main__':
    main()
