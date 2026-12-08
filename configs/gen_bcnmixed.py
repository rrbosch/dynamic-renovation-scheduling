"""bcnmixed: the exp5-perasset PADC arms, the tuned heuristics and the DP floor on the BcnMixed family (2026-11-11).

Why (RL Paper/notes/exp5-perasset+heuristics-results-2026-11-08.md §6-§8): on the bcn family the tuned best
heuristic sits at 1.14-1.20x the DP floor, so PADC can only tie it. The route-coverage asset rule suppresses
closure coupling. MIXED (assets picked greedily on |pair excess| in EUR, brick screen: no zone-cut pair,
pair q <= 5) opens the gap to 1.60x, and the worst of 40 d_init shuffles to 1.85-1.95x at N = 20 (local screen,
test episodes 0-2). Robbert (2026-11-11): "Prep a suite of arms to test on the worst mixed shuffle, which we'll
now dub BcnMixed. Also make a 40 and 80 asset version."

Instances (instances/instance_bcnmixed{20,40,80}_mk.json): MIXED grown to N (nested sets: BcnMixed20 is the
first 20 links of BcnMixed40, which is the first 40 of BcnMixed80), gen_bcn_instances.build_instance(N, set,
markov=True) (lengths, costs and d_init multiset of bcnN_mk), risk rule #15 recomputed, structural audit PASS.
d_init = the worst of 40 candidates (own partner-together permutation + 39 random permutations, perm seed 0),
scored by a fixed, untuned netconcurrency (the exp5 bcnN_mk best parameters) over 10 'shuffle_search' episodes.
Build scripts and screens: RL Paper/notes/coupling_sets_2026-11-09/ (scripts/build_bcnmixed.py,
scripts/shuffle_search.py).

Entries (namespace bcnmixed, seeds 42-43 = classification, seed policy 2026-10-13):
   0-2    DP/BCD clairvoyant floor (exp5 settings: 27 h per episode, 16 workers)
   3-20   PADC_T, PADC_CO_T, PADC_TS_T  (exp5-perasset arms, exactly) x 3 instances x seeds 42-43, seed-major
   21-44  8 heuristics x 3 instances (exp5-heuristics protocol #23: 24 h Optuna, 4 h early stop, 30 tuning
          episodes, validation = eval_seed + 1000 x 10 episodes, test = 50 shared-CRN episodes)
   45-50  T (optional): the exp5 flat-actor anchor, for --baseline T

Heuristic TAP: the strict default (1e-3) throughout -- no training.tap_rel_gap. With the exp5-heuristics setting
(TAP built at 1e-2, evaluated at 1e-3) the env keeps the no-closure travel baseline from construction and every
step misses 1.395 M EUR (the 2026-11-08 bug, fix pending); one tolerance throughout cannot carry that offset.
The price is slower tuning (fewer Optuna trials). PPO arms and floors are exactly as in exp5 / exp5-perasset.

Run:      python configs/gen_bcnmixed.py [--budget-hours 110]
Dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/bcnmixed.json 0-20      (floors + PADC arms)
          WALLTIME=36:00:00  bash hpc/submit.sh hpc/registries/bcnmixed.json 21-44     (heuristics)
          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/bcnmixed.json 45-50     (T, optional)
Process:  python experiments/select_best_heuristic.py --namespace bcnmixed
          python experiments/process_results.py --namespace bcnmixed --baseline T --policy selected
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
import gen_exp5 as _g5                                            # noqa: E402
import gen_exp5_perasset as _gp                                   # noqa: E402
import gen_exp5_heuristics as _gh                                 # noqa: E402

NS = 'bcnmixed'
PREFIX = 'bcnm'
INSTANCES = ('bcnmixed20_mk', 'bcnmixed40_mk', 'bcnmixed80_mk')
SEEDS = (42, 43)
PADC_ARMS = ('PADC_T', 'PADC_CO_T', 'PADC_TS_T')
FLOOR_EPISODE_S = 97200                    # = exp5 floors (27 h per episode)


def _verify_instances():
    """Refuse instances that are not the audited BcnMixed markov family."""
    from experiments.instance_audit import structural_audit
    for inst in INSTANCES:
        p = ROOT / 'instances' / f'instance_{inst}.json'
        if not p.exists():
            raise SystemExit(f'missing {p.relative_to(ROOT)}')
        d = json.loads(p.read_text())
        problems = []
        if d.get('network') != _g5.NETWORK:
            problems.append(f"network={d.get('network')!r}")
        if d.get('dynamics') != 'markov':
            problems.append(f"dynamics={d.get('dynamics')!r}")
        if d.get('risk_base_per_asset') is None or d.get('risk_rule') is None:
            problems.append('no per-asset risk rule')
        com = d.get('comments') or {}
        if com.get('maint_cost_scale') != _g5.MAINT_COST_SCALE:
            problems.append(f"maint_cost_scale={com.get('maint_cost_scale')}")
        if not str(com.get('suite', '')).startswith('BcnMixed'):
            problems.append(f"suite={com.get('suite')!r}")
        if 'worst of' not in str(com.get('d_init_rule', '')):
            problems.append('d_init is not the worst shuffle')
        rep = structural_audit(p)
        fails = [c['check'] for c in rep.checks if c['status'] == 'FAIL']
        if fails:
            problems.append(f'structural audit FAIL: {fails}')
        if problems:
            raise SystemExit(f'{p.name}: ' + '; '.join(problems))


def _rename(cfg: dict, run_name: str) -> dict:
    cfg['run_name'] = run_name
    return cfg


def padc_config(inst: str, arm: str, seed: int, budget_s: int) -> dict:
    return _rename(_gp.arm_config(inst, arm, seed, budget_s), f'{NS}/{inst}_{arm}_s{seed}')


def t_config(inst: str, seed: int, budget_s: int) -> dict:
    return _rename(_g5.ladder_config(inst, 'T', seed, budget_s), f'{NS}/{inst}_T_s{seed}')


def heuristic_config(inst: str, heuristic: str) -> dict:
    cfg = _gh.heuristic_config(inst, heuristic, 24 * 3600, 4 * 3600, run_name=f'{NS}/{inst}_{heuristic}')
    cfg['training'].pop('tap_rel_gap', None)        # strict TAP throughout (see docstring)
    return cfg


def floor_config(inst: str) -> dict:
    return _rename(_g5.floor_config(inst, 'clairvoyant', FLOOR_EPISODE_S), f'{NS}/{inst}_clairvoyant')


def build(budget_s: int) -> list[tuple[str, dict, str]]:
    out = [(f'{PREFIX}_{inst}_clairvoyant', floor_config(inst), 'floor') for inst in INSTANCES]
    out += [(f'{PREFIX}_{inst}_{arm}_s{s}', padc_config(inst, arm, s, budget_s), arm)
            for s in SEEDS for inst in INSTANCES for arm in PADC_ARMS]
    out += [(f'{PREFIX}_{inst}_{h}', heuristic_config(inst, h), 'heuristic')
            for inst in INSTANCES for h in _gh.HEURISTICS]
    out += [(f'{PREFIX}_{inst}_T_s{s}', t_config(inst, s, budget_s), 'T') for s in SEEDS for inst in INSTANCES]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--budget-hours', type=float, default=110.0)
    a = ap.parse_args()
    _verify_instances()
    entries = build(int(round(a.budget_hours * 3600)))
    reg = []
    for stem, cfg, block in entries:
        (HERE / f'{stem}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{stem}.json', 'run_name': None, 'seed': None, 'block': block})
    out = ROOT / 'hpc' / 'registries' / f'{NS}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    for i, (stem, _c, block) in enumerate(entries):
        print(f'{i:3d}  {block:10s} {stem}')
    n120 = sum(1 for _s, _c, b in entries if b != 'heuristic')
    n36 = len(entries) - n120
    print(f'wrote {len(entries)} configs -> {out.relative_to(ROOT)} ({a.budget_hours:.0f} h PPO budget; '
          f'~{(n120 * 120 + n36 * 36) * 16 / 1000:.0f}k SBU, of which T {6 * 120 * 16 / 1000:.1f}k)')


if __name__ == '__main__':
    main()
