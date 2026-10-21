"""exp5: the PPO ablation ladder on the Barcelona markov instances, symlog base (2026-10-20).

Why (RL Paper/notes/exp4-collapse-results-2026-10-18.md, PAPER_PLAN decisions #18-#21):
exp4-collapse showed that the N >= 40 PPO collapse is a reward-scale / heavy-tail problem and
that the symlog training reward fixes it without instance knowledge (2.3-2.9x the DP floor at
N = 40, both seeds); the Anaheim instances also carried a structural cut artefact. exp5 reruns
the ablation ladder on the new Barcelona family (decision #21: route-coverage assets, hub
screen, maintenance cost scale 0.37 so travel > maintenance > risk) with symlog in every arm.
Robbert (2026-10-20): markov twins only for now (bcn20_mk, bcn40_mk, bcn80_mk).

Ladder arms = protocol v2 exactly as exp4_arteries (gen_exp4_arteries.ARMS: T, HT_PT_T,
HT_PT_TS_T, TS_T, CV_T with the critic-EV gate, CVTS_T) + `training.reward_transform = 'symlog'`
(training reward -symlog(cost / mean c_ren); evaluation, selection and every logged cost stay
in euros; the heuristic-driven PT collection and the curriculum plateau signals read the same
transformed reward). Network key 'barcelona' (env/network.load_barcelona). 110 h training in a
120 h walltime, in-job post-hoc with validation selection (decision #14).

Seeds: 5 (42-46; paper-table protocol, seed policy 2026-10-13). The registry is ordered
SEED-major, so indices 0-35 are seeds 42-43 on all instances and arms (a 2-seed pilot that is
classification-grade on its own) and 36-89 add seeds 44-46.

TAP backend: 'algb' (Algorithm B, warm-started bushes; 2026-10-21) for ladder and floors.

Floors = gen_exp_clairvoyant's two solvers (PLBE-GA clairvoyant, DP/BCD, markov-aware) per
instance, 27 h per episode (the 16-core x 5-day envelope). Barcelona's TAP is ~10x Anaheim's
per solve (0.5-0.9 s warm at gap 1e-2 on the laptop), so the same budget buys fewer solver
iterations: read the GA/DP pair as the floor bracket, not as converged optima, at N = 80.

Run:      python configs/gen_exp5.py [--budget-hours 110] [--episode-hours 27] [--seeds 5]
Dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp5_clairvoyant.json 0-5
          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp5_ladder.json 0-35    (pilot: seeds 42-43)
          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp5_ladder.json 36-89   (seeds 44-46)
Process:  python experiments/process_results.py --namespace exp5 --baseline T --policy selected
          python experiments/process_results.py --namespace exp5_clairvoyant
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
from gen_exp3_configs import SEEDS                                # noqa: E402
from gen_exp3b_configs import _check_v2                           # noqa: E402
import gen_exp3b_configs as _g3b                                  # noqa: E402
import gen_exp_clairvoyant as _gcl                                # noqa: E402
from gen_exp4_arteries import ARMS as LADDER_ARMS                 # noqa: E402

NS = 'exp5'
NS_CL = 'exp5_clairvoyant'
PREFIX = 'exp5'
NETWORK = 'barcelona'
INSTANCES_5 = ('bcn20_mk', 'bcn40_mk', 'bcn80_mk')
REWARD_TRANSFORM = 'symlog'
# 2026-10-21 (Robbert): Algorithm B TAP (env/tap_algb.py, commit 15d6956) for every exp5 run. The
# Frank-Wolfe FastTAP gave ~170 s per episode per worker on bcn20 (smoke), i.e. 35-45k episodes in
# 110 h on 16 cores, against the 64k-175k exp4's ana20 T needed to get below 1.5x the floor;
# Algorithm B is 10x faster per solve at the training gap and 27x at the evaluation gap (bcn80,
# same equilibrium). Every caller reaches the solver through make_tap + set_rel_gap.
TAP_BACKEND = 'algb'
MAINT_COST_SCALE = 0.37            # must match configs/gen_bcn_instances.py (verified per instance)


def _barcelona(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg['network'] = NETWORK
    cfg['tap_backend'] = TAP_BACKEND
    return cfg


def ladder_config(inst: str, arm: str, seed: int, budget_s: int) -> dict:
    fn = dict(LADDER_ARMS)[arm]
    cfg = _barcelona(fn(inst, seed))
    tr = cfg['training']
    tr['reward_transform'] = REWARD_TRANSFORM
    tr['time_budget'] = budget_s
    tr['posthoc_select_on_validation'] = True
    _g3b.BUDGET_S = budget_s
    _check_v2(cfg, arm)
    cfg['run_name'] = f'{NS}/{inst}_{arm}_s{seed}'
    return cfg


def floor_config(inst: str, solver: str, episode_s: int) -> dict:
    _gcl.EPISODE_BUDGET_S = episode_s
    cfg = _barcelona(_gcl._arm_ga(inst) if solver == 'clairvoyant_ga' else _gcl._arm_dp(inst))
    cfg['run_name'] = f'{NS_CL}/{inst}_{solver}'
    return cfg


def _verify_instances():
    """Refuse instances that are not the audited Barcelona markov ladder."""
    from experiments.instance_audit import structural_audit
    for inst in INSTANCES_5:
        p = ROOT / 'instances' / f'instance_{inst}.json'
        d = json.loads(p.read_text())
        problems = []
        if d.get('network') != NETWORK:
            problems.append(f"network={d.get('network')!r}")
        if d.get('dynamics') != 'markov':
            problems.append(f"dynamics={d.get('dynamics')!r}")
        if d.get('risk_base_per_asset') is None or d.get('risk_rule') is None:
            problems.append('no per-asset risk rule (run experiments/apply_risk_rule.py)')
        if (d.get('comments') or {}).get('maint_cost_scale') != MAINT_COST_SCALE:
            problems.append(f"maint_cost_scale={(d.get('comments') or {}).get('maint_cost_scale')}")
        rep = structural_audit(p)
        fails = [c['check'] for c in rep.checks if c['status'] == 'FAIL']
        if fails:
            problems.append(f'structural audit FAIL: {fails}')
        if problems:
            raise SystemExit(f'{p.name}: ' + '; '.join(problems) +
                             ' -- regenerate with configs/gen_bcn_instances.py')


def build(budget_s: int, episode_s: int, seeds=SEEDS):
    """(ladder entries, floor entries): lists of (config stem, config dict, block)."""
    ladder = []
    for seed in seeds:                         # seed-major: 0-35 = seeds 42-43 (pilot)
        for inst in INSTANCES_5:
            for arm, _fn in LADDER_ARMS:
                ladder.append((f'{PREFIX}_{inst}_{arm}_s{seed}',
                               ladder_config(inst, arm, seed, budget_s), arm))
    floors = []
    for solver, block in (('clairvoyant_ga', 'GA'), ('clairvoyant', 'DP')):
        for inst in INSTANCES_5:
            floors.append((f'{PREFIX}_{inst}_{solver}', floor_config(inst, solver, episode_s), block))
    return ladder, floors


def _write(entries, registry: str) -> Path:
    reg = []
    for stem, cfg, block in entries:
        (HERE / f'{stem}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{stem}.json', 'run_name': None, 'seed': None, 'block': block})
    out = ROOT / 'hpc' / 'registries' / registry
    out.write_text(json.dumps(reg, indent=1) + '\n')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--budget-hours', type=float, default=110.0)
    ap.add_argument('--episode-hours', type=float, default=27.0)
    ap.add_argument('--seeds', type=int, default=len(SEEDS), help=f'first k of {SEEDS}')
    a = ap.parse_args()
    _verify_instances()
    budget_s, episode_s = int(round(a.budget_hours * 3600)), int(round(a.episode_hours * 3600))
    ladder, floors = build(budget_s, episode_s, SEEDS[:a.seeds])
    out_l = _write(ladder, f'{NS}_ladder.json')
    out_f = _write(floors, f'{NS_CL}.json')
    n_l, n_f = len(ladder), len(floors)
    per_seed = len(INSTANCES_5) * len(LADDER_ARMS)
    print(f'wrote {n_l} ladder configs -> {out_l.name} ({"/".join(a for a, _ in LADDER_ARMS)} + symlog '
          f'x {len(INSTANCES_5)} instances x {a.seeds} seeds; {a.budget_hours:.0f} h budget in 120 h; '
          f'~{n_l * 120 * 16 / 1000:.0f}k SBU)')
    print(f'wrote {n_f} floor configs -> {out_f.name} (GA 0-{len(INSTANCES_5) - 1}, DP/BCD '
          f'{len(INSTANCES_5)}-{n_f - 1}; {a.episode_hours:.0f} h per episode; ~{n_f * 120 * 16 / 1000:.0f}k SBU)')
    print(f'dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{out_f.name} 0-{n_f - 1}')
    if a.seeds > 2:
        print(f'          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{out_l.name} 0-{2 * per_seed - 1}'
              f'   (pilot: seeds {SEEDS[0]}-{SEEDS[1]})')
        print(f'          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{out_l.name} {2 * per_seed}-{n_l - 1}')
    else:
        print(f'          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{out_l.name} 0-{n_l - 1}')
    print(f'process:  python experiments/process_results.py --namespace {NS} --baseline T --policy selected')


if __name__ == '__main__':
    main()
