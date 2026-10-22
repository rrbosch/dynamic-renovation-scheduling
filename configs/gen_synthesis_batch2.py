"""syn2 — re-optimization methods on the ana20 lifespan-CV ladders (Robbert, 2026-10-18).

Arms, named [method][interval | E] (13 per instance, 10 instances):
    S                static plan, never re-optimized (reference)
    GA1 GA2 GA5 GAE  a GA round every 1 / 2 / 5 epochs, or on the event trigger
    CD1 CD2 CD5 CDE  per-asset coordinate descent (random order) as the round
    GCD1 … GCDE      greedy coordinate descent (worst asset first, restart after every accepted column)
E = syn1's E3 rung: a free asset at condition >= theta crosses a 1/K band, theta = top-3 bands.

Common to every arm (2026-10-18 rules):
  * pattern prices inside the per-asset DPs (seeds and descent): PLBE's F2 pricing surrogate
    behind a deployment gate — exact TAP solves until the surrogate's rolling out-of-sample MAPE
    is below 25 %, the surrogate after (`seed_lookup`/`cd_lookup='gated'`); no F1.
  * analytical mode throughout — the fitness is the exact expected cost; the descent's and the
    seeds' per-asset DPs are analytical too (analytical_dp.AnalyticalProposer: renovate-only
    column minimising the asset's expected cost given the others' closure classes). No
    certainty-equivalent path anywhere.
  * ONE shared t=0 solve per instance (24 h pool, GA + no polish), loaded by all 13 arms — S too
    (init_frac 0.5 with its re-opt pool unused), so every arm executes the same plan at t = 0.
  * method-independent stopping: a round ends once the plan has not changed for `--stall-minutes`
    (GA: no strict improvement of the best plan; descent: no accepted column), or when the descent
    has exhausted its neighbours (a full pass accepts nothing), or at the round's budget share.
    `stall_generations` = 0. Budget per episode: 24 h t=0 (shared) + 24 h re-opt pool,
    proportional per-round shares (the allocation axis was inert in syn1).
  * 16 shared-CRN episodes (eval_seed 42) per run, resumable; S 50.

Registries: hpc/registries/syn2_init.json (bundle: 10 solves in one 16-core task) and
hpc/registries/syn2.json (130 runs, results/syn2/).
Run:      python configs/gen_synthesis_batch2.py [--episodes 16] [--budget-hours 48] [--stall-minutes 10]
Dispatch: INIT=$(sbatch --parsable --time=27:00:00 --job-name=rl_syn2_init --array=0 hpc/submit_ga_init.sh hpc/registries/syn2_init.json)
          sbatch --dependency=afterok:${INIT}_0 --time=29:00:00 --job-name=rl_syn2 --array=0-129 hpc/submit_array.sh hpc/registries/syn2.json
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
from gen_synthesis_batch import (GA_COMMON, LADDER, REPLICATE_INSTANCES, REPLICATE_SEEDS,   # noqa: E402
                                 STATIC_EPISODES, THETA_EPS, _eval_base, _verify, instances)

NS = 'syn2'
METHODS = (('GA', 'ga'), ('CD', 'cd'), ('GCD', 'gcd'))
INTERVALS = (1, 2, 5)
EVENT_TOP = 3                      # syn1's E3 rung (top-3 condition bands): best event arm in syn1


def init_path(inst: str) -> str:
    return f'results/{NS}_init/{inst.replace("syn_", "")}_init24h.pkl'


def arms(inst: str, ladder: dict, budget_s: int, stall_s: float) -> list[tuple[str, dict]]:
    base = {**GA_COMMON, 'mode': 'analytical', 'total_budget_s': budget_s, 'init_frac': 0.5,
            'budget_alloc': 'proportional', 'init_plan_path': init_path(inst),
            'stall_generations': 0, 'stall_seconds': stall_s,
            'cd_sweeps': 10, 'cd_polish': False, 'cd_order': 'degradation',
            'seed_lookup': 'gated', 'cd_lookup': 'gated', 'surrogate_gate_mape': 0.25}
    rung = {r['n_top']: r for r in ladder['instances'][f'instance_{inst}']['rungs']}[EVENT_TOP]
    K = int(rung['K']); theta, band = (K - EVENT_TOP) / K - THETA_EPS, 1.0 / K
    out = [('S', {**base, 'reopt_method': 'ga', 'reopt_policy': 'periodic', 'reopt_every': 100_000})]
    for name, method in METHODS:
        for k in INTERVALS:
            out.append((f'{name}{k}', {**base, 'reopt_method': method, 'reopt_policy': 'periodic',
                                       'reopt_every': k}))
        out.append((f'{name}E', {**base, 'reopt_method': method, 'reopt_policy': 'event',
                                 'reopt_every': 1, 'reopt_event_threshold': theta,
                                 'reopt_event_band': band, 'reopt_event_lead': 0}))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--budget-hours', type=float, default=48.0)
    ap.add_argument('--stall-minutes', type=float, default=10.0,
                    help='round stops when the plan has not changed for this long')
    a = ap.parse_args(argv)
    _verify()
    ladder = json.loads(LADDER.read_text(encoding='utf8'))
    budget_s = int(round(a.budget_hours * 3600))
    stall_s = float(a.stall_minutes * 60.0)
    reg, solves = [], []
    for inst in instances():
        short = inst.replace('syn_', '')
        for arm, extra in arms(inst, ladder, budget_s, stall_s):
            n_ep = STATIC_EPISODES if arm == 'S' else a.episodes
            cfg = _eval_base(inst, n_ep)
            cfg['agent'] = {'agent_type': 'ga', 'extra': extra}
            cfg['run_name'] = f'{NS}/{short}_{arm}'
            name = f'{NS}_{short}_{arm}'
            (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf8')
            reg.append({'config': f'configs/{name}.json', 'run_name': None, 'seed': None,
                        'block': arm.rstrip('12345E') or 'S'})
            if arm == 'GA1':                        # one representative config per shared solve
                solves.append({'config': f'configs/{name}.json'})
                if inst in REPLICATE_INSTANCES:     # spare cores: the GA's t=0 spread under the time stall
                    solves += [{'config': f'configs/{name}.json', 'seed': s} for s in REPLICATE_SEEDS]
    regs = ROOT / 'hpc' / 'registries'
    (regs / f'{NS}.json').write_text(json.dumps(reg, indent=1) + '\n', encoding='utf8')
    (regs / f'{NS}_init.json').write_text(json.dumps([{'solves': solves, 'procs': 16}], indent=1) + '\n',
                                           encoding='utf8')
    wall = int(a.budget_hours / 2 * 1.1 + 3)
    wall_init = int(a.budget_hours / 2 * 1.05 + 2)
    print(f'{NS}: {len(reg)} runs ({len(reg) // 10} arms x 10 instances), {a.episodes} episodes (S {STATIC_EPISODES}), '
          f'stall {a.stall_minutes:g} min, walltime {wall} h, <= {len(reg) * wall * 16 / 1000:.0f}k SBU; '
          f'init: {len(solves)} x {a.budget_hours / 2:g} h solves in one task, walltime {wall_init} h')
    print(f'dispatch (from ~/Code_v2):')
    print(f'  INIT=$(sbatch --parsable --time={wall_init}:00:00 --job-name=rl_{NS}_init --array=0 '
          f'hpc/submit_ga_init.sh hpc/registries/{NS}_init.json)')
    print(f'  sbatch --dependency=afterok:${{INIT}}_0 --time={wall}:00:00 --job-name=rl_{NS} '
          f'--array=0-{len(reg) - 1} hpc/submit_array.sh hpc/registries/{NS}.json')


if __name__ == '__main__':
    main()
