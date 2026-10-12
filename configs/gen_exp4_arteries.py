"""exp4-arteries: the Exp-3 programme rerun on the decision-#15/#16 instances.

Why a new batch name (EXPERIMENTS.md W8, 2026-09-29): the cost model (per-asset
closure-anchored risk base, #15) and the eight Anaheim instances (interior freeway
arteries, traffic cost factor 10, #16) changed, so every exp3 / exp3b /
exp_clairvoyant result is superseded and nothing may be mixed with it. Configs and
run names carry the `exp4a_` / `exp4_arteries` prefix; results land in
    results/exp4_arteries/<inst>_<arm>_s<seed>/           (PPO ladder, 240 runs)
    results/exp4_arteries_clairvoyant/<inst>_<arm>/        (floors, 16 runs)

Ladder arms = protocol v2 exactly as exp3b-ladder-v2 (configs/gen_exp3b_configs.py):
T, HT_PT_T, HT_PT_TS_T, TS_T, CV_T (critic-EV gate), CVTS_T (alpha ladder inside TS)
x 8 instances x 5 seeds, `--budget-hours` of training (default 110; decision #12)
inside a 120 h walltime; in-job post-hoc: final agent first, snapshots coarse-to-fine
under the SLURM deadline, reported policy selected on validation episodes
(decision #14; `training.posthoc_select_on_validation`). The trainer fixes of
2026-09-28 (TS warm-up, Phase-2 label-store freeze) need no config change.
Floors = configs/gen_exp_clairvoyant.py's two solvers (PLBE-GA clairvoyant, DP/BCD)
with `--episode-hours` per episode (default 27 = the 16-core x 5-day envelope).

Run:      python configs/gen_exp4_arteries.py [--budget-hours 110] [--episode-hours 27]
Dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp4_arteries_clairvoyant.json 0-15
          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp4_arteries_ladder.json 0-239
Process:  python experiments/process_results.py --namespace exp4_arteries --baseline T --policy selected
          python experiments/process_results.py --namespace exp4_arteries_clairvoyant
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from gen_exp3_configs import INSTANCES, SEEDS, _short          # noqa: E402
from gen_exp3b_configs import (ARMS_A, _arm_CV_T_ev, _arm_CVTS_T,   # noqa: E402
                               _check_v2)
import gen_exp3b_configs as _g3b                                  # noqa: E402
import gen_exp_clairvoyant as _gcl                                # noqa: E402

NS = 'exp4_arteries'
NS_CL = 'exp4_arteries_clairvoyant'
PREFIX = 'exp4a'
ARMS = tuple(ARMS_A) + (('CV_T', _arm_CV_T_ev), ('CVTS_T', _arm_CVTS_T))


def _verify_instances():
    """Refuse to emit configs for instances that predate decisions #15/#16."""
    for inst in INSTANCES:
        p = ROOT / 'instances' / f'instance_{inst}.json'
        d = json.loads(p.read_text())
        cs = (d.get('comments') or {}).get('candidate_set') or {}
        if d.get('risk_base_per_asset') is None or d.get('risk_rule') is None:
            raise SystemExit(f'{p.name}: no per-asset risk rule (decision #15) — run '
                             f'experiments/apply_risk_rule.py --all-exp3')
        if cs.get('n_freeway_bridges') != 14 or float(d.get('traffic_cost_factor', 1)) != 10.0:
            raise SystemExit(f'{p.name}: not a decision-#16 instance (candidate_set={cs}, '
                             f'tcf={d.get("traffic_cost_factor")}) — regenerate with '
                             f'configs/gen_exp3_instances.py')
    # 2026-10-12: structural acceptance audit (zone-splitting pairs etc.). Reported,
    # not blocking: exp4-arteries / exp4-collapse run on the flawed instances on purpose.
    try:
        sys.path.insert(0, str(ROOT))
        from experiments.instance_audit import structural_audit
        bad = []
        for inst in INSTANCES:
            rep = structural_audit(ROOT / 'instances' / f'instance_{inst}.json')
            if rep.worst == 'FAIL':
                bad.append(f"{inst}: " + '; '.join(f"{c['check']}={c['value']}" for c in rep.checks
                                                   if c['status'] == 'FAIL'))
        if bad:
            print('WARNING structural audit FAIL (experiments/instance_audit.py):\n  ' + '\n  '.join(bad))
    except Exception as e:               # the audit must not block a dispatch script
        print(f'[instance-audit] skipped: {e}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--budget-hours', type=float, default=110.0,
                    help='PPO training budget per run (h); walltime stays 120 h')
    ap.add_argument('--episode-hours', type=float, default=27.0,
                    help='clairvoyant solver budget per episode (h); 4 waves x this + '
                         'bounds must fit the walltime')
    a = ap.parse_args()
    _verify_instances()
    budget_s = int(round(a.budget_hours * 3600))
    ep_s = int(round(a.episode_hours * 3600))
    _g3b.BUDGET_S = budget_s            # _check_v2 compares against this
    _gcl.EPISODE_BUDGET_S = ep_s

    reg = []

    def emit(inst, arm, cfg, block):
        cfg['training']['time_budget'] = budget_s
        cfg['training']['posthoc_select_on_validation'] = True
        _check_v2(cfg, arm)
        name = f'{PREFIX}_{_short(inst)}_{arm}_s{cfg["seed"]}'
        cfg['run_name'] = f'{NS}/{_short(inst)}_{arm}_s{cfg["seed"]}'
        (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{name}.json', 'run_name': None,
                    'seed': None, 'block': block})

    for inst in INSTANCES:
        for seed in SEEDS:
            for arm, fn in ARMS:
                emit(inst, arm, fn(inst, seed), arm)
    out = ROOT / 'hpc' / 'registries' / f'{NS}_ladder.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    n_ladder = len(reg)

    reg_cl = []

    def emit_cl(inst, arm, cfg, block):
        name = f'{PREFIX}_{_short(inst)}_{arm}'
        cfg['run_name'] = f'{NS_CL}/{_short(inst)}_{arm}'
        (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg_cl.append({'config': f'configs/{name}.json', 'run_name': None,
                       'seed': None, 'block': block})

    for inst in INSTANCES:
        emit_cl(inst, 'clairvoyant_ga', _gcl._arm_ga(inst), 'GA')
    for inst in INSTANCES:
        emit_cl(inst, 'clairvoyant', _gcl._arm_dp(inst), 'DP')
    out_cl = ROOT / 'hpc' / 'registries' / f'{NS_CL}.json'
    out_cl.write_text(json.dumps(reg_cl, indent=1) + '\n')

    arms = '/'.join(n for n, _ in ARMS)
    print(f'wrote {n_ladder} ladder configs -> {out.name} ({arms} x {len(INSTANCES)} instances '
          f'x {len(SEEDS)} seeds; {a.budget_hours:.0f} h budget, walltime 120 h; '
          f'~{n_ladder * 120 * 16 / 1000:.0f}k SBU)')
    print(f'wrote {len(reg_cl)} floor configs -> {out_cl.name} (GA 0-7, DP/BCD 8-15; '
          f'{a.episode_hours:.0f} h per episode; ~{len(reg_cl) * 120 * 16 / 1000:.0f}k SBU)')
    print(f'dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{NS_CL}.json 0-{len(reg_cl) - 1}')
    print(f'          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{NS}_ladder.json 0-{n_ladder - 1}')
    print(f'process:  python experiments/process_results.py --namespace {NS} --baseline T --policy selected')


if __name__ == '__main__':
    main()
