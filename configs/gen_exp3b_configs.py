"""exp3b -- the PPO design-choice ladder re-run under training protocol v2.

Why a re-run: the exp3 block A/C ladder was confounded -- HT/PT ran on the F1
additive-travel env (protocol v1) while T/TS trained on exact/surrogate travel,
so HT_PT_T vs T mixed the warm-start effect with a fidelity effect, and the
in-loop evaluations ate training time unevenly across arms. Protocol v2
(EXPERIMENTS.md W8, 2026-09-07): HT + PT on the exact F3 env, training TAP
tolerance 1e-2 (evaluation strict 1e-3), no in-loop evaluation (defer_eval)
but wall-clock snapshots every 2 h + tagged PT/TS-exit snapshots, post-hoc
evaluation of every snapshot + the phase probes in-job, phase_timing.json.
All of that is already the default of gen_exp3_configs._base_ppo, so this
file is a namespace bump: the same arms, the same 8 instances x 5 seeds, run
names under results/exp3b/ (the dispatched exp3 configs stay untouched).

Arms (5 x 8 x 5 = 200 runs):
  block A  (0-159)   T . HT_PT_T . HT_PT_TS_T . TS_T
  block CV (160-199) CV_T  (det_blend 5-rung ladder, gen_exp3_cv_alpha recipe;
                     re-run so the comparison with T is on one protocol)
Wraps (R5 on the new HT_PT_TS_T actors) come later -- they need the trained
agents at results/exp3b/<inst>_HT_PT_TS_T_s<seed>/agent.

Run:      python configs/gen_exp3b_configs.py
Dispatch: bash hpc/submit.sh hpc/registries/exp3b.json 0-199     (58 h walltime)
Process:  python experiments/process_results.py --namespace exp3b --baseline T
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from gen_exp3_configs import (INSTANCES, SEEDS, _short, _arm_T, _arm_HT_PT_T,  # noqa: E402
                              _arm_HT_PT_TS_T, _arm_TS_T)
from gen_exp3_cv_alpha import _arm_CV_T  # noqa: E402

NS = 'exp3b'
ARMS_A = (('T', _arm_T), ('HT_PT_T', _arm_HT_PT_T),
          ('HT_PT_TS_T', _arm_HT_PT_TS_T), ('TS_T', _arm_TS_T))


def _check_v2(cfg: dict, arm: str) -> None:
    """Refuse to emit a config that does not carry the v2 protocol markers."""
    tr = cfg['training']
    errs = []
    if tr.get('defer_eval') is not True:
        errs.append('defer_eval')
    if tr.get('curriculum_phase0_on_real_env', True) is not True:
        errs.append('curriculum_phase0_on_real_env')
    if tr.get('curriculum_additive_travel', False):
        errs.append('curriculum_additive_travel (F1 is retired)')
    if float(tr.get('train_tap_rel_gap', 0.0)) != 0.01:
        errs.append('train_tap_rel_gap')
    if tr.get('phase_probes') is not True:
        errs.append('phase_probes')
    if int(tr.get('snapshot_interval_seconds', 0)) != 7200:
        errs.append('snapshot_interval_seconds')
    if tr.get('posthoc_eval') is not True:
        errs.append('posthoc_eval')
    if errs:
        raise SystemExit(f'{arm}: not a protocol-v2 config -- {", ".join(errs)}')


def main():
    reg = []

    def emit(inst, arm, cfg, block):
        _check_v2(cfg, arm)
        name = f'{NS}_{_short(inst)}_{arm}_s{cfg["seed"]}'
        cfg['run_name'] = f'{NS}/{_short(inst)}_{arm}_s{cfg["seed"]}'
        (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{name}.json', 'run_name': None,
                    'seed': None, 'block': block})

    for inst in INSTANCES:
        if not (ROOT / 'instances' / f'instance_{inst}.json').exists():
            raise SystemExit(f'missing instances/instance_{inst}.json')
    for inst in INSTANCES:
        for seed in SEEDS:
            for arm, fn in ARMS_A:
                emit(inst, arm, fn(inst, seed), 'A')
    n_a = len(reg)
    for inst in INSTANCES:
        for seed in SEEDS:
            emit(inst, 'CV_T', _arm_CV_T(inst, seed), 'CV')
    out = ROOT / 'hpc' / 'registries' / f'{NS}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    print(f'wrote {len(reg)} configs -> {out.name}: block A (T/HT_PT_T/'
          f'HT_PT_TS_T/TS_T) 0-{n_a - 1}, block CV (CV_T) {n_a}-{len(reg) - 1}')
    print(f'dispatch: bash hpc/submit.sh hpc/registries/{NS}.json 0-{len(reg) - 1}')
    print(f'process:  python experiments/process_results.py --namespace {NS} --baseline T')


if __name__ == '__main__':
    main()
