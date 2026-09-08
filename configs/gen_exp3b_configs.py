"""exp3b-ladder-v2 -- the PPO design-choice ladder under training protocol v2,
plus the fused CV/TS curriculum arms (2026-09-09).

Why a re-run: the exp3 block A/C ladder was confounded -- HT/PT ran on the F1
additive-travel env (protocol v1) while T/TS trained on exact/surrogate travel,
so HT_PT_T vs T mixed the warm-start effect with a fidelity effect, and the
in-loop evaluations ate training time unevenly across arms. Protocol v2
(EXPERIMENTS.md W8, 2026-09-07): HT + PT on the exact F3 env, training TAP
tolerance 1e-2 (evaluation strict 1e-3), no in-loop evaluation (defer_eval)
but wall-clock snapshots every 2 h + tagged PT/TS-exit snapshots, post-hoc
evaluation of every snapshot + the phase probes in-job, phase_timing.json.
All of that is already the default of gen_exp3_configs._base_ppo; this file
bumps the namespace (results/exp3b/) and the budget.

Budget (user, 2026-09-09: "aiming for the best agent"): TIME BUDGET 110 h per
run inside a 120 h walltime (Snellius rome max 5 d; the 10 h slack covers the
in-job post-hoc evaluation of ~55 interval snapshots + tagged/final entries
and the probes). HT keeps its 4 h cap; PT/TS exit on their 1 h plateau; T runs
to the budget.

Arms (6 x 8 x 5 = 240 runs):
  block A    (0-159)   T . HT_PT_T . HT_PT_TS_T . TS_T
  block CV   (160-199) CV_T   det_blend 5-rung ladder in Phase 2 (exact env); a
                       rung advances on its 1 h reward plateau AND critic-EV >=
                       EV_GATE (the learning-driven exit, 2026-09-09) or its cap
  block CVTS (200-239) CVTS_T the fused arm: TS_T with the same ladder run INSIDE
                       Phase 1 on the surrogate env (alpha 1 -> 0 while episodes
                       are cheap; the alpha=0 TS rung exits on its plateau), then
                       Phase 2 exact at alpha=0 for >= 20 % of the budget
Wraps (R5 on the new HT_PT_TS_T actors) come later -- they need the trained
agents at results/exp3b/<inst>_HT_PT_TS_T_s<seed>/agent.

Run:      python configs/gen_exp3b_configs.py
Dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp3b.json 0-239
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
from gen_exp3_cv_alpha import _arm_CV_T, DET_BLEND_RUNGS, DET_BLEND_PLATEAU_S  # noqa: E402

NS = 'exp3b'
BUDGET_S = 396_000          # 110 h training budget; walltime 120 h
EV_GATE = 0.7               # rung may leave on plateau only when EMA critic EV >= this
T_RESERVE_FRAC = 0.2        # CVTS_T: exact Phase 2 gets >= this share of the budget
ARMS_A = (('T', _arm_T), ('HT_PT_T', _arm_HT_PT_T),
          ('HT_PT_TS_T', _arm_HT_PT_TS_T), ('TS_T', _arm_TS_T))


def _arm_CV_T_ev(inst: str, seed: int) -> dict:
    """CV_T (ladder in Phase 2) + the critic-EV advancement gate."""
    cfg = _arm_CV_T(inst, seed)
    tr = cfg['training']
    tr['det_blend_phase'] = 'T'
    tr['det_blend_advance_ev'] = EV_GATE
    return cfg


def _arm_CVTS_T(inst: str, seed: int) -> dict:
    """TS_T with the det_blend ladder inside Phase 1 (surrogate env)."""
    cfg = _arm_TS_T(inst, seed)
    tr = cfg['training']
    tr['det_blend_rungs'] = DET_BLEND_RUNGS
    tr['det_blend_plateau_seconds'] = DET_BLEND_PLATEAU_S
    tr['det_blend_phase'] = 'TS'
    tr['det_blend_advance_ev'] = EV_GATE
    tr['det_blend_t_reserve_frac'] = T_RESERVE_FRAC
    # let the TS ladder use up to 1 - reserve of the budget (the 50 % default
    # curriculum cap would truncate it); the rung caps enforce the reserve.
    tr['curriculum_phase_budget_frac'] = 1.0 - T_RESERVE_FRAC
    return cfg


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
    if int(tr.get('time_budget', 0)) != BUDGET_S:
        errs.append('time_budget')
    if errs:
        raise SystemExit(f'{arm}: not a protocol-v2 config -- {", ".join(errs)}')


def main():
    reg = []

    def emit(inst, arm, cfg, block):
        cfg['training']['time_budget'] = BUDGET_S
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
            emit(inst, 'CV_T', _arm_CV_T_ev(inst, seed), 'CV')
    n_cv = len(reg)
    for inst in INSTANCES:
        for seed in SEEDS:
            emit(inst, 'CVTS_T', _arm_CVTS_T(inst, seed), 'CVTS')
    out = ROOT / 'hpc' / 'registries' / f'{NS}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    print(f'wrote {len(reg)} configs -> {out.name}: block A (T/HT_PT_T/'
          f'HT_PT_TS_T/TS_T) 0-{n_a - 1}, block CV (CV_T + EV gate) {n_a}-{n_cv - 1}, '
          f'block CVTS (CVTS_T) {n_cv}-{len(reg) - 1}; budget {BUDGET_S / 3600:.0f} h')
    print(f'dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{NS}.json 0-{len(reg) - 1}')
    print(f'process:  python experiments/process_results.py --namespace {NS} --baseline T')


if __name__ == '__main__':
    main()
