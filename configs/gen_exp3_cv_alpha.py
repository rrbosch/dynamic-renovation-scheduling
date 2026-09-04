"""exp3-cv-alpha — semi-deterministic dynamics curriculum + clairvoyant floors.

Block CV (indices 0-39): arm `CV_T` — PPO trained from scratch on the exact env
(no HT/PT/TS) with the W8 det_blend rung ladder in Phase 2: alpha in
{1, .75, .5, .25, 0}; a rung advances on a 1 h plateau of the training
objective or its deadline cap (remaining budget / rungs remaining — the final
alpha=0 rung is guaranteed >= 1/5 of the phase-2 budget). 8 exp3 instances x
seeds 42-46. Run names live in the exp3/ namespace, so
`process_results.py --namespace exp3 --baseline T` and the in-job probes pick
the runs up automatically next to block A's `T` baseline.

Block D (indices 40-47): the 8 EXISTING clairvoyant floor configs
(configs/exp3_<inst>_clairvoyant.json, built as exp3 block D, never
dispatched) — folded in here so ONE dispatch covers both.
WARNING: do NOT also dispatch hpc/registries/exp3.json 320-327 (same run dirs).

Run:      python configs/gen_exp3_cv_alpha.py
Dispatch: bash hpc/submit.sh hpc/registries/exp3_cv_alpha.json 0-47
          (58 h walltime; safe in parallel with running exp3 blocks B/C)
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

import sys
sys.path.insert(0, str(HERE))
from gen_exp3_configs import INSTANCES, SEEDS, _arm_T, _short  # noqa: E402

DET_BLEND_RUNGS = 5
DET_BLEND_PLATEAU_S = 3_600


def _arm_CV_T(inst: str, seed: int) -> dict:
    cfg = _arm_T(inst, seed)
    tr = cfg['training']
    tr['det_blend_rungs'] = DET_BLEND_RUNGS
    tr['det_blend_plateau_seconds'] = DET_BLEND_PLATEAU_S
    return cfg


def main():
    reg = []
    for inst in INSTANCES:
        for seed in SEEDS:
            cfg = _arm_CV_T(inst, seed)
            name = f'exp3_{_short(inst)}_CV_T_s{seed}'
            cfg['run_name'] = f'exp3/{_short(inst)}_CV_T_s{seed}'
            (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n')
            reg.append({'config': f'configs/{name}.json', 'run_name': None,
                        'seed': None, 'block': 'CV'})
    n_cv = len(reg)
    for inst in INSTANCES:
        p = HERE / f'exp3_{_short(inst)}_clairvoyant.json'
        if not p.exists():
            raise SystemExit(f'missing {p.name} — run configs/gen_exp3_configs.py first')
        reg.append({'config': f'configs/{p.name}', 'run_name': None,
                    'seed': None, 'block': 'D'})

    out = ROOT / 'hpc' / 'registries' / 'exp3_cv_alpha.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    print(f'wrote {len(reg)} entries -> {out.name}: '
          f'block CV (CV_T) 0-{n_cv - 1}, block D (clairvoyant) {n_cv}-{len(reg) - 1}')
    print(f'dispatch: bash hpc/submit.sh hpc/registries/exp3_cv_alpha.json 0-{len(reg) - 1}')
    print('WARNING: exp3.json 320-327 covers the SAME clairvoyant runs — '
          'do not dispatch both.')


if __name__ == '__main__':
    main()
