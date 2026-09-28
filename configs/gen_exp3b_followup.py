"""exp3b-ladder-v2 follow-up registries (2026-09-28 post-mortem; EXPERIMENTS.md W8).

The batch dispatched 2026-09-15 (hpc/registries/exp3b.json 0-239, 120 h walltime)
came back in two halves:

* 130 runs finished training (T, HT_PT_T, CV_T on all eight instances; HT_PT_TS_T
  on ana20/ana20_mk) but only 17 have a final post-hoc evaluation: the in-job pass
  scored the 2 h interval snapshots chronologically and reached the final agent
  LAST, and at N >= 40 the 10 h reserve ran out after 15-20 snapshots.
  -> hpc/registries/exp3b_posthoc.json: one EVAL-ONLY entry per finished run
     (posthoc_only: hpc/run_task.py re-runs the post-hoc pass standalone from the
     saved final agent + snapshots: final agent first, snapshots coarse-to-fine
     under the job deadline, already-scored entries kept, then the on-node probes).
     Every entry selects the reported policy on VALIDATION episodes (decision #14:
     eval_seed + 1000, 10 episodes per snapshot) and scores the selected snapshot on
     the test seed -> posthoc_eval_selected/; process_results --policy selected.
     The 17 evaluated runs are included and finish in minutes (everything kept).

* 110 runs died: every TS_T / CVTS_T run at N <= 40 at t = 0 (unfitted surrogate,
  no worker fallback) and every surrogate arm at N >= 40 ~40 h in (label store
  harvested during Phase 2 -> OOM). Both are fixed in the trainer (TS warm-up,
  Phase-2 label-store freeze); the configs are unchanged.
  -> hpc/registries/exp3b_ts_rerun.json: the 110 training configs. The dead run
     dirs MUST be removed on Snellius first (auto-resume has nothing to resume from,
     but the stale snapshots would mix into the new run's curve):
       cd ~/Code_v2 && python configs/gen_exp3b_followup.py --rm-script | bash

Usage:
    python configs/gen_exp3b_followup.py            # write both registries
    python configs/gen_exp3b_followup.py --rm-script # print the rm -rf lines for the rerun
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NS = 'exp3b'
INSTANCES = ('ana20', 'ana20_mk', 'ana40', 'ana40_mk', 'ana80', 'ana80_mk',
             'ana150', 'ana150_mk')
SEEDS = (42, 43, 44, 45, 46)
FINISHED_ARMS = ('T', 'HT_PT_T', 'CV_T')            # finished on all instances
FINISHED_SMALL = {'HT_PT_TS_T': ('ana20', 'ana20_mk')}   # finished only at N = 20
DEAD_ARMS = ('TS_T', 'CVTS_T')                       # dead on all instances
DEAD_LARGE = {'HT_PT_TS_T': ('ana40', 'ana40_mk', 'ana80', 'ana80_mk',
                             'ana150', 'ana150_mk')}
POSTHOC_WALLTIME = '24:00:00'    # ana150: final agent on the test seed (50 CRN eps, strict TAP)
                                 # ~3-4 h + the selected snapshot's test eval ~3-4 h + snapshots on
                                 # the validation seed (10 eps each) until the deadline
RERUN_WALLTIME = '120:00:00'     # unchanged: 110 h budget + 10 h post-hoc reserve


def _cfg(inst, arm, seed):
    p = HERE / f'{NS}_{inst}_{arm}_s{seed}.json'
    if not p.exists():
        raise SystemExit(f'missing {p.name} — run configs/gen_exp3b_configs.py first')
    return f'configs/{p.name}'


def finished_runs():
    out = []
    for inst in INSTANCES:
        for seed in SEEDS:
            for arm in FINISHED_ARMS:
                out.append((inst, arm, seed))
    for arm, insts in FINISHED_SMALL.items():
        for inst in insts:
            for seed in SEEDS:
                out.append((inst, arm, seed))
    return out


def dead_runs():
    out = []
    for inst in INSTANCES:
        for seed in SEEDS:
            for arm in DEAD_ARMS:
                out.append((inst, arm, seed))
    for arm, insts in DEAD_LARGE.items():
        for inst in insts:
            for seed in SEEDS:
                out.append((inst, arm, seed))
    return out


def main():
    if '--rm-script' in sys.argv:
        for inst, arm, seed in dead_runs():
            print(f'rm -rf results/{NS}/{inst}_{arm}_s{seed}')
        return
    fin, dead = finished_runs(), dead_runs()
    assert len(fin) + len(dead) == 240, (len(fin), len(dead))
    assert not set(fin) & set(dead)
    reg_ph = [{'config': _cfg(i, a, s), 'run_name': None, 'seed': None,
               'posthoc_only': True, 'block': f'posthoc:{a}'} for i, a, s in fin]
    reg_rr = [{'config': _cfg(i, a, s), 'run_name': None, 'seed': None,
               'block': f'rerun:{a}'} for i, a, s in dead]
    out_ph = ROOT / 'hpc' / 'registries' / f'{NS}_posthoc.json'
    out_rr = ROOT / 'hpc' / 'registries' / f'{NS}_ts_rerun.json'
    out_ph.write_text(json.dumps(reg_ph, indent=1) + '\n')
    out_rr.write_text(json.dumps(reg_rr, indent=1) + '\n')
    print(f'wrote {out_ph.name}: {len(reg_ph)} eval-only entries (finished runs; '
          f'walltime {POSTHOC_WALLTIME})')
    print(f'  dispatch: WALLTIME={POSTHOC_WALLTIME} bash hpc/submit.sh '
          f'hpc/registries/{NS}_posthoc.json 0-{len(reg_ph) - 1}')
    print(f'wrote {out_rr.name}: {len(reg_rr)} training entries (dead surrogate arms; '
          f'walltime {RERUN_WALLTIME})')
    print(f'  first:    python configs/gen_exp3b_followup.py --rm-script | bash   '
          f'# remove the {len(reg_rr)} dead run dirs')
    print(f'  dispatch: WALLTIME={RERUN_WALLTIME} bash hpc/submit.sh '
          f'hpc/registries/{NS}_ts_rerun.json 0-{len(reg_rr) - 1}')
    print(f'process:  python experiments/process_results.py --namespace {NS} --baseline T')


if __name__ == '__main__':
    main()
