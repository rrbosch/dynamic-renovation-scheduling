"""exp3 wraps -- finish what the 58 h walltime cut off (2026-09-08 audit).

exp3 block B (exp3.json 120-279) scores the sequential MC-rollout wrapper on
the HT_PT_TS_T actors with 50 inline shared-CRN episodes (16 workers).
Realised throughput (episodes/h per run) and completion inside 58 h:
  R5    ana20 4.7-9.1 (50/50) . ana40 1.6-2.4 (50/50) . ana80 0.9-1.5 (48-50)
        ana80_mk 0.4-0.8 (16-44) . ana150 0.3-0.6 (18-32) . ana150_mk 0-0.3 (0-16)
  R20   ana20 0.02-0.7 (1-41 episodes on 3 seeds, 0 on 2) . N >= 40: nothing
  R20ls ana20 0.2-0.5 (13-28 on 2 seeds) . everything else: nothing
  R240  nothing anywhere (full-horizon rollouts; the 10-episode cap is moot)
The evaluation writes every finished episode incrementally and
Trainer.evaluate(resume=True) continues from the completed count, so re-running
the SAME config into the SAME run dir only does the remaining episodes (a
complete run is a no-op). Caveat: resume counts episodes, it does not diff
ids -- a run whose finished set has a hole (ana150_mk R5 s45 lacks id 4;
ana150_mk R5 s42 holds only id 14) ends one or two episodes short of the
full set; process_results pairs on CRN ids, so nothing is misaligned.

Blocks:
  W1  R5 completion: every R5 run with < 50 episodes (computed from the local
      results/exp3 tree), configs unchanged. Needs up to ~100 h more at
      ana150 -> dispatch with a 120 h walltime (rome partition max = 5 days):
        sbatch --time=120:00:00 --job-name=rl_exp3_wraps_finish --array=0-<n1-1> \
               hpc/submit_array.sh hpc/registries/exp3_wraps_finish.json
  W2  R20 + R20ls at N in {20, 40}, evaluation capped to the first 10
      shared-CRN episodes (final_eval_episodes 50 -> 10, the R240 convention):
      the only way a 20-step horizon fits 120 h at N = 40 (ana20 R20 needs
      ~30 h per episode per core, ana40 about 3x that). These configs ARE
      written as NEW files configs/exp3_<inst>_<arm>_e10_s<seed>.json (the
      dispatched block-B configs stay untouched) pointing at the SAME run dir;
      a run already holding >= 10 episodes returns from disk.
      ana80/ana150 R20/R20ls and R240 everywhere are dropped as infeasible.
        sbatch --time=120:00:00 --job-name=rl_exp3_wraps_finish --array=<n1>-<n-1> \
               hpc/submit_array.sh hpc/registries/exp3_wraps_finish.json
Run: python configs/gen_exp3_wraps_finish.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from gen_exp3_configs import INSTANCES, SEEDS, _short, _arm_R  # noqa: E402

W2_INSTANCES = ('exp3_ana20', 'exp3_ana20_mk', 'exp3_ana40', 'exp3_ana40_mk')
W2_EPISODES = 10


def _n_complete_episodes(run_dir: Path, horizon_rows: int | None = None) -> int:
    """Distinct episode ids with a full trace in eval_episodes.csv (0 if absent)."""
    p = run_dir / 'eval_episodes.csv'
    if not p.exists():
        return 0
    counts: dict[int, int] = {}
    with open(p, newline='') as f:
        rd = csv.DictReader(f)
        for row in rd:
            e = int(row['episode'])
            counts[e] = counts.get(e, 0) + 1
    if not counts:
        return 0
    full = max(counts.values())
    return sum(1 for v in counts.values() if v == full)


def main():
    reg = []
    res = ROOT / 'results' / 'exp3'
    if not res.exists():
        raise SystemExit('results/exp3 not found -- W1 is derived from the local results tree')
    # W1: R5 runs short of 50 episodes (configs unchanged; resume finishes them)
    w1 = []
    for inst in INSTANCES:
        for seed in SEEDS:
            name = f'exp3_{_short(inst)}_HT_PT_TS_T_R5_s{seed}'
            n = _n_complete_episodes(res / f'{_short(inst)}_HT_PT_TS_T_R5_s{seed}')
            if n < 50:
                if not (HERE / f'{name}.json').exists():
                    raise SystemExit(f'missing configs/{name}.json')
                reg.append({'config': f'configs/{name}.json', 'run_name': None,
                            'seed': None, 'block': 'W1'})
                w1.append(f'{_short(inst)}_s{seed}:{n}')
    n1 = len(reg)
    # W2: R20 / R20ls at N <= 40 on a 10-episode CRN prefix (configs rewritten)
    for inst in W2_INSTANCES:
        for seed in SEEDS:
            for arm, ls in (('HT_PT_TS_T_R20', False), ('HT_PT_TS_T_R20ls', True)):
                cfg = _arm_R(inst, seed, 20, ls)
                cfg['training']['final_eval_episodes'] = W2_EPISODES
                # NEW config file (suffix _e10) so the dispatched block-B configs
                # stay untouched; the run_name is the SAME run dir (resume).
                name = f'exp3_{_short(inst)}_{arm}_e10_s{seed}'
                cfg['run_name'] = f'exp3/{_short(inst)}_{arm}_s{seed}'
                (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n')
                reg.append({'config': f'configs/{name}.json', 'run_name': None,
                            'seed': None, 'block': 'W2'})
    out = ROOT / 'hpc' / 'registries' / 'exp3_wraps_finish.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    print(f'wrote {len(reg)} entries -> {out.name}: W1 (R5 completion) 0-{n1 - 1}, '
          f'W2 (R20/R20ls @ N<=40, {W2_EPISODES} eps) {n1}-{len(reg) - 1}')
    print('W1 runs (episodes done): ' + ', '.join(w1))
    print('dispatch W1: sbatch --time=120:00:00 --job-name=rl_exp3_wraps_finish '
          f'--array=0-{n1 - 1} hpc/submit_array.sh hpc/registries/exp3_wraps_finish.json')
    print('dispatch W2: sbatch --time=120:00:00 --job-name=rl_exp3_wraps_finish '
          f'--array={n1}-{len(reg) - 1} hpc/submit_array.sh hpc/registries/exp3_wraps_finish.json')


if __name__ == '__main__':
    main()
