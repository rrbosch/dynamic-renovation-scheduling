"""R5 rollout wraps for the paper experiments (decision #35, 2026-12-08). Run AFTER the PPO runs have finished: it reads
each run's selected.json (the validation-selected snapshot, decision #14) and best_heuristic.json.

R5 = the exp3 wrapper: sequential MC rollout over the assets, horizon 5 epochs, adaptive Wilcoxon budgeting (p 0.02,
20-100 rollouts in batches of 5), 'policy' initial action. Bases (Robbert): T and PADC_CO_T (seeds 42-46, each run's
selected snapshot) and the instance's best tuned heuristic (1 run). New since 2026-12-08:
  - search-time budget (Robbert's design): the job's walltime minus a reserve is spread over the 50 test episodes'
    decision epochs (agents/rollout.py: b = safety x B / (ceil(50 / workers) x eval_length), cumulative, early stop),
    so every instance runs the same 50 episodes within the same walltime;
  - zone-cut guard on the base policy inside the simulated rollouts; the root search stays unguarded.
Evaluation-only: 50 test episodes, eval_seed 42 (the same CRN episodes as every other policy). With the time guard on,
decisions depend on the hardware speed (logged per step in agent_metrics.csv: search_truncated, search_seconds).

Usage (on Snellius, from ~/Code_v2, after the PPO runs of the namespace have their selected.json):
  python configs/gen_r5.py --namespace exp2_bcn20 --instance bcnmixed20g --ref-namespace bcnmixed20g
  CPUS=50 WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/r5_exp2_bcn20.json 0-10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

R5 = {'rollout_selection': 'adaptive', 'p_threshold': 0.02, 'min_rollouts': 20, 'max_rollouts': 100,
      'rollout_batch': 5, 'initial_action': 'policy', 'rollout_horizon': 5, 'action_threshold': 0.5,
      'rollout_zone_guard': True}
SEEDS = (42, 43, 44, 45, 46)
ARMS = ('T', 'PADC_CO_T')
N_EPISODES = 50


def _wrap(base_spec: dict, src_cfg: dict, run_name: str, seed: int, budget_s: float, workers: int) -> dict:
    return {
        'network': src_cfg['network'], 'tap_backend': src_cfg['tap_backend'], 'seed': seed,
        'instance': src_cfg['instance'], 'run_name': run_name,
        'training': {'n_episodes': 0, 'n_eval_episodes': N_EPISODES, 'final_eval_episodes': N_EPISODES,
                     'n_workers': workers, 'eval_seed': 42, 'time_budget': 60},
        'agent': {'agent_type': 'sequential_rollout',
                  'extra': {'rollout_policy': base_spec, **R5, 'time_budget_seconds': budget_s,
                            'time_budget_episodes': N_EPISODES, 'time_budget_safety': 0.95}},
    }


def build(ns: str, inst: str, ref_ns: str, wall_h: float, reserve_h: float, workers: int) -> list:
    budget_s = (wall_h - reserve_h) * 3600.0
    out, missing = [], []
    for arm in ARMS:
        for s in SEEDS:
            rd = ROOT / 'results' / ns / f'{inst}_{arm}_s{s}'
            sj = rd / 'selected.json'
            if not sj.exists():
                missing.append(rd.name)
                continue
            sel = json.loads(sj.read_text())
            load = sel['agent_path'] if sel.get('tag') != 'final_val' else str((rd / 'agent').relative_to(ROOT).as_posix())
            src_p = rd / 'config.json'
            spec = {'agent_type': 'pretrained', 'config': src_p.relative_to(ROOT).as_posix(), 'load_path': load}
            out.append((f'r5_{ns}_{inst}_{arm}_s{s}',
                        _wrap(spec, json.loads(src_p.read_text()), f'{ns}_r5/{inst}_{arm}_R5_s{s}', s, budget_s,
                              workers), f'R5_{arm}'))
    bh = json.loads((ROOT / 'results' / ref_ns / 'best_heuristic.json').read_text())[inst]
    hd = ROOT / bh['run_dir']
    params = {k: v for k, v in json.loads((hd / 'best_params.json').read_text()).items() if k != 'best_value'}
    spec = {'agent_type': bh['heuristic'], **params}
    out.append((f'r5_{ns}_{inst}_heuristic', _wrap(spec, json.loads((hd / 'config.json').read_text()),
                                                   f'{ns}_r5/{inst}_{bh["heuristic"]}_R5', 42, budget_s, workers),
                'R5_heuristic'))
    if missing:
        print(f'WARNING: no selected.json yet for {", ".join(missing)} -- not wrapped')
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--namespace', required=True)
    ap.add_argument('--instance', required=True)
    ap.add_argument('--ref-namespace', default=None, help='where best_heuristic.json lives (default: --namespace)')
    ap.add_argument('--walltime-h', type=float, default=120.0)
    ap.add_argument('--reserve-h', type=float, default=4.0, help='walltime not given to the search (startup, I/O)')
    ap.add_argument('--workers', type=int, default=50, help='= CPUS at dispatch; >= 50 runs one wave')
    a = ap.parse_args()
    entries = build(a.namespace, a.instance, a.ref_namespace or a.namespace, a.walltime_h, a.reserve_h, a.workers)
    reg = []
    for stem, cfg, block in entries:
        (HERE / f'{stem}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{stem}.json', 'run_name': None, 'seed': None, 'block': block})
    out = ROOT / 'hpc' / 'registries' / f'r5_{a.namespace}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    for i, (stem, _c, b) in enumerate(entries):
        print(f'{i:3d}  {b:13s} {stem}')
    print(f'-> {out.relative_to(ROOT)}; dispatch: CPUS={a.workers} WALLTIME={int(a.walltime_h)}:00:00 '
          f'bash hpc/submit.sh {out.relative_to(ROOT).as_posix()} 0-{len(entries) - 1}')


if __name__ == '__main__':
    main()
