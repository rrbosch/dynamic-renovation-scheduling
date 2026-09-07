"""Exp-3 configs + registry — the PPO ablation ladder (EXPERIMENTS.md W8, decision #9).

Per instance (8: exp3_ana{20,40,80,150} x {gamma, _mk}) x seed (42-46):

Trained arms (block A, from the sf20 champion `sf20surr_ppo_surr.json`):
  T           PPO from scratch on the exact env — no curriculum, no surrogate.
  HT_PT_T     in-job 4 h heuristic tune (HT) -> BC warmstart until 1 h
              train-loss plateau (PT) -> exact training (T). No TS phase
              (curriculum_phase1_max_episodes = -1).
  HT_PT_TS_T  the full ladder: + surrogate phase (TS) until 1 h plateau of the
              training objective, then exact training with the remainder.
All trained arms: time_budget 48 h (HT counts inside it, per seed — decision
2026-08-31), n_episodes 1M (time is the only binding budget), eval_seed 42,
in-job post-hoc eval (posthoc_eval, 50 CRN episodes; 58 h walltime).

R wraps (block B, from `sf20surr_seqroll_ppo_h20.json`; dispatch AFTER block A
and a results sync — they load the seed-matched HT_PT_TS_T actor):
  R5 / R20 / R240   sequential MC rollout, horizon 5 / 20 / 240 (240 >= T:
                    full-horizon; episode count capped at 10 — decision
                    2026-08-31).
  R20ls             local-search (all-at-once candidate) variant at h=20.

Run:  python configs/gen_exp3_configs.py
Dispatch:
  bash hpc/submit.sh hpc/registries/exp3.json 0-119     # block A (58 h wall)
  # sync results/exp3 actor dirs back if evaluating wraps elsewhere; on
  # Snellius the actors are already in place:
  bash hpc/submit.sh hpc/registries/exp3.json 120-279   # block B
Process:  python experiments/process_results.py --namespace exp3 --baseline T
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

SEEDS = (42, 43, 44, 45, 46)
INSTANCES = ['exp3_ana20', 'exp3_ana20_mk', 'exp3_ana40', 'exp3_ana40_mk',
             'exp3_ana80', 'exp3_ana80_mk', 'exp3_ana150', 'exp3_ana150_mk']
BUDGET = 172_800            # 48 h; walltime 58 h covers + the in-job eval
HT_SECONDS = 14_400         # 4 h in-budget heuristic tune, per seed
PLATEAU_S = 3_600           # PT/TS stop: no train-signal improvement for 1 h
R_HORIZONS = (5, 20, 240)
R240_EPISODES = 10          # capped shared-CRN prefix (full-horizon rollout)
TRAIN_TAP_REL_GAP = 0.01    # training collection tolerance (eval strict 1e-3)
EVAL_INTERVAL_S = 7_200     # in-loop eval every 2 h wall-clock (all phases)

PPO_TMPL = json.loads((HERE / 'sf20surr_ppo_surr.json').read_text())
SEQ_TMPL = json.loads((HERE / 'sf20surr_seqroll_ppo_h20.json').read_text())


def _short(inst: str) -> str:
    return inst.replace('exp3_', '')


def _base_ppo(inst: str, seed: int) -> dict:
    cfg = copy.deepcopy(PPO_TMPL)
    cfg['network'] = 'anaheim'
    cfg['instance'] = f'instances/instance_{inst}.json'
    cfg['seed'] = seed
    tr = cfg['training']
    tr['time_budget'] = BUDGET
    tr['n_episodes'] = 1_000_000
    tr['eval_seed'] = 42
    tr['posthoc_eval'] = True
    tr['posthoc_eval_episodes'] = 50
    # 2026-09-07 protocol (user directives): PT on the exact env always (F1
    # retired -> PT is the same stage with or without TS); relaxed TAP
    # tolerance for training collection, strict for every evaluation;
    # wall-clock eval cadence; critic/actor probes at the PT and TS exits.
    tr['curriculum_phase0_on_real_env'] = True
    tr['curriculum_additive_travel'] = False
    tr['train_tap_rel_gap'] = TRAIN_TAP_REL_GAP
    tr['eval_interval_seconds'] = EVAL_INTERVAL_S   # stats-log cadence (eval deferred)
    tr['phase_probes'] = True                       # probed post-hoc on the tagged snapshots
    # evaluation is post-hoc (user, 2026-09-07): no in-loop evals; wall-clock
    # snapshots + PT/TS-exit snapshots are scored after training (in-job, in
    # the walltime slack) — final/tagged x 50 CRN eps, interval x 10.
    tr['defer_eval'] = True
    tr['snapshot_interval_seconds'] = EVAL_INTERVAL_S
    tr['snapshot_eval_episodes'] = 10
    if isinstance(tr.get('travel_surrogate'), dict) and tr['travel_surrogate'].get('enabled'):
        tr['travel_surrogate']['fallback'] = 'exact'   # never F1, even pre-fit
    return cfg


def _arm_T(inst: str, seed: int) -> dict:
    cfg = _base_ppo(inst, seed)
    tr = cfg['training']
    tr['curriculum_phase0_episodes'] = 0          # no curriculum at all
    tr.pop('curriculum_heuristic', None)
    tr['travel_surrogate'] = {'enabled': False}
    return cfg


def _arm_HT_PT_T(inst: str, seed: int) -> dict:
    cfg = _base_ppo(inst, seed)
    tr = cfg['training']
    tr['curriculum_heuristic_tune'] = {
        'agent_type': 'valuedensity', 'seconds': HT_SECONDS,
        'n_episodes': 10, 'tap_rel_gap': 0.01,
        'plateau_seconds': PLATEAU_S,     # stop HT after 1 h without a new best
    }
    tr['curriculum_phase0_episodes'] = 1_000_000  # plateau-governed
    tr['phase_loss_plateau_seconds'] = PLATEAU_S
    tr['curriculum_phase1_max_episodes'] = -1     # skip TS
    tr['travel_surrogate'] = {'enabled': False}
    return cfg


def _arm_HT_PT_TS_T(inst: str, seed: int) -> dict:
    cfg = _base_ppo(inst, seed)
    tr = cfg['training']
    tr['curriculum_heuristic_tune'] = {
        'agent_type': 'valuedensity', 'seconds': HT_SECONDS,
        'n_episodes': 10, 'tap_rel_gap': 0.01,
        'plateau_seconds': PLATEAU_S,     # stop HT after 1 h without a new best
    }
    tr['curriculum_phase0_episodes'] = 1_000_000
    tr['phase_loss_plateau_seconds'] = PLATEAU_S
    # travel_surrogate: champion block stays (TS phase on F2; fallback 'exact')
    tr['travel_surrogate']['fallback'] = 'exact'
    return cfg


def _arm_TS_T(inst: str, seed: int) -> dict:
    # Surrogate phase WITHOUT heuristic tune or BC warmstart (added 2026-09-03
    # after block A showed HT_PT harmful): isolates TS against plain T.
    cfg = _base_ppo(inst, seed)
    tr = cfg['training']
    tr['curriculum_phase0_episodes'] = 0          # no HT, no PT
    tr.pop('curriculum_heuristic', None)
    tr['curriculum_ts_only'] = True               # F2 curriculum env anyway
    tr['phase_loss_plateau_seconds'] = PLATEAU_S  # TS ends on 1 h plateau
    # travel_surrogate: champion block stays (TS phase on F2; fallback 'exact')
    tr['travel_surrogate']['fallback'] = 'exact'
    return cfg


    # Per-episode BCD budget for the clairvoyant floors (block D). BCD stops
    # EARLY at its local optimum (max_sweeps=None), so these are caps, not
    # spends — sized so 50 episodes / 16 workers fit the 58 h wall with slack.
    # exp2's 1,200 s starved Anaheim (0 converged sweeps -> invalid bounds).


CLAIR_BUDGET_S = {20: 7_200, 40: 7_200, 80: 14_400, 150: 28_800}


def _arm_clairvoyant(inst: str) -> dict:
    n = int(inst.split('ana')[1].split('_')[0])
    return {
        'network': 'anaheim', 'tap_backend': 'fast', 'seed': 42,
        'instance': f'instances/instance_{inst}.json',
        'training': {'n_episodes': 1, 'n_eval_episodes': 50, 'n_workers': 16,
                     'eval_seed': 42},
        'agent': {'agent_type': 'clairvoyant',
                  'extra': {'use_dp': True,
                            'time_budget_s': CLAIR_BUDGET_S[n]}},
    }


def _arm_R(inst: str, seed: int, horizon: int, local_search: bool) -> dict:
    cfg = copy.deepcopy(SEQ_TMPL)
    cfg['network'] = 'anaheim'
    cfg['instance'] = f'instances/instance_{inst}.json'
    cfg['seed'] = seed
    tr = cfg['training']
    tr['time_budget'] = BUDGET
    tr['eval_seed'] = 42
    tr['final_eval_episodes'] = R240_EPISODES if horizon >= 240 else 50
    ex = cfg['agent']['extra']
    ex['rollout_horizon'] = int(horizon)
    ex['rollout_policy'] = {
        'agent_type': 'pretrained',
        'config': f'configs/exp3_{_short(inst)}_HT_PT_TS_T_s{seed}.json',
        'load_path': f'results/exp3/{_short(inst)}_HT_PT_TS_T_s{seed}/agent',
    }
    if local_search:
        cfg['agent']['agent_type'] = 'rollout'    # all-at-once MC rollout ...
        cfg['agent']['action_gen'] = 'local_search'   # ... on local-search candidates
    return cfg


def main():
    reg = []

    def emit(inst, arm, cfg, block):
        name = f'exp3_{_short(inst)}_{arm}_s{cfg["seed"]}'
        cfg['run_name'] = f'exp3/{_short(inst)}_{arm}_s{cfg["seed"]}'
        p = HERE / f'{name}.json'
        p.write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{name}.json', 'run_name': None,
                    'seed': None, 'block': block})

    for inst in INSTANCES:
        if not (ROOT / 'instances' / f'instance_{inst}.json').exists():
            raise SystemExit(f'missing instances/instance_{inst}.json — '
                             f'run configs/gen_exp3_instances.py first')
    for inst in INSTANCES:
        for seed in SEEDS:
            emit(inst, 'T', _arm_T(inst, seed), 'A')
            emit(inst, 'HT_PT_T', _arm_HT_PT_T(inst, seed), 'A')
            emit(inst, 'HT_PT_TS_T', _arm_HT_PT_TS_T(inst, seed), 'A')
    n_a = len(reg)
    for inst in INSTANCES:
        for seed in SEEDS:
            for h in R_HORIZONS:
                emit(inst, f'HT_PT_TS_T_R{h}', _arm_R(inst, seed, h, False), 'B')
            emit(inst, 'HT_PT_TS_T_R20ls', _arm_R(inst, seed, 20, True), 'B')
    n_b = len(reg)
    # block C (appended 2026-09-03, AFTER block B so indices 0-279 stay
    # stable): TS_T — dispatchable simultaneously with block B (trains from
    # scratch, no actor dependency).
    for inst in INSTANCES:
        for seed in SEEDS:
            emit(inst, 'TS_T', _arm_TS_T(inst, seed), 'C')
    n_c = len(reg)
    # block D (appended 2026-09-03): clairvoyant floors, deterministic given
    # CRN -> one run per instance; dispatchable any time (no dependencies).
    for inst in INSTANCES:
        cfg = _arm_clairvoyant(inst)
        name = f'exp3_{_short(inst)}_clairvoyant'
        cfg['run_name'] = f'exp3/{_short(inst)}_clairvoyant'
        (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{name}.json', 'run_name': None,
                    'seed': None, 'block': 'D'})

    out = ROOT / 'hpc' / 'registries' / 'exp3.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    print(f'wrote {len(reg)} configs -> {out.name}: '
          f'block A (trained) 0-{n_a - 1}, block B (R wraps) {n_a}-{n_b - 1}, '
          f'block C (TS_T) {n_b}-{n_c - 1}, block D (clairvoyant) '
          f'{n_c}-{len(reg) - 1}')
    print(f'dispatch A:    bash hpc/submit.sh hpc/registries/exp3.json 0-{n_a - 1}')
    print(f'dispatch B+C:  bash hpc/submit.sh hpc/registries/exp3.json '
          f'{n_a}-{n_c - 1}   # after block A completes')
    print(f'dispatch D:    bash hpc/submit.sh hpc/registries/exp3.json '
          f'{n_c}-{len(reg) - 1}   # anytime, parallel to B/C')


if __name__ == '__main__':
    main()
