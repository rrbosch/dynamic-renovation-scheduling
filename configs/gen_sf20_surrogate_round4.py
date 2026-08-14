"""Round-4 additions to the sf20 surrogate experiment (run-5 follow-ups).

APPENDS to hpc/registries/sf20_surrogate.json (never rewrites existing entries,
idempotent on re-run); indices 0-49 stay valid, dispatch the new tail only.

  Exploit the winners:
    sf20surr_dcl_h5_cont   — CONTINUATION of the dcl_h5 winner (3375M, 3 rounds,
      OOS balanced acc still climbing 0.51->0.60): resumes from its ep_2
      checkpoint via training.resume_from with the budget raised to 250000s
      total (~43h more). Writes into the ORIGINAL run dir (run_name unchanged)
      so the snapshot curve stays continuous. Snellius prerequisite: the
      results/exp0_surr/sf20surr_dcl_h5 dir (with checkpoints/) must be present.
    sf20surr_dcl_ppo0      — DCL policy iteration SEEDED FROM PPO: round-0
      base/rollout policy = the trained ppo_surr champion (2936M) instead of the
      valuedensity heuristic (agent_type 'pretrained' loads
      pretrained/sf20surr_ppo_surr). Rollout improvement should give
      round 1 >= the base up to estimation error.
    sf20surr_seqroll_ppo   — rollout-at-EVAL upper-bound probe: sequential MC
      rollout improvement (adaptive Wilcoxon, full-horizon, CRN) wrapped around
      the frozen ppo_surr policy. No training; run.py's final 50-episode CRN
      eval is the result.
    sf20surr_seqroll_dclh5 — same wrapper around the frozen dcl_h5 classifier
      (answers: how much does DCL lose by deploying the classifier instead of
      the rollout-improved policy it was trained to imitate?).

  Short-bootstrap sweep (round-3 headline: monotone toward short):
    sf20surr_adp_surr_ns1 / ns3      — the untested limit n=1 (+ n=3)
    sf20surr_dqn_ns2                 — 2-step TD target for the best value cell
    sf20surr_dqn_initpol             — DQN search seeded from the warmstart heuristic
    sf20surr_dqn_look                — DQN + analytic-lookahead surrogate features
    sf20surr_dqn_ui10                — DQN with update_interval 10 (fresher targets)

  Mechanism re-arms (round-3 arms whose mechanism never engaged / was starved):
    sf20surr_adp_surr_hbase3         — (c) with a WEAK b_h (depth 3, 100 trees)
    sf20surr_adp_surr_buf_lowerr2    — lowest_error_lazy batched eviction
    sf20surr_dcl_mb_h5_decay9        — milder recency decay 0.9
    sf20surr_dcl_mb_h5_decayfull     — decay 0.9 ONLY once full, capacity 1500
                                       (5000 was unreachable in 6 rounds)
    sf20surr_qmc_tr1 / _tr1_symlog   — QMC trust region: max_sweeps 1 = at most
                                       ONE flip off the heuristic seed action

Run:  python configs/gen_sf20_surrogate_round4.py
"""
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REG_PATH = os.path.join(ROOT, 'hpc', 'registries', 'sf20_surrogate.json')

PPO_PRE = {'agent_type': 'pretrained',
           'config': 'configs/sf20surr_ppo_surr.json',
           'load_path': 'pretrained/sf20surr_ppo_surr'}
DCL_PRE = {'agent_type': 'pretrained',
           'config': 'configs/sf20surr_dcl_h5.json',
           'load_path': 'pretrained/sf20surr_dcl_h5'}


def load(name):
    with open(os.path.join(HERE, name), encoding='utf-8') as f:
        return json.load(f)


def emit(cfg, name, run_name=None):
    # Round-4 results live under results/exp0_surr_round4/ — the exp0_surr dir
    # accumulated ~10 GB over rounds 1-3 and each download tarballs the whole
    # experiment folder. The shared-CRN evaluation keys on (phase, seed,
    # episode) only, so results stay directly comparable across folders.
    cfg['run_name'] = run_name if run_name is not None else f'exp0_surr_round4/{name}'
    path = os.path.join(HERE, f'{name}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2)
    print(f'wrote {path}')
    return f'configs/{name}.json'


def main():
    new_entries = []

    # ---- dcl_h5 continuation (own round-4 dir; explicit resume) ----------
    # resume_from still points at the ROUND-2 run's checkpoint (that dir must
    # exist on Snellius); new snapshots/checkpoints land in the round-4 dir,
    # with elapsed continuing from ~94989s (snapshot names stay distinct).
    cont = load('sf20surr_dcl_h5.json')
    cont['training']['time_budget'] = 250_000        # total incl. the 94989s done
    cont['training']['resume_from'] = \
        'results/exp0_surr/sf20surr_dcl_h5/checkpoints/ep_2'
    new_entries.append(emit(cont, 'sf20surr_dcl_h5_cont'))

    # ---- DCL policy iteration seeded from the PPO champion ---------------
    ppo0 = load('sf20surr_dcl_h5.json')
    ppo0['agent']['extra']['heuristic_policy'] = {
        'agent_type': 'pretrained',
        'extra': {'config': PPO_PRE['config'], 'load_path': PPO_PRE['load_path']},
    }
    new_entries.append(emit(ppo0, 'sf20surr_dcl_ppo0'))

    # ---- rollout-at-eval wrappers (no training; final 50-ep CRN eval) ----
    for name, pre in (('sf20surr_seqroll_ppo', PPO_PRE),
                      ('sf20surr_seqroll_dclh5', DCL_PRE)):
        cfg = {
            'network': 'sioux_falls',
            'tap_backend': 'fast',
            'seed': 42,
            'instance': 'instances/instance_sf20.json',
            'training': {'n_episodes': 0, 'n_eval_episodes': 50, 'n_workers': 16,
                         'time_budget': 0},
            'agent': {
                'agent_type': 'sequential_rollout',
                'extra': {
                    'rollout_policy': dict(pre),
                    'rollout_selection': 'adaptive',
                    'p_threshold': 0.02, 'min_rollouts': 20, 'max_rollouts': 100,
                    'rollout_batch': 5,
                    'initial_action': 'policy',      # seed search at the base action
                    'rollout_horizon': None,         # full horizon — quality first
                    'action_threshold': 0.5,
                },
            },
        }
        new_entries.append(emit(cfg, name))

    # ---- short-bootstrap sweep -------------------------------------------
    adp_base = load('sf20surr_adp_surr_seq.json')
    for n in (1, 3):
        v = copy.deepcopy(adp_base)
        v['agent']['extra']['n_step'] = n
        new_entries.append(emit(v, f'sf20surr_adp_surr_ns{n}'))

    dqn = load('sf20surr_dqn.json')
    ns2 = copy.deepcopy(dqn)
    ns2['agent']['extra']['td_n'] = 2
    new_entries.append(emit(ns2, 'sf20surr_dqn_ns2'))

    initpol = copy.deepcopy(dqn)
    initpol['agent']['extra']['init_action'] = 'policy'
    new_entries.append(emit(initpol, 'sf20surr_dqn_initpol'))

    look = load('sf20surr_dqn_surr.json')
    look['agent']['extra']['surrogate_features'] = 'lookahead'
    look['agent']['extra']['lookahead_K'] = 8
    new_entries.append(emit(look, 'sf20surr_dqn_look'))

    ui10 = copy.deepcopy(dqn)
    ui10['training']['update_interval'] = 10
    new_entries.append(emit(ui10, 'sf20surr_dqn_ui10'))

    # ---- mechanism re-arms -----------------------------------------------
    hbase3 = load('sf20surr_adp_surr_hbase2.json')
    hbase3['agent']['extra']['hbase_xgb'] = {'max_depth': 3, 'n_estimators': 100}
    new_entries.append(emit(hbase3, 'sf20surr_adp_surr_hbase3'))

    lowerr2 = load('sf20surr_adp_surr_buf_lowerr.json')
    lowerr2['training']['buffer_strategy'] = 'lowest_error_lazy'
    new_entries.append(emit(lowerr2, 'sf20surr_adp_surr_buf_lowerr2'))

    mb = load('sf20surr_dcl_mb_h5.json')
    d9 = copy.deepcopy(mb)
    d9['agent']['extra']['buffer_recency_decay'] = 0.9
    new_entries.append(emit(d9, 'sf20surr_dcl_mb_h5_decay9'))

    dfull = copy.deepcopy(mb)
    dfull['agent']['extra'].update({'buffer_recency_decay': 0.9,
                                    'decay_only_when_full': True,
                                    'label_buffer_capacity': 1500})
    new_entries.append(emit(dfull, 'sf20surr_dcl_mb_h5_decayfull'))

    for base, name in (('sf20surr_qmc.json', 'sf20surr_qmc_tr1'),
                       ('sf20surr_qmc_symlog.json', 'sf20surr_qmc_tr1_symlog')):
        v = load(base)
        v['agent']['extra']['max_sweeps'] = 1
        new_entries.append(emit(v, name))

    # ---- append to the registry (idempotent, never rewrites existing) ----
    with open(REG_PATH, encoding='utf-8') as f:
        registry = json.load(f)
    existing = {e['config'] for e in registry}
    added = 0
    for c in new_entries:
        if c not in existing:
            registry.append({'config': c, 'run_name': None, 'seed': None})
            added += 1
    with open(REG_PATH, 'w', encoding='utf-8') as f:
        json.dump(registry, f, indent=2)
    first_new = len(registry) - added
    print(f'registry: {len(registry)} entries ({added} appended; '
          f'dispatch the new tail with array {first_new}-{len(registry) - 1})')


if __name__ == '__main__':
    main()
