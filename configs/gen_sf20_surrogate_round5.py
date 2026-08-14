"""Round-5 additions to the sf20 surrogate experiment (post-round-4 analysis).

APPENDS to hpc/registries/sf20_surrogate.json (idempotent; never rewrites
existing entries) — dispatch the new tail only. Plan: report §9f (A–I).

  Deploy/cheapen the round-4 winner (seqroll_ppo 2733M):
    seqroll_ppo_h5 / _h10 / _h20 — rollout-horizon ladder (full ~188 → 5/10/20
      epochs): how much of the +5.3% paired gain survives at 10–40x less
      eval-time compute? (dcl_h5's oracle already carried signal at h=5.)
    seqroll_dclh5 — RE-DISPATCH of the round-4 no-show (prereq: upload
      pretrained/sf20surr_dcl_h5 to Snellius — verify before submit!).

  True DAgger (§9f-G; Ross et al. 2011):
    dcl_h5_dagger — dcl_h5 with an unbounded label aggregate: FIFO buffer with
      unreachable capacity ⇒ every round refits on ALL rounds' labels, each
      round labeling states visited by the CURRENT policy (no-regret
      stability vs the round-4 fresh-only degradation). 6 rounds, 250k s.

  Gated promotion + decoupled acting (§9f-H; training.gated_updates):
    dqn_look_gated  — best value cell + accept-if-better VFA promotion on a
      16-episode paired-CRN "gate" block (attacks the 4.5–6.9G refit churn).
    adp_ns2_gated   — the ADP optimum (n=2) under the same gate.

  Warm-start boosting (§9f-H(iii); agent.extra.vf_warm_refit):
    dqn_look_warm   — incremental refits (200 trees/refit, 2000-tree cap with
      oldest-first forgetting) instead of 10k-tree from-scratch resamples.

  Architecture arms (§9f-I / §9f-Q):
    adp_ns2_mono / dqn_look_mono — monotone-constrained XGBoost V'
      (cost-to-go non-decreasing in every d_i, n_fail_i; extra.monotone_vf).
    adp_ns2_sep     — SeparableValueFn: per-asset additive ridge basis +
      global concurrency coupling (Powell-style; low-variance probe).
    dqn_gnn         — GNNValueFn: GAT over the link graph (TD(0) target; the
      structural bet — first architecture that sees network topology).

  Learned heuristic selection (§9f-F; PortfolioGenerator):
    adp_portfolio_ppo — action_gen 'portfolio' with the tuned valuedensity,
      reactive, worstfirst, leadtime AND the pretrained ppo_surr champion as
      members; V' (n=2, gated) learns which expert to follow per state.
      Prereq: pretrained/sf20surr_ppo_surr on Snellius.

  PPO consolidation (§9f-E):
    ppo_surr_s43 / _s44 — training-seed replication of the champion (paper
      error bars over training seeds, not just CRN eval episodes).

Run:  python configs/gen_sf20_surrogate_round5.py
"""
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REG_PATH = os.path.join(ROOT, 'hpc', 'registries', 'sf20_surrogate.json')

PPO_PRE = {'agent_type': 'pretrained',
           'extra': {'config': 'configs/sf20surr_ppo_surr.json',
                     'load_path': 'pretrained/sf20surr_ppo_surr'}}


def load(name):
    with open(os.path.join(HERE, name), encoding='utf-8') as f:
        return json.load(f)


def emit(cfg, name):
    cfg['run_name'] = f'exp0_surr_round5/{name}'
    path = os.path.join(HERE, f'{name}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2)
    print(f'wrote {path}')
    return f'configs/{name}.json'


def main():
    new_entries = []

    # ---- seqroll horizon ladder ------------------------------------------
    sq = load('sf20surr_seqroll_ppo.json')
    for h in (5, 10, 20):
        v = copy.deepcopy(sq)
        v['agent']['extra']['rollout_horizon'] = h
        new_entries.append(emit(v, f'sf20surr_seqroll_ppo_h{h}'))

    # seqroll_dclh5 re-dispatch: config unchanged from round 4 — only the
    # registry entry is (re-)appended so the array picks it up again.
    new_entries.append('configs/sf20surr_seqroll_dclh5.json')

    # ---- true DAgger for the DCL loop ------------------------------------
    dag = load('sf20surr_dcl_h5.json')
    dag['agent']['extra']['n_rounds'] = 6
    dag['agent']['extra']['label_buffer_capacity'] = 1_000_000_000  # unbounded
    dag['agent']['extra']['label_buffer_policy'] = 'fifo'           # never evicts
    dag['training']['time_budget'] = 250_000
    new_entries.append(emit(dag, 'sf20surr_dcl_h5_dagger'))

    # ---- gated promotion (decoupled acting/learning) ---------------------
    for base, name in (('sf20surr_dqn_look.json', 'sf20surr_dqn_look_gated'),
                       ('sf20surr_adp_surr_ns2.json', 'sf20surr_adp_ns2_gated')):
        v = load(base)
        v['training']['gated_updates'] = True
        v['training']['gate_episodes'] = 16
        new_entries.append(emit(v, name))

    # ---- warm-start boosting with tree forgetting ------------------------
    warm = load('sf20surr_dqn_look.json')
    warm['agent']['extra']['vf_warm_refit'] = {'trees_per_refit': 200,
                                               'max_trees': 2000}
    new_entries.append(emit(warm, 'sf20surr_dqn_look_warm'))

    # ---- monotone-constrained XGBoost V' ---------------------------------
    for base, name in (('sf20surr_adp_surr_ns2.json', 'sf20surr_adp_ns2_mono'),
                       ('sf20surr_dqn_look.json', 'sf20surr_dqn_look_mono')):
        v = load(base)
        v['agent']['extra']['monotone_vf'] = True
        new_entries.append(emit(v, name))

    # ---- separable (per-asset additive ridge) V' -------------------------
    sep = load('sf20surr_adp_surr_ns2.json')
    sep['agent']['value_fn'] = 'separable'
    new_entries.append(emit(sep, 'sf20surr_adp_ns2_sep'))

    # ---- GNN value fn (GAT over the link graph) --------------------------
    gnn = load('sf20surr_dqn_look.json')
    gnn['agent']['value_fn'] = 'gnn'
    # graph-native features replace the flat surrogate-feature augmenter
    gnn['agent']['extra'].pop('surrogate_features', None)
    gnn['agent']['extra'].pop('lookahead_K', None)
    new_entries.append(emit(gnn, 'sf20surr_dqn_gnn'))

    # ---- learned heuristic selection with the PPO champion as a member ---
    pf = load('sf20surr_adp_portfolio.json')
    pf['agent']['extra']['n_step'] = 2                  # round-3/4 ADP optimum
    pf['agent']['extra']['portfolio'].append(copy.deepcopy(PPO_PRE))
    pf['training']['gated_updates'] = True
    pf['training']['gate_episodes'] = 16
    new_entries.append(emit(pf, 'sf20surr_adp_portfolio_ppo'))

    # ---- lasso-thinned VFA (local lasso_thinning library) ----------------
    # The library's RL case-study winner recipe, on the best value cell:
    # gentle boosting continuation (warm refit = the "boost-on" pool) +
    # episode-GROUPED no-loss certificate (tolerance 0, cv) + compiled pruned
    # deployment with full-pool fallback. dqn_look_warm is the warm-only
    # control, so thin-vs-warm isolates the thinning effect.
    # Snellius prerequisite: pip install -e the Lasso_ensemble_thinning repo.
    thin = load('sf20surr_dqn_look.json')
    thin['agent']['extra']['vf_warm_refit'] = {'trees_per_refit': 200,
                                               'max_trees': 2000}
    thin['agent']['extra']['vf_thinning'] = {'tolerance': 0.0, 'val_split': 'cv',
                                             'grouped': True, 'max_rows': 20000}
    new_entries.append(emit(thin, 'sf20surr_dqn_look_thin'))

    # ---- Expert iteration: amortize seqroll into the PPO actor (§9f-A) ---
    exit_cfg = {
        'network': 'sioux_falls',
        'tap_backend': 'fast',
        'seed': 42,
        'instance': 'instances/instance_sf20.json',
        'training': {'time_budget': 86400, 'n_eval_episodes': 50, 'n_workers': 16,
                     'gate_episodes': 16, 'defer_eval': True,
                     'snapshot_interval_seconds': 0},
        'agent': {
            'agent_type': 'exit',
            'extra': {
                'ppo': dict(PPO_PRE['extra']),   # apprentice seed = the champion
                'n_iterations': 6,
                'n_label_episodes': 16,
                'rollout_horizon': 10,           # short-horizon expert (affordable)
                'bc_epochs': 30,
            },
        },
    }
    new_entries.append(emit(exit_cfg, 'sf20surr_exit_ppo'))

    # ---- PPO champion training-seed replication --------------------------
    for seed in (43, 44):
        v = load('sf20surr_ppo_surr.json')
        v['seed'] = seed
        new_entries.append(emit(v, f'sf20surr_ppo_surr_s{seed}'))

    # ---- append to the registry (idempotent) -----------------------------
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
