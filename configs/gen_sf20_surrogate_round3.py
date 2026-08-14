"""Round-3 additions to the sf20 surrogate experiment (run-4 follow-ups).

APPENDS to hpc/registries/sf20_surrogate.json (never rewrites existing entries,
idempotent on re-run) so indices 0-32 stay valid and only the new tail needs
dispatching. New arms (single-change ablations off the round-1/2 bases):

  DCL — attack the run-4 diagnosis (mini-batch rounds iterate more but stale
  unweighted labels dilute the fit; canonical rounds barely iterate):
    sf20surr_dcl_h5_cpi          — CPI-style blending (Kakade & Langford 2002)
      on the canonical h5 winner: act() mixes pi_new/pi_old per decision with
      prob alpha/1-alpha (deterministic keyed coin), damping policy oscillation
      between rounds.
    sf20surr_dcl_mb_h5_decay     — mini-batch rounds + recency-WEIGHTED fit
      (decay^age per round of age; direct fix for the stale-label dilution).
    sf20surr_dcl_mb_h5_balanced  — mini-batch rounds + 'balanced' buffer
      retention (evict fewest-non-none-label states first; protects the rare
      acting states that carry the cost signal).
    sf20surr_dcl_mb_h5_reservoir — mini-batch rounds + uniform reservoir over
      the whole label stream (long memory instead of a sliding window).

  ADP VFA representation/target arms (adp_surr_seq base: surrogate-in-search,
  init_action policy, epoch advantage baseline, n_step 4, knockout buffer):
    sf20surr_adp_surr_symlog     — symlog value-target transform (the
      surrogate's measured win on heavy-tailed euro targets: 0.89->0.95 rank
      accuracy).
    sf20surr_adp_surr_rank       — LambdaRank VFA (isotonic-calibrated back to
      euros): optimize the ranking objective the action search actually needs.
    sf20surr_adp_surr_decomp     — decomposed value heads: separate XGBoost
      heads for the maint+risk and travel components of the return
      (V' = V'_mr + V'_tv); per-head metrics show WHICH part the VFA fails on.
    sf20surr_adp_surr_hbase2     — heuristic-state baseline (c), RE-RUN of the
      hbase arm after the fix: b_h(s) is now frozen on a PURE-heuristic
      pre-pass (training.hbase_episodes on phase 'hbase_baseline') instead of
      the explore_flip-contaminated first batch that sank the 20.1G run-4 arm.
      Config JSON is identical to sf20surr_adp_surr_hbase; the fix is in code.
    sf20surr_adp_surr_buf_fifo   — buffer strategy ablation (base = knockout)
    sf20surr_adp_surr_buf_lowerr — buffer strategy ablation: lowest_error
    sf20surr_adp_surr_ns2/8/16   — n-step target sweep around the base n=4

  DQN / state-action Q (does seeing the ACTION beat the post-decision
  encoding, where acting and waiting look nearly identical in feature space?):
    sf20surr_dqn                 — plain DQN (TD(0) on s_next), first sf20 run
    sf20surr_dqn_surr            — + surrogate-in-search (exact-commit)
    sf20surr_qmc                 — MC fitted-Q on [state (+) action one-hot];
      steepest-descent flip search scored by Q directly (NO env cost calls in
      the search — the immediate cost lives inside Q).
    sf20surr_qmc_symlog          — QMC + symlog Q-target transform

Run:  python configs/gen_sf20_surrogate_round3.py
"""
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REG_PATH = os.path.join(ROOT, 'hpc', 'registries', 'sf20_surrogate.json')


def load(name):
    with open(os.path.join(HERE, name), encoding='utf-8') as f:
        return json.load(f)


def emit(cfg, name):
    cfg['run_name'] = f'exp0_surr/{name}'
    path = os.path.join(HERE, f'{name}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2)
    print(f'wrote {path}')
    return f'configs/{name}.json'


def main():
    new_entries = []

    # ---- DCL: CPI blending on the canonical h5 winner --------------------
    dcl_h5 = load('sf20surr_dcl_h5.json')
    cpi = copy.deepcopy(dcl_h5)
    cpi['agent']['extra']['cpi_alpha'] = 0.5
    new_entries.append(emit(cpi, 'sf20surr_dcl_h5_cpi'))

    # ---- DCL mini-batch buffer variants (mb_h5 base) ---------------------
    mb_h5 = load('sf20surr_dcl_mb_h5.json')
    decay = copy.deepcopy(mb_h5)
    decay['agent']['extra']['buffer_recency_decay'] = 0.7
    new_entries.append(emit(decay, 'sf20surr_dcl_mb_h5_decay'))

    for policy in ('balanced', 'reservoir'):
        v = copy.deepcopy(mb_h5)
        v['agent']['extra']['label_buffer_policy'] = policy
        new_entries.append(emit(v, f'sf20surr_dcl_mb_h5_{policy}'))

    # ---- ADP VFA arms (adp_surr_seq base) --------------------------------
    adp_base = load('sf20surr_adp_surr_seq.json')

    symlog = copy.deepcopy(adp_base)
    symlog['agent']['extra']['value_target_transform'] = 'symlog'
    new_entries.append(emit(symlog, 'sf20surr_adp_surr_symlog'))

    rank = copy.deepcopy(adp_base)
    rank['agent']['value_fn'] = 'ranking'
    new_entries.append(emit(rank, 'sf20surr_adp_surr_rank'))

    decomp = copy.deepcopy(adp_base)
    decomp['agent']['value_fn'] = 'decomposed'
    new_entries.append(emit(decomp, 'sf20surr_adp_surr_decomp'))

    # (c) re-run: identical JSON to sf20surr_adp_surr_hbase — the pure-heuristic
    # b_h pre-pass fix lives in training/trainer.py, not in the config.
    hbase2 = copy.deepcopy(adp_base)
    hbase2['agent']['extra']['advantage_baseline'] = 'heuristic_state'
    new_entries.append(emit(hbase2, 'sf20surr_adp_surr_hbase2'))

    for strat, tag in (('fifo', 'fifo'), ('lowest_error', 'lowerr')):
        v = copy.deepcopy(adp_base)
        v['training']['buffer_strategy'] = strat
        new_entries.append(emit(v, f'sf20surr_adp_surr_buf_{tag}'))

    for n in (2, 8, 16):
        v = copy.deepcopy(adp_base)
        v['agent']['extra']['n_step'] = n
        new_entries.append(emit(v, f'sf20surr_adp_surr_ns{n}'))

    # ---- DQN / QMC state-action arms (adp plain base: 16 workers) --------
    adp_plain = load('sf20surr_adp.json')

    dqn = copy.deepcopy(adp_plain)
    dqn['agent']['agent_type'] = 'dqn'
    # DQN has no action-search seed / n-step / baseline in these arms: TD(0)
    # target, search from do-nothing. truncation_mode 'none' (stop at T):
    # env.step's `done` stays True for EVERY tail step, so horizon_rollout
    # would zero the bootstrap on all tail transitions and teach V toward the
    # single-step cost there. Standard finite-horizon DQN instead.
    dqn['agent']['extra'] = {}
    dqn['training']['truncation_mode'] = 'none'
    new_entries.append(emit(dqn, 'sf20surr_dqn'))

    dqn_surr = copy.deepcopy(load('sf20surr_adp_surr_seq.json'))
    dqn_surr['agent']['agent_type'] = 'dqn'
    dqn_surr['agent']['extra'] = {}
    dqn_surr['training']['truncation_mode'] = 'none'
    new_entries.append(emit(dqn_surr, 'sf20surr_dqn_surr'))

    for tag, transform in (('', 'identity'), ('_symlog', 'symlog')):
        qmc = copy.deepcopy(adp_plain)
        qmc['agent']['agent_type'] = 'qmc'
        qmc['agent']['extra'] = {'init_action': 'policy'}
        if transform != 'identity':
            qmc['agent']['extra']['value_target_transform'] = transform
        new_entries.append(emit(qmc, f'sf20surr_qmc{tag}'))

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
