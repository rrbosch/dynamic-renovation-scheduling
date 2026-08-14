"""Round-2 additions to the sf20 surrogate experiment (run-3 follow-ups).

APPENDS to hpc/registries/sf20_surrogate.json (never rewrites existing entries,
idempotent on re-run) so the earlier indices 0-16 stay valid and only the new
tail needs dispatching. New arms:

  DCL shorter horizons (round 1 took 30-40h even at h20 — h10/h5 make multiple
  policy-iteration rounds reachable; VFA tail bootstrap auto-enabled):
    sf20surr_dcl_h10, sf20surr_dcl_surr_h10, sf20surr_dcl_h5, sf20surr_dcl_surr_h5

  PPO isolation ablation (the run-1..3 confound: the surrogate arm changed BOTH
  phase-0-env and phase-1 fidelity):
    sf20surr_ppo_phase0real — NO surrogate, but Phase 0 on the real env.
      vs ppo (plain) isolates the phase-0-env effect; vs ppo_surr isolates the
      F2-phase-1 effect.

  PPO actor-architecture variants (on the winning ppo_surr base):
    sf20surr_ppo_surr_wide     — flat MLP, hidden [256,256] (base is [64,64])
    sf20surr_ppo_surr_perasset — PerAssetPolicyNetwork (shared per-asset MLP
      over the 9-feature asset observations; agents/fn/policy.py)

Run:  python configs/gen_sf20_surrogate_round2.py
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

    # ---- DCL h10 / h5 (± surrogate) -------------------------------------
    dcl_full = load('sf20surr_dcl.json')          # already-emitted round-1 base
    dcl_surr_full = load('sf20surr_dcl_surr.json')
    for h in (10, 5):
        plain = copy.deepcopy(dcl_full)
        plain['agent']['extra']['rollout_horizon'] = h
        new_entries.append(emit(plain, f'sf20surr_dcl_h{h}'))

        s = copy.deepcopy(dcl_surr_full)
        s['agent']['extra']['rollout_horizon'] = h
        new_entries.append(emit(s, f'sf20surr_dcl_surr_h{h}'))

    # ---- PPO phase-0-env isolation ablation ------------------------------
    ppo = load('sf20surr_ppo.json')
    iso = copy.deepcopy(ppo)
    iso['training']['curriculum_phase0_on_real_env'] = True
    new_entries.append(emit(iso, 'sf20surr_ppo_phase0real'))

    # ---- PPO actor-architecture variants (ppo_surr base) -----------------
    ppo_surr = load('sf20surr_ppo_surr.json')
    wide = copy.deepcopy(ppo_surr)
    wide['agent']['extra']['hidden_dims'] = [256, 256]
    new_entries.append(emit(wide, 'sf20surr_ppo_surr_wide'))

    pa = copy.deepcopy(ppo_surr)
    pa['agent']['extra']['actor_arch'] = 'per_asset'
    new_entries.append(emit(pa, 'sf20surr_ppo_surr_perasset'))

    # ---- ADP representation/target fixes (run-3 diagnosis: representation,
    # not fidelity, is ADP's binding constraint) — on the adp_surr_seq base ----
    adp_base = load('sf20surr_adp_surr_seq.json')
    sfeat = copy.deepcopy(adp_base)                  # (a) I4 static features
    sfeat['agent']['extra']['surrogate_features'] = 'static'
    new_entries.append(emit(sfeat, 'sf20surr_adp_surr_sfeat'))

    look = copy.deepcopy(adp_base)                   # (b) + analytic lookahead
    look['agent']['extra']['surrogate_features'] = 'lookahead'
    look['agent']['extra']['lookahead_K'] = 8
    new_entries.append(emit(look, 'sf20surr_adp_surr_look'))

    hbase = copy.deepcopy(adp_base)                  # (c) heuristic-state baseline
    hbase['agent']['extra']['advantage_baseline'] = 'heuristic_state'
    new_entries.append(emit(hbase, 'sf20surr_adp_surr_hbase'))

    # ---- DCL mini-batch rounds (± surrogate), h20/h10/h5 -----------------
    # Round budget chopped 10x (samples_per_round 5000 -> 500) + FIFO label
    # buffer at the ORIGINAL round size (5000 states): rounds are ~10x cheaper
    # so policy iteration actually iterates, while the classifier still trains
    # on the same data volume (sliding window over the last ~10 rounds' oracle
    # labels). n_rounds raised to match the budget in iterations.
    for h in (20, 10, 5):
        for surr_on, tag in ((False, ''), (True, '_surr')):
            base = load(f'sf20surr_dcl{tag}.json')
            base['agent']['extra'].update({
                'rollout_horizon': h,
                'samples_per_round': 500,
                'label_buffer_capacity': 5000,
                'n_rounds': 1000,
            })
            new_entries.append(emit(base, f'sf20surr_dcl{tag}_mb_h{h}'))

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
