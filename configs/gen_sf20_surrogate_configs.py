"""Generate the sf20 surrogate experiment configs (surrogate roadmap step-2 arms).

Seven configs derived from the tuned Exp-0 sf20 bases, differing ONLY in the
surrogate/parallelism knobs so every ± comparison is paired:

  dcl            sf20_dcl_seq_xgb        exact oracle            (n_workers 16)
  dcl_surr       + travel_surrogate      F2 oracle rollouts      (n_workers 16)
  adp            sf20_adp2_xgb_abon_ns4  exact search            (n_workers 16)
  adp_surr_seq   + travel_surrogate      F2 search, sequential   (n_workers 1)
  adp_surr_par   + travel_surrogate      F2 search, parallel     (n_workers 16,
                                         update_interval 50 = base, so the
                                         seq/par pair differs ONLY in
                                         parallelization — one pool per
                                         50-episode update batch)
  ppo            sf20_ppo_curriculum     F1 additive curriculum  (n_workers 16,
                                         update_interval 16 — batched parallel
                                         collection, new in ppo_trainer)
  ppo_surr       + travel_surrogate      F0->F3 phase0 + F2 phase1 curriculum
                                         (same parallel settings)

n_workers rationale (report §8 speed test): DCL scales ~linearly; surrogate-ADP
is fastest sequential at the tuned update_interval=50 (its episodes are
dominated by all-core batched XGBoost predicts), and only wins parallel with
one big batch per update — hence the seq/par pair. PPO batches are new; the
plain/surr pair keeps them identical.

Run:  python configs/gen_sf20_surrogate_configs.py
Writes configs/sf20surr_*.json + hpc/registries/sf20_surrogate.json.
"""
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

TS_BLOCK = {
    'enabled': True,
    'min_labels': 100,
    'refit_every': 100,
    'label_every_episodes': 10,
    'label_top_y': 5,
    'promote_after': 0,
    'fallback': 'additive',
    'feature_set': 'engineered',
    'target_transform': 'symlog',
}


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
    entries = []

    # ---- DCL pair (full-horizon rollouts) -------------------------------
    base = load('sf20_dcl_seq_xgb.json')
    entries.append(emit(copy.deepcopy(base), 'sf20surr_dcl'))

    surr = copy.deepcopy(base)
    surr['training']['travel_surrogate'] = dict(TS_BLOCK)
    entries.append(emit(surr, 'sf20surr_dcl_surr'))

    # ---- DCL truncated-horizon variants (±surrogate) --------------------
    # rollout_horizon = T/2, T/4, T/8 (T from the instance). Setting it also
    # switches on the VFA tail bootstrap (DCLTrainer builds the value_fn when
    # rollout_horizon is not None), so short rollouts still value the long-run
    # cost-to-go. Motivation (run-2 post-mortem): round >= 1 rollouts run the
    # trained classifier as policy — rollout length directly multiplies the
    # classifier-predict bill, which time-limit-killed the full-horizon rounds.
    with open(os.path.join(ROOT, 'instances', 'instance_sf20.json'), encoding='utf-8') as f:
        _inst = json.load(f)
    T = round(_inst['years'] / _inst['dt'])
    for frac in (2, 4, 8):
        h = T // frac
        plain = copy.deepcopy(base)
        plain['agent']['extra']['rollout_horizon'] = h
        entries.append(emit(plain, f'sf20surr_dcl_h{h}'))

        s = copy.deepcopy(base)
        s['training']['travel_surrogate'] = dict(TS_BLOCK)
        s['agent']['extra']['rollout_horizon'] = h
        entries.append(emit(s, f'sf20surr_dcl_surr_h{h}'))

    # ---- ADP triple -----------------------------------------------------
    base = load('sf20_adp2_xgb_abon_ns4.json')
    entries.append(emit(copy.deepcopy(base), 'sf20surr_adp'))

    seq = copy.deepcopy(base)
    seq['training']['travel_surrogate'] = dict(TS_BLOCK)
    seq['training']['n_workers'] = 1
    entries.append(emit(seq, 'sf20surr_adp_surr_seq'))

    par = copy.deepcopy(base)
    par['training']['travel_surrogate'] = dict(TS_BLOCK)
    par['training']['n_workers'] = 16
    # update_interval stays at the base's 50: seq vs par differ only in
    # parallelization (one pool per 50-episode update batch).
    entries.append(emit(par, 'sf20surr_adp_surr_par'))

    # ---- ADP variant pairs (± surrogate, sequential n_workers=1 form) ----
    # nn_abon_ns4: neural-VF counterpart — does the surrogate effect generalize
    # across the VF family? xgb_abon_nsfull: full-MC-target control — n_step=4
    # bootstraps off V', so a weak V' compounds; nsfull is the robust target.
    # (aboff and ctrl_* variants deliberately omitted: advantage-baseline is ON
    # by decision, and the controls probe warmstart/buffer machinery orthogonal
    # to the surrogate question.)
    for variant in ('nn_abon_ns4', 'xgb_abon_nsfull'):
        vbase = load(f'sf20_adp2_{variant}.json')
        entries.append(emit(copy.deepcopy(vbase), f'sf20surr_adp_{variant}'))

        vsurr = copy.deepcopy(vbase)
        vsurr['training']['travel_surrogate'] = dict(TS_BLOCK)
        vsurr['training']['n_workers'] = 1
        entries.append(emit(vsurr, f'sf20surr_adp_{variant}_surr'))

    # ---- PPO pair (batched parallel collection, update_interval 16) -----
    base = load('sf20_ppo_curriculum.json')
    base['training']['update_interval'] = 16
    base['training']['n_workers'] = 16
    entries.append(emit(copy.deepcopy(base), 'sf20surr_ppo'))

    surr = copy.deepcopy(base)
    surr['training']['travel_surrogate'] = dict(TS_BLOCK)
    # curriculum_phase0_on_real_env defaults to True with the surrogate
    # (build_experiment); curriculum_additive_travel is superseded by F2.
    entries.append(emit(surr, 'sf20surr_ppo_surr'))

    # ---- registry --------------------------------------------------------
    registry = [{'config': c, 'run_name': None, 'seed': None} for c in entries]
    reg_path = os.path.join(ROOT, 'hpc', 'registries', 'sf20_surrogate.json')
    with open(reg_path, 'w', encoding='utf-8') as f:
        json.dump(registry, f, indent=2)
    print(f'wrote {reg_path} ({len(registry)} configs)')


if __name__ == '__main__':
    main()
