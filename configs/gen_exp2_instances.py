"""Exp 2 — the multi-instance family (EXPERIMENTS.md W4; PAPER_PLAN decision #8).

Writes configs/exp2 configs + hpc/registries/exp2_instances.json for 7 instances
x the exp-1 method set at 1 seed (42), eval_seed 42, 50 shared-CRN episodes.

Three dependency stages per instance (dispatch in order, resync between):
  T (tune):  optuna valuedensity                       -> best_params.json
  B (train): ppo_surr + ppo_nosurr, dcl_h{3,5,10,20}, dqn_look + dqn_nosurr
             (48 h each, exp2b/ namespace; valuedensity nodes tuned by T; the
             _nosurr twins disable the travel surrogate — PPO falls back to the
             F1 additive curriculum, DQN drops its surrogate lookahead features)
  C (wrap):  portfolio, seqroll_h20                    (PPO member/base = exp2b actor)
Clairvoyant floors ran in the 24 h round (exp2/) and are not re-run here.

Derivation: each method config is the sf20 champion config with the instance,
network, run_name and eval_seed swapped, and EVERY embedded
{"agent_type": "valuedensity"} node (curriculum heuristic, warmstart base,
portfolio member, rollout base) re-tuned from
results/exp2/<inst>_optuna_valuedensity/best_params.json when it exists —
otherwise the sf20-tuned params are kept (fallback, with a warning). Re-run
this script after stage T (and again after B) to bake in the tuned params:
  python configs/gen_exp2_instances.py

sf20_noisy is derived directly from instances/instance_sf20.json (alpha0
0.8 -> 0.2, beta rescaled to keep E[lifespan]; everything else — links, d_init,
lengths — byte-identical) so it is the exactly-paired predictability variant.
"""
from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REG = ROOT / 'hpc' / 'registries'

SEED = 42
EVAL_SEED = 42
NOISY_ALPHA0 = 0.2
# Default training budget for stage B/C (raised 24h -> 48h, 2026-08-24: the
# 24 h wall left Anaheim DCL loops at round 0/1 and two DQN arms without
# snapshots; PPO curriculum phases scale with the budget).
BUDGET_TRAIN = 172_800
DCL_HORIZONS = (3, 5, 10, 20)   # optimal lookahead unknown off-sf20


INSTANCES = {
    'sf20_noisy':      ('sioux_falls', 'instances/instance_sf20_noisy.json'),
    'sf38_full':       ('sioux_falls', 'instances/instance_sf38_full.json'),
    'ana20':           ('anaheim',     'instances/instance_ana20.json'),
    'ana40_corridor':  ('anaheim',     'instances/instance_ana40_corridor.json'),
    'ana40_dispersed': ('anaheim',     'instances/instance_ana40_dispersed.json'),
    'ana80':           ('anaheim',     'instances/instance_ana80.json'),
    'ana150':          ('anaheim',     'instances/instance_ana150.json'),
}

CHAMPION_CFGS = {
    'ppo_surr':    'sf20surr_ppo_surr.json',
    'dcl_h5':      'sf20surr_dcl_h5.json',
    'dqn_look':    'sf20surr_dqn_look.json',
    'clairvoyant': 'sf20_clairvoyant.json',
    'portfolio':   'sf20surr_adp_portfolio_ppo.json',
    'seqroll_h20': 'sf20surr_seqroll_ppo_h20.json',
}


def make_sf20_noisy() -> None:
    src = json.loads((ROOT / 'instances' / 'instance_sf20.json').read_text())
    inst = copy.deepcopy(src)
    e_fail = [b / a for a, b in zip(src['alpha0'], src['beta'])]   # = 14.0
    inst['alpha0'] = [NOISY_ALPHA0] * len(src['alpha0'])
    inst['beta'] = [NOISY_ALPHA0 * ef for ef in e_fail]            # keep E[lifespan]
    inst['instance_id'] = str(uuid.uuid4())
    inst['derived_from'] = {'instance': 'instances/instance_sf20.json',
                            'instance_id': src.get('instance_id'),
                            'change': f'alpha0 0.8 -> {NOISY_ALPHA0} (predictability '
                                      f'variant; lifespan CV 0.22 -> ~0.45); beta '
                                      f'rescaled to preserve E[lifespan]=14y; links, '
                                      f'd_init, lengths identical (paired instance)'}
    out = ROOT / 'instances' / 'instance_sf20_noisy.json'
    out.write_text(json.dumps(inst, indent=2) + '\n')
    print(f'wrote {out.name} (paired alpha0={NOISY_ALPHA0} variant of instance_sf20)')


def _retune_valuedensity(node, params: dict | None, hits: list) -> None:
    """Recursively replace the extra-params of every valuedensity agent node."""
    if isinstance(node, dict):
        if node.get('agent_type') == 'valuedensity' and params is not None:
            node['extra'] = dict(params)
            hits.append(True)
        for v in node.values():
            _retune_valuedensity(v, params, hits)
    elif isinstance(node, list):
        for v in node:
            _retune_valuedensity(v, params, hits)


def _tuned_params(inst: str) -> dict | None:
    p = ROOT / 'results' / 'exp2' / f'{inst}_optuna_valuedensity' / 'best_params.json'
    if p.exists():
        # best_value is Optuna's (optimistically biased) objective, not a
        # heuristic parameter — it would fail configs.py's strict extra-key
        # check if passed through.
        return {k: v for k, v in json.loads(p.read_text()).items()
                if not k.startswith('_') and k != 'best_value'}
    return None


def _write(name: str, cfg: dict) -> str:
    (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n')
    return f'configs/{name}.json'


def main():
    if not (ROOT / 'instances' / 'instance_sf20_noisy.json').exists():
        make_sf20_noisy()

    blocks: dict[str, list] = {'T': [], 'B': [], 'C': []}

    def emit(inst, method, cfg, block):
        ns = 'exp2' if block == 'T' else 'exp2b'
        cfg['run_name'] = f'{ns}/{inst}_{method}'
        blocks[block].append({'config': _write(f'exp2_{inst}_{method}', cfg),
                              'run_name': None, 'seed': None, 'block': block})

    missing_tune = []
    for inst, (network, instance_path) in INSTANCES.items():
        if not (ROOT / instance_path).exists():
            raise SystemExit(f'missing {instance_path} — generate instances first '
                             f'(experiments/build_synergy_instance.py, see EXPERIMENTS.md W4)')
        tuned = _tuned_params(inst)
        if tuned is None:
            missing_tune.append(inst)

        # --- stage T: tune valuedensity on this instance --------------------
        # Anaheim episodes run ~60x slower than SF at exact fidelity (fresh-
        # capacity TAP ~0.1-0.3 s/solve): the sf20 protocol (100 tuning eps,
        # 24 h) yielded only 8-56 trials there. Anaheim tuning drops to 30
        # tuning episodes (the pre-sf20 default; WilcoxonPruner still prunes)
        # and gets a 48 h budget -> a few hundred trials.
        anaheim = network == 'anaheim'
        t_training = {'time_budget': 172800 if anaheim else 86400,
                      'n_eval_episodes': 50,
                      'early_stopping_seconds': 7200, 'n_workers': 1,
                      'eval_seed': EVAL_SEED}
        if anaheim:
            # Tuning-only fidelity knobs: trials rank parameters, so a looser
            # FW gap (2-3x fewer iterations/solve) and a memo cache sized to
            # hold the fixed CRN episode set across trials are safe. The
            # held-out eval restores rel_gap 1e-3 (optuna_heuristic_search.py
            # clears the cache on the switch), so the paper-facing baseline
            # number stays at reference tolerance.
            t_training['tap_rel_gap'] = 1e-2
            t_training['tap_cache_size'] = 50_000
        cfg = {'network': network, 'tap_backend': 'fast', 'seed': SEED,
               'instance': instance_path,
               'training': t_training,
               'agent': {'agent_type': 'optuna_heuristic',
                         'extra': {'heuristic_type': 'valuedensity',
                                   'n_tuning_episodes': 30 if anaheim else 100}}}
        emit(inst, 'optuna_valuedensity', cfg, 'T')

        # --- stage B: training arms (48 h; exp2b run namespace) -------------
        # Every surrogate-carrying config gets a `_nosurr` twin (travel
        # surrogate disabled -> PPO falls back to the F1 additive curriculum;
        # DQN additionally drops its surrogate-derived lookahead features).
        # DCL arms are exact-oracle already (they ARE the non-surrogate
        # variant); the horizon ladder replaces the single h=5 since the
        # optimal lookahead is unknown off-sf20. The clairvoyant floors from
        # the 24 h round are complete and are NOT re-run here (their per-
        # episode budget is a separate, open calibration issue on Anaheim).
        def _prep(method_cfg_name):
            cfg = json.loads((HERE / CHAMPION_CFGS[method_cfg_name]).read_text())
            cfg['network'] = network
            cfg['instance'] = instance_path
            cfg['seed'] = SEED
            tr = cfg.setdefault('training', {})
            tr['eval_seed'] = EVAL_SEED
            tr['time_budget'] = BUDGET_TRAIN
            # Make time_budget the sole binding budget (2026-08-27: the sf-family
            # PPO arms exhausted the champion configs' 10k-iteration cap ~26 h
            # into their 48 h wall) and, where a template enables plateau early
            # stopping, only stop on strictly no improvement.
            tr['n_episodes'] = 1_000_000
            if tr.get('early_stop_patience'):
                tr['early_stop_tol'] = 0.0
            _retune_valuedensity(cfg, tuned, [])
            return cfg

        def _strip_surrogate(cfg):
            tr = cfg.setdefault('training', {})
            if 'travel_surrogate' in tr:
                tr['travel_surrogate'] = {'enabled': False}
            ex = cfg.get('agent', {}).get('extra', {}) or {}
            for k in ('surrogate_features', 'lookahead_K'):
                ex.pop(k, None)
            return cfg

        emit(inst, 'ppo_surr', _prep('ppo_surr'), 'B')
        emit(inst, 'ppo_nosurr', _strip_surrogate(_prep('ppo_surr')), 'B')
        for h in DCL_HORIZONS:
            cfg = _prep('dcl_h5')
            cfg['agent']['extra']['rollout_horizon'] = int(h)
            emit(inst, f'dcl_h{h}', cfg, 'B')
        emit(inst, 'dqn_look', _prep('dqn_look'), 'B')
        emit(inst, 'dqn_nosurr', _strip_surrogate(_prep('dqn_look')), 'B')
        # Fidelity-annealed surrogate-DCL (user-approved 2026-08-24, z0=100,
        # delta=0.5): the oracle starts ~pure-F2 and transitions to exact on
        # recurring configs as the promotion threshold halves each round —
        # addresses both historical surrogate-DCL failure modes (cross-round
        # distribution shift; short-horizon label accuracy) at Anaheim-scale
        # exact-solve prices.
        for h in (5, 10):
            cfg = _prep('dcl_h5')
            cfg['agent']['extra']['rollout_horizon'] = int(h)
            cfg['training']['travel_surrogate'] = {
                'enabled': True, 'min_labels': 100, 'refit_every': 100,
                'label_every_episodes': 10, 'label_top_y': 5,
                'fallback': 'additive', 'feature_set': 'engineered',
                'target_transform': 'symlog',
                'promote_initial': 100, 'promote_decay': 0.5, 'promote_min': 1}
            emit(inst, f'dcl_h{h}_surr_anneal', cfg, 'B')

        # --- stage C: wraps around this instance's PPO actor ---------------
        ppo_cfg_path = f'configs/exp2_{inst}_ppo_surr.json'
        ppo_actor_dir = f'results/exp2b/{inst}_ppo_surr/agent'
        for method in ('portfolio', 'seqroll_h20'):
            cfg = json.loads((HERE / CHAMPION_CFGS[method]).read_text())
            cfg['network'] = network
            cfg['instance'] = instance_path
            cfg['seed'] = SEED
            cfg.setdefault('training', {})['eval_seed'] = EVAL_SEED
            cfg['training']['time_budget'] = BUDGET_TRAIN
            _retune_valuedensity(cfg, tuned, [])
            if method == 'portfolio':
                for m in cfg['agent']['extra']['portfolio']:
                    if m.get('agent_type') == 'pretrained':
                        m['extra']['config'] = ppo_cfg_path
                        m['extra']['load_path'] = ppo_actor_dir
            else:
                rp = cfg['agent']['extra']['rollout_policy']
                rp['config'] = ppo_cfg_path
                rp['load_path'] = ppo_actor_dir
            emit(inst, method, cfg, 'C')

    # Contiguous stages (all T, then all B, then all C) so submit.sh index
    # ranges map 1:1 onto the dispatch order.
    reg = blocks['T'] + blocks['B'] + blocks['C']
    REG.mkdir(parents=True, exist_ok=True)
    (REG / 'exp2_instances.json').write_text(json.dumps(reg, indent=2) + '\n')

    by_block = {b: [i for i, e in enumerate(reg) if e['block'] == b] for b in 'TBC'}
    print(f'\n{len(reg)} configs -> hpc/registries/exp2_instances.json')
    for b in 'TBC':
        idx = by_block[b]
        print(f'  block {b}: indices {idx[0]}-{idx[-1]} ({len(idx)} arms)')
    print('\nDispatch order (resync + re-run this generator between stages):')
    print(f'  bash hpc/submit.sh hpc/registries/exp2_instances.json '
          f'{by_block["T"][0]}-{by_block["T"][-1]}   # T: tuning')
    print(f'  python configs/gen_exp2_instances.py                  '
          f'# bake tuned params into B/C')
    print(f'  bash hpc/submit.sh hpc/registries/exp2_instances.json '
          f'{by_block["B"][0]}-{by_block["B"][-1]}   # B: training + floors')
    print(f'  bash hpc/submit.sh hpc/registries/exp2_instances.json '
          f'{by_block["C"][0]}-{by_block["C"][-1]}   # C: wraps')
    if missing_tune:
        print(f'\nWARNING: no best_params.json yet for {missing_tune} — their B/C '
              f'configs still carry sf20-tuned valuedensity params (fallback). '
              f'Re-run this generator after stage T.')


if __name__ == '__main__':
    main()
