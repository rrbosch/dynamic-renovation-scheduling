"""Exp 1 — multi-seed confirmation of the sf20 champion set (EXPERIMENTS.md W1).

Writes configs/sf20e1_*.json + hpc/registries/sf20_exp1.json (full rewrite of the
registry — exp1 is generated in one shot; re-run this script to regenerate).

Design (paper workspace PAPER_PLAN.md decisions #5/#6 + 2026-08-14 chat):
  * 5 seeds per method: 42 (exists from the screening campaign) + 43..46.
  * Full-pipeline seeding: the portfolio's PPO member and the seqroll base actor
    match the arm's seed (reviewers read "5 seeds" as end-to-end variance).
  * training.eval_seed = 42 EVERYWHERE: the reporting evaluation's CRN scenarios
    are the seed-42 set for every arm, so all runs (and the existing s42 results)
    are evaluated on IDENTICAL scenarios — paired comparisons stay valid across
    seeds and methods. (Without this, eval scenarios follow the training seed;
    that is exactly the round-5 s43/s44 pairing bug found 2026-08-14.)

Dispatch blocks (block B needs block A's s45/s46 PPO actors):
  A: indices 0-16   — dispatch immediately
  B: indices 17-20  — dispatch after sf20e1_ppo_surr_s45/_s46 finish + sync

Existing s42 cells are NOT re-run (portfolio/seqroll_h20/dcl_h5/dqn_look/ppo_surr
s42 results live in the exp0_surr* dirs; their evals already used seed-42
scenarios). The ppo_surr s43/s44 POLICIES exist from round 5 but were evaluated
on the wrong scenarios — re-score locally, no Snellius needed:

  python experiments/evaluate_checkpoints.py \
      --config results/exp0_surr_round5/sf20surr_ppo_surr_s43/config.json \
      --agent-dir results/exp0_surr_round5/sf20surr_ppo_surr_s43/agent \
      --eval-seed 42 --n-episodes 50 --workers 8 --save-episodes

Run:  python configs/gen_sf20_exp1.py
"""
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REG_PATH = os.path.join(ROOT, 'hpc', 'registries', 'sf20_exp1.json')

EVAL_SEED = 42
NEW_SEEDS_ALL = [43, 44, 45, 46]      # + existing 42
NEW_SEEDS_PPO = [45, 46]              # 43/44 trained in round 5

# Per-seed location of the frozen PPO actor (portfolio member / seqroll base).
PPO_ACTOR_DIR = {
    43: 'results/exp0_surr_round5/sf20surr_ppo_surr_s43/agent',
    44: 'results/exp0_surr_round5/sf20surr_ppo_surr_s44/agent',
    45: 'results/exp1/sf20e1_ppo_surr_s45/agent',   # block A output
    46: 'results/exp1/sf20e1_ppo_surr_s46/agent',
}


def _load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def _emit(cfg, name, registry, block):
    cfg['run_name'] = f'exp1/{name}'
    cfg.setdefault('training', {})['eval_seed'] = EVAL_SEED
    path = os.path.join(HERE, f'{name}.json')
    with open(path, 'w') as f:
        json.dump(cfg, f, indent=2)
    registry.append({'config': f'configs/{name}.json', 'run_name': None, 'seed': None,
                     'block': block})
    print(f'  [{len(registry)-1:2d}] {name}  (block {block})')


def main():
    reg = []

    # --- Block A -----------------------------------------------------------
    for s in NEW_SEEDS_PPO:                                   # 0-1
        cfg = _load('sf20surr_ppo_surr.json'); cfg['seed'] = s
        _emit(cfg, f'sf20e1_ppo_surr_s{s}', reg, 'A')

    for s in NEW_SEEDS_ALL:                                   # 2-5
        cfg = _load('sf20surr_dcl_h5.json'); cfg['seed'] = s
        _emit(cfg, f'sf20e1_dcl_h5_s{s}', reg, 'A')

    for s in NEW_SEEDS_ALL:                                   # 6-9
        cfg = _load('sf20surr_dqn_look.json'); cfg['seed'] = s
        _emit(cfg, f'sf20e1_dqn_look_s{s}', reg, 'A')

    for s in (43, 44):                                        # 10-11 (actors exist)
        cfg = _load('sf20surr_adp_portfolio_ppo.json'); cfg['seed'] = s
        for m in cfg['agent']['extra']['portfolio']:
            if m.get('agent_type') == 'pretrained':
                m['extra']['load_path'] = PPO_ACTOR_DIR[s]
        _emit(cfg, f'sf20e1_portfolio_s{s}', reg, 'A')

    for s in (43, 44):                                        # 12-13 (actors exist)
        cfg = _load('sf20surr_seqroll_ppo_h20.json'); cfg['seed'] = s
        cfg['agent']['extra']['rollout_policy']['load_path'] = PPO_ACTOR_DIR[s]
        _emit(cfg, f'sf20e1_seqroll_h20_s{s}', reg, 'A')

    cfg = _load('sf20_clairvoyant.json')                      # 14: floor at 50 eps
    cfg['training']['n_eval_episodes'] = 50
    _emit(cfg, 'sf20e1_clairvoyant50', reg, 'A')

    cfg = _load('sf20surr_seqroll_dclh5.json')                # 15: 3rd dispatch attempt
    _emit(cfg, 'sf20e1_seqroll_dclh5_retry', reg, 'A')

    cfg = _load('sf20surr_exit_ppo.json')                     # 16: early-stop retry
    _emit(cfg, 'sf20e1_exit_ppo_retry', reg, 'A')

    # --- Block B (needs s45/s46 actors from block A) -----------------------
    for s in (45, 46):                                        # 17-18
        cfg = _load('sf20surr_adp_portfolio_ppo.json'); cfg['seed'] = s
        for m in cfg['agent']['extra']['portfolio']:
            if m.get('agent_type') == 'pretrained':
                m['extra']['load_path'] = PPO_ACTOR_DIR[s]
        _emit(cfg, f'sf20e1_portfolio_s{s}', reg, 'B')

    for s in (45, 46):                                        # 19-20
        cfg = _load('sf20surr_seqroll_ppo_h20.json'); cfg['seed'] = s
        cfg['agent']['extra']['rollout_policy']['load_path'] = PPO_ACTOR_DIR[s]
        _emit(cfg, f'sf20e1_seqroll_h20_s{s}', reg, 'B')

    with open(REG_PATH, 'w') as f:
        json.dump(reg, f, indent=2)
    n_a = sum(1 for e in reg if e['block'] == 'A')
    print(f"\nWrote {REG_PATH}: {len(reg)} arms (block A 0-{n_a-1}, block B {n_a}-{len(reg)-1})")
    print("Dispatch A now:   bash hpc/submit.sh hpc/registries/sf20_exp1.json 0-16")
    print("Dispatch B after s45/s46 land: bash hpc/submit.sh hpc/registries/sf20_exp1.json 17-20")


if __name__ == '__main__':
    main()
