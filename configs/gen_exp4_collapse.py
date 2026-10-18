"""exp4-collapse: four PPO arms to isolate the N >= 40 collapse (2026-10-07).

exp4-arteries first download (RL Paper/notes/exp4-arteries-wave1-2026-10-07.md):
PPO reaches 1.35x the DP floor at N = 20 and collapses at N >= 40 (best 47 B at
52 h, then 330 B; final agents 40-100x the floor, 97 % risk). Cause: pairs of
candidate assets whose joint renovation splits the zone set (ana40 pair (26,33)
= 82.7 B/epoch vs 0.02 B each alone; 1/3/4/13 such pairs at N = 20/40/80/150,
env/zone_pairs.py). Random exploration hits a pair, every asset-action of the
epoch gets the same huge negative advantage (factorised policy, joint return),
the policy stops renovating, assets fail, the escalating risk takes over.

Each arm = the exp4 `T` arm (configs/gen_exp4_arteries.py) + ONE change:
  MASK    agent.extra.ppo_kwargs.pair_mask = true      (diagnostic: the pair rule
          in the feasible set; closure = renovation; sequential masking so the
          stored masks are exact)
  AR      agent.extra.actor_arch = 'ar'                 (autoregressive per-asset
          actor; order = pair involvement desc, then standalone closure cost)
  POPART  agent.extra.ppo_kwargs.value_norm = 'popart'  (+ popart_beta)
  SYMLOG  training.reward_transform = 'symlog'          (training reward
          -symlog(cost / mean c_ren); evaluation in euros)
  ANCHOR  training.anchor = true                        (KL penalty towards the
          frozen best-so-far actor, Wouter's option 4; anchor chosen by in-loop
          validation at the snapshot cadence; add-on registry
          exp4_collapse_anchor.json via --arms ANCHOR --registry-name ...)
  GOEX    training.goexplore = true                     (surprise-prioritised
          Go-Explore restarts: archive of surprising transitions by log TD
          error, 20 % of episodes restart there with a "do something else"
          first action, re-scoring on revisit, staleness logged — the agent
          revisits its disasters and must find the rule itself; the only arm
          that knows nothing about pairs, masks or scale)
on exp3_ana40, exp3_ana40_mk (the collapse) and exp3_ana20 (no-harm check),
2 seeds (42, 43; `--seeds 5` for paper tables — 2026-10-13: the exp4 five-seed cells show
no seed subset of any size misclassifies fixed vs collapsed, while rankings among working
arms need > 5 seeds anyway), 110 h budget inside a 120 h walltime, validation-selected policy.
Control = the exp4_arteries `T` runs (process_results --baseline-from).
Every arm logs `pair_hits` (epochs per episode with a zone-splitting pair closed
at once) in training_log.csv and eval_summary.csv.

Run:      python configs/gen_exp4_collapse.py [--budget-hours 110]
Dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp4_collapse.json 0-29
Process:  python experiments/process_results.py --namespace exp4_collapse --baseline T \
              --baseline-from exp4_arteries --policy selected
Post-hoc: python configs/gen_exp4_collapse.py --posthoc   (2026-10-18: the in-job post-hoc
          pass of 9 N = 40 runs was cut by the walltime before the selection step; eval-only
          entries re-run it from the saved snapshots, scored entries kept)
          WALLTIME=24:00:00 bash hpc/submit.sh hpc/registries/exp4_collapse_posthoc.json 0-8
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from gen_exp3_configs import SEEDS, _short, _arm_T          # noqa: E402
from gen_exp3b_configs import _check_v2                      # noqa: E402
import gen_exp3b_configs as _g3b                             # noqa: E402
from gen_exp4_arteries import _verify_instances              # noqa: E402

NS = 'exp4_collapse'
PREFIX = 'exp4c'
INSTANCES_C = ('exp3_ana40', 'exp3_ana40_mk', 'exp3_ana20')
POPART_BETA = 0.05        # per PPO update (one update per 16-episode batch)
SEEDS_TROUBLESHOOT = SEEDS[:2]   # (42, 43): see the docstring of build()
# 2026-10-18 download: runs without selected.json / posthoc_eval_selected (the in-job pass was
# killed mid-snapshot; all other artifacts complete). Slow arms only: AR/GOEX/POPART at N = 40.
POSTHOC_MISSING = ('ana40_AR_s43', 'ana40_GOEX_s42', 'ana40_GOEX_s43', 'ana40_POPART_s43',
                   'ana40_mk_AR_s42', 'ana40_mk_AR_s43', 'ana40_mk_GOEX_s42', 'ana40_mk_GOEX_s43',
                   'ana40_mk_POPART_s42')
POSTHOC_WALLTIME = '24:00:00'


def _arm_MASK(inst, seed):
    cfg = _arm_T(inst, seed)
    cfg['agent']['extra'].setdefault('ppo_kwargs', {})['pair_mask'] = True
    return cfg


def _arm_AR(inst, seed):
    cfg = _arm_T(inst, seed)
    cfg['agent']['extra']['actor_arch'] = 'ar'
    return cfg


def _arm_POPART(inst, seed):
    cfg = _arm_T(inst, seed)
    kw = cfg['agent']['extra'].setdefault('ppo_kwargs', {})
    kw['value_norm'] = 'popart'
    kw['popart_beta'] = POPART_BETA
    return cfg


def _arm_SYMLOG(inst, seed):
    cfg = _arm_T(inst, seed)
    cfg['training']['reward_transform'] = 'symlog'      # scale = mean c_ren (configs.py)
    return cfg


def _arm_GOEX(inst, seed):
    """Surprise-prioritised Go-Explore restarts (training/goexplore.py, 2026-10-13):
    archive of surprising (state, action) pairs scored by log TD error, 20 % of
    episodes restart from one with a "do something else" first action, entries
    re-scored on revisit, staleness logged."""
    cfg = _arm_T(inst, seed)
    cfg['training']['goexplore'] = True                 # other goexplore_* keys at their defaults
    return cfg


def _arm_ANCHOR(inst, seed):
    """KL anchor to the frozen best-so-far actor (Wouter's option 4, 2026-10-15):
    in-loop validation at the snapshot cadence picks the anchor, update_ppo adds
    beta * KL(pi_anchor || pi_theta) with beta adapted to 0.02 nats per asset."""
    cfg = _arm_T(inst, seed)
    cfg['training']['anchor'] = True                    # other anchor_* keys at their defaults
    return cfg


ARMS = (('MASK', _arm_MASK), ('AR', _arm_AR), ('POPART', _arm_POPART), ('SYMLOG', _arm_SYMLOG),
        ('GOEX', _arm_GOEX), ('ANCHOR', _arm_ANCHOR))


def build(budget_s: int, seeds=None, arms=None) -> list[tuple[str, dict, str]]:
    """(config file stem, config dict, block) for every run; protocol-v2 checked.
    seeds: default SEEDS_TROUBLESHOOT (2 seeds, 2026-10-13: classification-grade for
    fixed-vs-collapsed, catches a single lucky seed; 5 seeds only for paper tables)."""
    _g3b.BUDGET_S = budget_s
    seeds = tuple(SEEDS_TROUBLESHOOT if seeds is None else seeds)
    chosen = [(a, f) for a, f in ARMS if arms is None or a in set(arms)]
    if arms is not None and len(chosen) != len(set(arms)):
        raise SystemExit(f'unknown arm(s) in {arms}; known: {[a for a, _ in ARMS]}')
    out = []
    for inst in INSTANCES_C:
        for seed in seeds:
            for arm, fn in chosen:
                cfg = copy.deepcopy(fn(inst, seed))
                cfg['training']['time_budget'] = budget_s
                cfg['training']['posthoc_select_on_validation'] = True
                _check_v2(cfg, arm)
                name = f'{PREFIX}_{_short(inst)}_{arm}_s{seed}'
                cfg['run_name'] = f'{NS}/{_short(inst)}_{arm}_s{seed}'
                out.append((name, cfg, arm))
    return out


def posthoc_registry(missing=POSTHOC_MISSING) -> list[dict]:
    """Eval-only entries (hpc/run_task.py posthoc_only, skip_existing) for runs whose in-job
    post-hoc pass never reached the selection step; the configs must exist."""
    out = []
    for stem in missing:
        arm = stem.rsplit('_s', 1)[0].rsplit('_', 1)[1]
        cfg = f'configs/{PREFIX}_{stem}.json'
        if not (ROOT / cfg).exists():
            raise SystemExit(f'{cfg} missing: run the generator first')
        out.append({'config': cfg, 'run_name': None, 'seed': None, 'posthoc_only': True,
                    'skip_existing': True, 'block': f'posthoc:{arm}'})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--posthoc', action='store_true',
                    help='write hpc/registries/exp4_collapse_posthoc.json (eval-only entries for '
                         'POSTHOC_MISSING) instead of the training registry')
    ap.add_argument('--budget-hours', type=float, default=110.0)
    ap.add_argument('--seeds', type=int, default=len(SEEDS_TROUBLESHOOT),
                    help=f'seeds per arm, the first k of {SEEDS} (default {len(SEEDS_TROUBLESHOOT)}; 5 for paper tables)')
    ap.add_argument('--arms', nargs='+', default=None,
                    help='subset of arms (default all); e.g. --arms ANCHOR for an add-on registry')
    ap.add_argument('--registry-name', default='exp4_collapse.json',
                    help='registry file under hpc/registries/ (use a new name for an add-on batch '
                         'so a dispatched registry is left untouched)')
    a = ap.parse_args()
    if a.posthoc:
        reg = posthoc_registry()
        reg_p = ROOT / 'hpc' / 'registries' / f'{NS}_posthoc.json'
        reg_p.write_text(json.dumps(reg, indent=1) + '\n')
        print(f'wrote {reg_p.relative_to(ROOT)}: {len(reg)} eval-only entries')
        print(f'dispatch:  WALLTIME={POSTHOC_WALLTIME} bash hpc/submit.sh '
              f'hpc/registries/{NS}_posthoc.json 0-{len(reg) - 1}')
        return
    _verify_instances()
    budget_s = int(round(a.budget_hours * 3600))
    runs = build(budget_s, seeds=SEEDS[:a.seeds], arms=a.arms)
    reg = []
    for name, cfg, arm in runs:
        p = ROOT / 'configs' / f'{name}.json'
        p.write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{name}.json', 'run_name': None, 'seed': None, 'block': arm})
    reg_p = ROOT / 'hpc' / 'registries' / a.registry_name
    reg_p.write_text(json.dumps(reg, indent=1) + '\n')
    n = len(reg)
    print(f'wrote {n} configs ({len({r[2] for r in runs})} arms x {len(INSTANCES_C)} instances x {a.seeds} seeds), '
          f'budget {a.budget_hours:.0f} h in a 120 h walltime; registry {reg_p.relative_to(ROOT)}')
    print(f'SBU estimate: {n} x 120 h x 16 cores = {n * 120 * 16 / 1000:.0f} k')
    print(f'dispatch:  WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{a.registry_name} 0-{n - 1}')
    print('process:   python experiments/process_results.py --namespace exp4_collapse --baseline T '
          '--baseline-from exp4_arteries --policy selected')


if __name__ == '__main__':
    main()
