"""exp5-bcn80diag: five single-change PPO arms on bcn80_mk that separate the causes of the bcn80 failure (2026-10-27).

Why (RL Paper/notes/exp5-pilot-results-2026-10-26.md, "bcn80 diagnosis"): every exp5 arm on bcn80_mk
learns condition-blind per-asset renovation rates (within an asset, P(renovate | failed) =
P(renovate | new)); assets with a low rate stay failed for decades and the escalating risk is
21-87 % of the cost. No hub, no zone-cut pair, no heavy tail. The training entropy sits at
0.33-0.35 nats per asset, as on Anaheim at N = 40. Candidate causes, all growing with N:
(a) symlog's fixed scale (mean c_ren) puts the median bcn80 step at 3.3 symlog units (bcn20: 1.0),
so a renovation-sized cost difference moves the reward ~9x less than at bcn20;
(b) one network-wide scalar reward for N factored per-asset decisions (per-asset share ~1/N);
(c) the cost structure itself: the first failed epoch costs r_i L_i dt (~4 M EUR at bcn80) against
a renovation of 12-106 M EUR incl. closure, so leaving a failed asset alone is myopically cheaper;
(d) the actor: exp5's flat 64x64 MLP has fewer hidden units than bcn80 has assets and must learn
the condition -> action rule separately for every asset (no weight sharing).

Arms = the exp5 T config (gen_exp5.ladder_config) + ONE change; control = the exp5 T runs of the
same seeds (results/exp5/bcn80_mk_T_s4{2,3}):
  RAW_T     training reward -cost (no symlog)                                  -> tests (a)
  SYMN_T    symlog with cost_scale = mean c_ren x N / 20 (bcn20's scale per asset) -> tests (a)
  RISKX_T   + training-only risk shaping: every epoch an asset is failed and not under renovation
            adds R_i = renovation cost incl. single-closure travel over the renovation (the #15
            rule's renovation_cost_incl_closure) to the TRAINING cost; leaving a failed asset
            alone is then never cheaper, not even for one epoch. Evaluation, validation selection
            and every logged cost stay in true euros (the cost model of the paper is unchanged).
                                                                                -> tests (c)
  DECOMP_T  per-asset critic (agents/ppo.py critic_mode='asset'): asset i's own maintenance +
            risk on a shared per-asset value head (its local state, t, static features,
            embedding), travel on the full-state head, per-head GAE, PPO ratio of asset i
            weighed by A_i^own + A^travel. Linear reward (a log of the total does not
            decompose), so its own control is RAW_T.                            -> tests (b)
  PERASSET_T actor_arch = 'per_asset' (agents/fn/policy.PerAssetPolicyNetwork): one shared MLP maps
            each asset's [d, h, ell, r, n_fail, index, mean d, mean n_fail, t] to its 4 logits;
            asset identity only through the scalar index, no cost features. Symlog as T.
                                                                                -> tests (d)

bcn80_mk only, seeds 42-43 (seed policy 2026-10-13: 2 seeds per arm for classification),
110 h training in a 120 h walltime, validation-selected policy (#14), namespace exp5_bcn80diag.

Run:      python configs/gen_exp5_bcn80diag.py
Dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp5_bcn80diag.json 0-9
Process:  python experiments/process_results.py --namespace exp5_bcn80diag --baseline T \
              --baseline-from exp5 --policy selected
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import gen_exp5 as _g5                                            # noqa: E402

NS = 'exp5_bcn80diag'
PREFIX = 'exp5d'
INSTANCES = ('bcn80_mk',)
SEEDS = (42, 43)
SYMN_REF_N = 20                    # SYMN: the bcn20 cost scale per asset


def _n_assets_and_mean_cren(inst: str) -> tuple[int, float]:
    d = json.loads((ROOT / 'instances' / f'instance_{inst}.json').read_text())
    return int(d['n_assets']), float(np.mean(d['c_ren']))


def _arm_RAW_T(cfg, inst):
    cfg['training']['reward_transform'] = 'none'


def _arm_SYMN_T(cfg, inst):
    n, mean_cren = _n_assets_and_mean_cren(inst)
    cfg['training']['reward_cost_scale'] = mean_cren * n / SYMN_REF_N


def _arm_RISKX_T(cfg, inst):
    cfg['training']['risk_shaping'] = 'renovation_incl_closure'


def _arm_DECOMP_T(cfg, inst):
    cfg['training']['reward_transform'] = 'none'
    cfg['agent']['extra'].setdefault('ppo_kwargs', {})['critic_mode'] = 'asset'


def _arm_PERASSET_T(cfg, inst):
    cfg['agent']['extra']['actor_arch'] = 'per_asset'


ARMS = (('RAW_T', _arm_RAW_T), ('SYMN_T', _arm_SYMN_T),
        ('RISKX_T', _arm_RISKX_T), ('DECOMP_T', _arm_DECOMP_T),
        ('PERASSET_T', _arm_PERASSET_T))


def arm_config(inst: str, arm: str, seed: int, budget_s: int) -> dict:
    cfg = _g5.ladder_config(inst, 'T', seed, budget_s)       # exp5 T exactly (protocol v2 checked)
    assert cfg['training']['reward_transform'] == 'symlog'
    dict(ARMS)[arm](cfg, inst)
    cfg['run_name'] = f'{NS}/{inst}_{arm}_s{seed}'
    return cfg


def build(budget_s: int, seeds=SEEDS) -> list[tuple[str, dict, str]]:
    """(config stem, config dict, block), seed-major."""
    return [(f'{PREFIX}_{inst}_{arm}_s{seed}', arm_config(inst, arm, seed, budget_s), arm)
            for seed in seeds for inst in INSTANCES for arm, _fn in ARMS]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--budget-hours', type=float, default=110.0)
    a = ap.parse_args()
    entries = build(int(round(a.budget_hours * 3600)))
    reg = []
    for stem, cfg, block in entries:
        (HERE / f'{stem}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{stem}.json', 'run_name': None, 'seed': None, 'block': block})
    out = ROOT / 'hpc' / 'registries' / f'{NS}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    n = len(entries)
    print(f'wrote {n} configs -> {out.relative_to(ROOT)} ({"/".join(a_ for a_, _ in ARMS)} x '
          f'{"/".join(INSTANCES)} x seeds {SEEDS}; {a.budget_hours:.0f} h budget in 120 h; '
          f'~{n * 120 * 16 / 1000:.0f}k SBU)')
    print(f'dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{out.name} 0-{n - 1}')
    print(f'process:  python experiments/process_results.py --namespace {NS} --baseline T '
          f'--baseline-from exp5 --policy selected')


if __name__ == '__main__':
    main()
