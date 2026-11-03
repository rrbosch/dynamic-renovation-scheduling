"""exp5-perasset: the per-asset actor and the per-asset critic, combined and alone, on bcn20/40/80_mk (2026-11-03).

Why (RL Paper/notes/exp5-bcn80diag-results-2026-11-02.md): on bcn80_mk the two exp5-bcn80diag arms that
give the network per-asset structure fixed the failure, the three reward arms did not. Selected test means
vs exp5 T 42.7 B: DECOMP_T (per-asset critic) 4.77 B, PERASSET_T (shared per-asset actor) 2.57 B, risk
6-9 %. PERASSET_T peaked at its FIRST snapshot (2 h) and degraded to ~5 B; DECOMP_T was still improving at
110 h. PERASSET_T at bcn80 costs less than exp5 T at bcn40 (5.50 B), so the flat 64x64 actor probably
caps every exp5 arm, not only at N = 80. This batch answers:
  (1) do the two changes add up (PADC_T)?
  (2) do they help at bcn20 / bcn40 too, where every exp5 flat-actor arm is within +-3 % of T?
  (3) where is PERASSET's early peak (snapshots every 30 min for the first 12 h)?

Arms = the exp5 T config (gen_exp5.ladder_config) + the bcn80diag arm changes; control = the exp5 T runs
of the same seeds (results/exp5/<inst>_T_s4{2,3}):
  PADC_T     actor_arch = 'per_asset' AND critic_mode = 'asset', linear reward (the per-asset critic
             needs a decomposable reward; symlog of the total does not decompose)
  PERASSET_T actor_arch = 'per_asset' (symlog as T)
  DECOMP_T   critic_mode = 'asset', linear reward
DECOMP_T at bcn80_mk is not rerun: exp5_bcn80diag has it (its best snapshot is late, 104 h, so the denser
early snapshots change nothing). PERASSET_T at bcn80_mk IS rerun: its peak lies inside the first 2 h.

Snapshot schedule (every run here, new trainer keys, default off = bit-identical elsewhere): every 30 min
until 12 h, then every 3 h -> ~56 snapshots, about the 55 of a 2 h cadence, so the in-job post-hoc pass
fits the same 10 h reserve (RISKX_T s43 at bcn80 ran out at 49/54 snapshots with the 2 h cadence).

Seeds 42-43 (seed policy 2026-10-13: 2 seeds per arm for classification), 110 h training in a 120 h
walltime, validation-selected policy (#14), namespace exp5_perasset. 16 runs, ~31k SBU.

Block 2 (2026-11-03, Robbert: one-hot identity? coordination step? curriculum / surrogate? RISKX 10x),
appended AFTER the 16 above so indices 0-15 are unchanged. One change vs PADC_T each, bcn40/bcn80 only
(bcn20's question is answered by block 1), seeds 42-43:
  PADC_OH_T  per-asset actor identity = one-hot of the asset index (instead of the scalar i/N)
  PADC_SE_T  per-asset actor identity = static features (c_ren, length, 1/mu_h, risk rate,
             single-closure travel cost; each / mean) + a learned 8-dim embedding (the critic's encoding
             + the closure cost)
  PADC_CO_T  explicit coordination step: a second shared network sees the proposals and may defer a
             proposed renovation / restriction (agents/fn/policy.PerAssetCoordPolicyNetwork)
  PADC_TS_T  surrogate curriculum: the exp5 TS_T phase (PPO on the XGBoost travel surrogate until its
             1 h plateau, then exact TAP) under PADC
plus RISKX10_T (bcn80_mk, s42 only): RISKX_T of exp5_bcn80diag with the shaping penalty x10
(training.risk_shaping_scale = 10; symlog as RISKX_T). 17 runs, ~33k SBU.

Block 3 (2026-11-03, the two controls the novelty claim needs; Robbert: "Yes, build block 3"), appended
after block 2 (indices 33-40), bcn40/bcn80, seeds 42-43, each one change vs exp5 T:
  PERASSET_RAW_T  per-asset actor with linear reward (joint critic). PADC_T vs PERASSET_T changes the
                  critic AND the reward transform (the asset critic needs a decomposable reward);
                  PADC_T vs PERASSET_RAW_T isolates the critic (as RAW_T does for DECOMP_T).
  T_WIDE          flat actor with 256x256 hidden layers (agent.extra.actor_hidden_dims; critic stays
                  64x64): 'shared per-asset structure' vs 'a 64-unit flat actor is just too small at N = 80'.
8 runs, ~15k SBU.

Run:      python configs/gen_exp5_perasset.py
Dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp5_perasset.json 0-15    (block 1)
          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp5_perasset.json 16-32   (block 2)
          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp5_perasset.json 33-40   (block 3)
Process:  python experiments/process_results.py --namespace exp5_perasset --baseline T \
              --baseline-from exp5 --policy selected
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import gen_exp5 as _g5                                            # noqa: E402

NS = 'exp5_perasset'
PREFIX = 'exp5p'
INSTANCES = ('bcn20_mk', 'bcn40_mk', 'bcn80_mk')
SEEDS = (42, 43)
SNAPSHOT = {'snapshot_dense_interval_seconds': 1800.0,      # every 30 min ...
            'snapshot_dense_until_seconds': 43200.0,        # ... for the first 12 h,
            'snapshot_interval_seconds': 10800.0}           # then every 3 h


def _arm_PADC_T(cfg):
    cfg['agent']['extra']['actor_arch'] = 'per_asset'
    cfg['agent']['extra'].setdefault('ppo_kwargs', {})['critic_mode'] = 'asset'
    cfg['training']['reward_transform'] = 'none'


def _arm_PERASSET_T(cfg):
    cfg['agent']['extra']['actor_arch'] = 'per_asset'


def _arm_DECOMP_T(cfg):
    cfg['agent']['extra'].setdefault('ppo_kwargs', {})['critic_mode'] = 'asset'
    cfg['training']['reward_transform'] = 'none'


ARMS = (('PADC_T', _arm_PADC_T), ('PERASSET_T', _arm_PERASSET_T), ('DECOMP_T', _arm_DECOMP_T))
SKIP = {('bcn80_mk', 'DECOMP_T')}                  # in exp5_bcn80diag already


# --- block 2 (2026-11-03) -------------------------------------------------------------------
def _arm_PADC_OH_T(cfg):
    _arm_PADC_T(cfg)
    cfg['agent']['extra']['actor_asset_id'] = 'onehot'


def _arm_PADC_SE_T(cfg):
    _arm_PADC_T(cfg)
    cfg['agent']['extra']['actor_asset_id'] = 'static'


def _arm_PADC_CO_T(cfg):
    _arm_PADC_T(cfg)
    cfg['agent']['extra']['actor_arch'] = 'per_asset_coord'


def _arm_PADC_TS_T(cfg):          # base = the exp5 TS_T config (see BASE2)
    _arm_PADC_T(cfg)


def _arm_RISKX10_T(cfg):
    cfg['training']['risk_shaping'] = 'renovation_incl_closure'
    cfg['training']['risk_shaping_scale'] = 10.0


# --- block 3 (2026-11-03): controls -------------------------------------------------------------
T_WIDE_HIDDEN = [256, 256]


def _arm_PERASSET_RAW_T(cfg):
    _arm_PERASSET_T(cfg)
    cfg['training']['reward_transform'] = 'none'


def _arm_T_WIDE(cfg):
    cfg['agent']['extra']['actor_hidden_dims'] = list(T_WIDE_HIDDEN)


INSTANCES2 = ('bcn40_mk', 'bcn80_mk')
ARMS2 = (('PADC_OH_T', _arm_PADC_OH_T), ('PADC_SE_T', _arm_PADC_SE_T),
         ('PADC_CO_T', _arm_PADC_CO_T), ('PADC_TS_T', _arm_PADC_TS_T))
EXTRA2 = (('bcn80_mk', 'RISKX10_T', 42),)          # single runs, after the seed-major block
BASE2 = {'PADC_TS_T': 'TS_T'}                      # exp5 ladder arm each arm starts from (else T)
ARMS3 = (('PERASSET_RAW_T', _arm_PERASSET_RAW_T), ('T_WIDE', _arm_T_WIDE))   # on INSTANCES2
ALL_ARMS = dict(ARMS + ARMS2 + ARMS3 + (('RISKX10_T', _arm_RISKX10_T),))


def arm_config(inst: str, arm: str, seed: int, budget_s: int) -> dict:
    cfg = _g5.ladder_config(inst, BASE2.get(arm, 'T'), seed, budget_s)  # exp5 T / TS_T exactly
    assert cfg['training']['reward_transform'] == 'symlog'
    ALL_ARMS[arm](cfg)
    cfg['training'].update(SNAPSHOT)
    cfg['run_name'] = f'{NS}/{inst}_{arm}_s{seed}'
    return cfg


def build(budget_s: int, seeds=SEEDS) -> list[tuple[str, dict, str]]:
    """(config stem, config dict, block): block 1 seed-major, block 2 seed-major, the single
    runs, then block 3 seed-major. Appending only, so earlier registry indices never move."""
    def entry(inst, arm, seed):
        return (f'{PREFIX}_{inst}_{arm}_s{seed}', arm_config(inst, arm, seed, budget_s), arm)
    return ([entry(inst, arm, seed) for seed in seeds for inst in INSTANCES for arm, _fn in ARMS
             if (inst, arm) not in SKIP]
            + [entry(inst, arm, seed) for seed in seeds for inst in INSTANCES2 for arm, _fn in ARMS2]
            + [entry(inst, arm, seed) for inst, arm, seed in EXTRA2]
            + [entry(inst, arm, seed) for seed in seeds for inst in INSTANCES2 for arm, _fn in ARMS3])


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
    n1 = sum(1 for _s, _c, b in entries if b in dict(ARMS))
    n3 = sum(1 for _s, _c, b in entries if b in dict(ARMS3))
    print(f'wrote {n} configs -> {out.relative_to(ROOT)}: block 1 = {n1} ({"/".join(a_ for a_, _ in ARMS)} x '
          f'{"/".join(INSTANCES)} x seeds {SEEDS}, minus {sorted(SKIP)}), block 2 = {n - n1 - n3} '
          f'({"/".join(a_ for a_, _ in ARMS2)} x {"/".join(INSTANCES2)} x seeds {SEEDS} + {EXTRA2}); '
          f'block 3 = {n3} ({"/".join(a_ for a_, _ in ARMS3)}); '
          f'{a.budget_hours:.0f} h budget in 120 h; ~{n * 120 * 16 / 1000:.0f}k SBU)')
    print(f'dispatch: WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{out.name} 0-{n1 - 1}')
    print(f'          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{out.name} {n1}-{n - n3 - 1}')
    print(f'          WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{out.name} {n - n3}-{n - 1}')
    print(f'process:  python experiments/process_results.py --namespace {NS} --baseline T '
          f'--baseline-from exp5 --policy selected')


if __name__ == '__main__':
    main()
