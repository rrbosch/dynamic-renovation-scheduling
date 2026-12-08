"""bcnmixed20g ablation of PADC_CO_T: the 2 x 2 actor x critic grid plus the coordination gate under both critics,
5 seeds per cell (2026-11-16).

Why: BcnMixed20g is the one Barcelona instance where PADC_CO_T separates from the tuned heuristic (1.25x floor vs
1.48x, seeds 42-43; PADC_T 1.49x, T 2.01x). Robbert (2026-11-16) asked which runs an ablation of PADC_CO needs and
said "Yes, build it" to the full 5-seed version.

Cells (the decomposed critic always trains on the linear reward: agents/ppo.py training_reward sums the components
in critic_mode='asset', so "linear reward" is part of the DC factor, not a separate one):
  cell           actor              critic      reward   existing        built here
  T              flat               joint       symlog   s42-43          s44-46
  PERASSET_T     per-asset          joint       symlog   -               s42-46
  DECOMP_T       flat               per-asset   linear   -               s42-46
  PADC_T         per-asset          per-asset   linear   s42-43          s44-46
  PADC_CO_T      per-asset + gate   per-asset   linear   s42-43          s44-46
  PERASSET_CO_T  per-asset + gate   joint       symlog   -               s42-46   (new arm; gate + joint critic
                                                                                   allowed since 2026-11-16)
Every config is the bcnmixed20g core-RL config of its arm (gen_bcnmixed20g.ppo_config: exp5 bcn20_mk arm,
instance switched, 44 h training) with only the seed changed; the generator checks that seed 42 of the existing
cells regenerates to the dispatched config byte for byte. Runs land in the bcnmixed20g namespace next to s42-43.

Entries (registry hpc/registries/bcnmixed20g_ablation.json):
   0-5    new cells, seeds 42-43 (classification first: PERASSET_T, DECOMP_T, PERASSET_CO_T)
   6-23   all six cells, seeds 44-46 (seed-major)
Run:      python configs/gen_bcnmg_ablation.py
Dispatch: WALLTIME=48:00:00 bash hpc/submit.sh hpc/registries/bcnmixed20g_ablation.json 0-23
Process:  python experiments/process_results.py --namespace bcnmixed20g --baseline T --policy selected
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import gen_bcnmixed20g as _bm                                     # noqa: E402

NS, INST, PREFIX = _bm.NS, _bm.INST, _bm.PREFIX
REG = 'bcnmixed20g_ablation'
CELLS = ('T', 'PERASSET_T', 'DECOMP_T', 'PADC_T', 'PADC_CO_T', 'PERASSET_CO_T')
EXISTING = ('T', 'PADC_T', 'PADC_CO_T')                           # s42-43 in bcnmixed20g already
NEW = tuple(c for c in CELLS if c not in EXISTING)
CLASSIFY_SEEDS = (42, 43)
EXTRA_SEEDS = (44, 45, 46)
BUDGET_S = 44 * 3600
WALL_H = 48


def ppo_config(arm: str, seed: int) -> dict:
    if arm == 'PERASSET_CO_T':                                    # PERASSET_T + the coordination gate
        cfg = _bm.ppo_config('PERASSET_T', seed, BUDGET_S)
        cfg['agent']['extra']['actor_arch'] = 'per_asset_coord'
        cfg['run_name'] = f'{NS}/{INST}_{arm}_s{seed}'
        return cfg
    return _bm.ppo_config(arm, seed, BUDGET_S)


def _check_against_dispatched() -> None:
    """Seed 42 of the existing cells must regenerate to the config that produced the s42 run."""
    for arm in EXISTING:
        p = HERE / f'{PREFIX}_{INST}_{arm}_s42.json'
        if json.loads(p.read_text()) != ppo_config(arm, 42):
            raise SystemExit(f'{p.name}: regenerated config differs from the dispatched one; '
                             'the extra seeds would not be comparable')


def build() -> list[tuple[str, dict, str]]:
    out = [(arm, s) for s in CLASSIFY_SEEDS for arm in NEW]
    out += [(arm, s) for s in EXTRA_SEEDS for arm in CELLS]
    return [(f'{PREFIX}_{INST}_{arm}_s{s}', ppo_config(arm, s), arm) for arm, s in out]


def main():
    _bm._verify_instance()
    _check_against_dispatched()
    entries = build()
    reg = []
    for stem, cfg, block in entries:
        p = HERE / f'{stem}.json'
        if p.exists() and json.loads(p.read_text()) != cfg:
            raise SystemExit(f'{p.name} exists with different content; refusing to overwrite')
        p.write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{stem}.json', 'run_name': None, 'seed': None, 'block': block})
    out = ROOT / 'hpc' / 'registries' / f'{REG}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    for i, (stem, _c, block) in enumerate(entries):
        print(f'{i:3d}  {block:14s} {stem}')
    print(f'wrote {len(entries)} configs -> {out.relative_to(ROOT)} ({BUDGET_S / 3600:.0f} h training, '
          f'walltime ceiling {len(entries) * WALL_H * 16 / 1000:.1f}k SBU)')


if __name__ == '__main__':
    main()
