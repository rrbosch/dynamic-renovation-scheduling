"""sfg-padcfix: three fixes for PADC's collapse on TNTP Sioux Falls (2026-11-15).

Why (RL Paper/notes/padc-sf-diagnosis-2026-11-15.md): on SF20g / SF38g every PADC arm leaves failed assets
unrenovated (mean wait 4-13 epochs against ~1 for SafeReactive(1), the heuristics and the floor). Unguarded PPO
sometimes closes a link set that splits the zone set; such an epoch costs up to 32 B of travel (~2,000x a median
epoch). PADC's linear-reward travel head cannot fit that tail (corr 0.01-0.32 with the realised travel), and its
advantage noise (std 2.9-6.8 B) drowns the own-asset signal to renovate (0.07-0.7 B). Robbert (2026-11-15): "try
all three options; guard PADC, symlog travel-transform for PADC, warmstart PADC".

Arms (each = the sfg PADC_T config of its instance with ONE change):
  PADC_GUARD_T  ppo_kwargs.zone_guard = True: the heuristics' zone-cut guard on the PPO sampler, exact masked
                factorisation (agents/ppo.py _guard_resolve); evaluation is guarded too. Removes the tail at its
                source. NOTE: the DP floor stays unguarded.
  PADC_TSYM_T   ppo_kwargs.travel_transform = 'symlog', travel_symlog_scale = 10: the travel component becomes
                s * symlog(travel / s), s = 10 x mean c_ren (~138 M EUR on sf20g); linear below s, logarithmic
                above. The asset heads stay linear.
  PADC_WS_T     warm start = the exp5 HT_PT_T curriculum (4 h Optuna tuning of the valuedensity teacher, guarded;
                PT = behavioural cloning on the real env until the BC loss plateaus for 1 h) with the PADC actor
                and critic; agents/ppo.py _update_bc_asset fits the actor AND the per-asset heads on the teacher.
Extra blocks (Robbert did not ask for them):
  PADC_WSG_T    warm start + guard. Added after the local pilots (2026-11-15, RL Paper notes/
                padc_sf_2026-11-15/pilot_compare_out.txt): the warm-started student renovates failed assets at once
                (wait 1.0 epoch) but cannot reproduce its teacher's guard with a factorised actor, so it reopens zone
                cuts (16 cut-creating decisions in 10 test episodes, half of its travel). Recommended.
  PADC_ALL_T    all three changes together (optional).

Instances sf20g, sf38g (namespace sfg_padcfix); seeds 42-43 (classification); 44 h training in a 48 h walltime,
as sfg. Controls are the sfg PADC_T runs (same configs minus the change):
Process:  python experiments/process_results.py --namespace sfg_padcfix --baseline PADC_T --baseline-from sfg --policy selected

Run:      python configs/gen_sfg_padcfix.py [--budget-hours 44]
          python configs/gen_sfg_padcfix.py --pilot [--pilot-hours 2.5 --pilot-workers 4]   (local pilots, sf20g)
Dispatch: WALLTIME=48:00:00 bash hpc/submit.sh hpc/registries/sfg_padcfix.json 0-15   (three arms + PADC_WSG_T)
          WALLTIME=48:00:00 bash hpc/submit.sh hpc/registries/sfg_padcfix.json 16-19  (optional PADC_ALL_T)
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
sys.path.insert(0, str(ROOT))
import gen_sfg as _sf                                             # noqa: E402
import gen_exp5 as _g5                                            # noqa: E402
import gen_exp5_perasset as _gp                                   # noqa: E402

NS = 'sfg_padcfix'
PREFIX = 'sfgpf'
INSTANCES = _sf.INSTANCES
SEEDS = _sf.SEEDS
TRAVEL_SYMLOG_SCALE = 10.0
ARMS = ('PADC_GUARD_T', 'PADC_TSYM_T', 'PADC_WS_T')
EXTRA = ('PADC_WSG_T', 'PADC_ALL_T')


def _guard(cfg):
    cfg['agent']['extra'].setdefault('ppo_kwargs', {})['zone_guard'] = True


def _tsym(cfg):
    pk = cfg['agent']['extra'].setdefault('ppo_kwargs', {})
    pk['travel_transform'] = 'symlog'
    pk['travel_symlog_scale'] = TRAVEL_SYMLOG_SCALE


def _ws_base(inst: str, seed: int, budget_s: int) -> dict:
    """exp5 HT_PT_T of the instance's base with the PADC actor + critic (= what PADC_T changes on T)."""
    cfg = _g5.ladder_config(_sf.BASE[inst], 'HT_PT_T', seed, budget_s)
    _gp._arm_PADC_T(cfg)
    cfg['training'].update(_gp.SNAPSHOT)
    return cfg


def arm_config(inst: str, arm: str, seed: int, budget_s: int) -> dict:
    run = f'{NS}/{inst}_{arm}_s{seed}'
    if arm in ('PADC_WS_T', 'PADC_WSG_T', 'PADC_ALL_T'):
        cfg = _sf._to_sf(_ws_base(inst, seed, budget_s), inst, run)
    else:
        cfg = _sf._to_sf(_gp.arm_config(_sf.BASE[inst], 'PADC_T', seed, budget_s), inst, run)
    if arm in ('PADC_GUARD_T', 'PADC_WSG_T', 'PADC_ALL_T'):
        _guard(cfg)
    if arm in ('PADC_TSYM_T', 'PADC_ALL_T'):
        _tsym(cfg)
    return cfg


def build(budget_s: int) -> list[tuple[str, dict, str]]:
    out = [(f'{PREFIX}_{inst}_{arm}_s{s}', arm_config(inst, arm, s, budget_s), arm)
           for s in SEEDS for inst in INSTANCES for arm in ARMS]
    out += [(f'{PREFIX}_{inst}_{arm}_s{s}', arm_config(inst, arm, s, budget_s), arm)
            for arm in EXTRA for s in SEEDS for inst in INSTANCES]
    return out


def pilot_configs(hours: float, workers: int) -> list[tuple[str, dict]]:
    """Local sf20g pilots (s42): control PADC_T + the three arms, short budget, 30-min snapshots scored on 10
    validation episodes post-hoc. The WS pilot skips the 4 h HT tuning (teacher = the HT_PT_T start
    parameters) and plateaus PT after 20 min."""
    budget = int(round(hours * 3600))
    out = []
    for arm in ('PADC_T',) + ARMS:
        cfg = (_sf._to_sf(_gp.arm_config(_sf.BASE['sf20g'], 'PADC_T', 42, budget), 'sf20g', '')
               if arm == 'PADC_T' else arm_config('sf20g', arm, 42, budget))
        tr = cfg['training']
        tr['n_workers'] = workers
        tr['snapshot_dense_interval_seconds'] = 1800.0
        tr['snapshot_dense_until_seconds'] = float(budget)
        tr['snapshot_eval_episodes'] = 10
        tr['posthoc_eval'] = True
        tr['posthoc_eval_episodes'] = 10
        if arm == 'PADC_WS_T':
            tr.pop('curriculum_heuristic_tune', None)
            tr['phase_loss_plateau_seconds'] = 1200
        cfg['run_name'] = f'_pilot_padcfix/sf20g_{arm}_s42'
        out.append((f'_pilot_padcfix_sf20g_{arm}_s42', cfg))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--budget-hours', type=float, default=44.0)
    ap.add_argument('--pilot', action='store_true')
    ap.add_argument('--pilot-hours', type=float, default=2.5)
    ap.add_argument('--pilot-workers', type=int, default=4)
    a = ap.parse_args()
    _sf._verify_instances()
    if a.pilot:
        for stem, cfg in pilot_configs(a.pilot_hours, a.pilot_workers):
            (HERE / f'{stem}.json').write_text(json.dumps(cfg, indent=2) + '\n')
            print(f'configs/{stem}.json')
        return
    entries = build(int(round(a.budget_hours * 3600)))
    reg = []
    for stem, cfg, block in entries:
        (HERE / f'{stem}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{stem}.json', 'run_name': None, 'seed': None, 'block': block})
    out = ROOT / 'hpc' / 'registries' / f'{NS}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    for i, (stem, _c, block) in enumerate(entries):
        print(f'{i:3d}  {block:13s} {stem}')
    n_blk = len(SEEDS) * len(INSTANCES)
    print(f'wrote {len(entries)} configs -> {out.relative_to(ROOT)} ({a.budget_hours:.0f} h PPO budget); walltime '
          f'ceilings: three arms {3 * n_blk * 48 * 16 / 1000:.1f}k SBU, per extra block '
          f'{n_blk * 48 * 16 / 1000:.1f}k SBU')


if __name__ == '__main__':
    main()
