"""sfg: the full RL suite, the safeguarded heuristics and the DP floor on TNTP Sioux Falls, Gamma dynamics (2026-11-11).

Why (RL Paper/notes/sf-tntp-instances-2026-11-11.md section 7): on the Barcelona family the tuned best heuristic sits
at 1.14-1.20x the DP floor, so an RL policy can at best tie it. On the real TNTP Sioux Falls network (key
'sioux_falls_tntp'; the old 'sioux_falls' loader is not Sioux Falls) with Gamma dynamics and continuous initial
states, the screened champions leave a 2x gap to the best heuristic tuned WITH the safeguard (local screen, test
episodes 0-2, short tuning): SF20g c354 2.17x, SF38g c36 2.37x. Robbert (2026-11-11): "Build the safeguard into
the repo heuristics, prep the configs for a full SF run (heuristics + full RL suite, 20 and 38 variant)."

Instances (instances/instance_sf{20,38}g.json, network sioux_falls_tntp, Gamma-Wiener, sigma_h 0, full renovation
durations, traffic cost factor 0.05, maintenance scale 0.37, risk rule #15):
  sf20g  the 20 interior roads (outer face excluded) with the largest single-closure TSTT increase, d_init =
         screen candidate 354 of 500 (iid uniform on [0, 1))
  sf38g  all 38 roads, d_init = screen candidate 36 of 200
Both set heuristic_safeguard = 'zone_cut': every rule-based heuristic built for them (Optuna trials, validation
and test passes, the PPO arms' imitation / HT targets, floor warm starts) drops a renovation start that would cut
a node off (agents.heuristics.ZoneCutGuard). PPO policies and the floor are NOT guarded: they pay the cost of a
cut (sf38g's ring nodes have two roads, so structural audit C1 'pair zone cut' FAILs there by design).

Entries (namespace sfg, seeds 42-43 = classification, seed policy 2026-10-13; registry order):
   0-1    DP/BCD clairvoyant floor (exp5 settings: 27 h per episode cap, 16 workers; SF episodes take minutes)
   2-3    untuned SafeReactive (reactive d = 1.0, no repair / restrict, + safeguard) -> namespace sfg_untuned,
          kept out of the best-heuristic selection; the 'floor vs SafeReactive' row
   4-19   8 safeguarded heuristics x 2 instances (exp5-heuristics protocol #23: 24 h Optuna, 4 h early stop,
          30 tuning episodes, validation = eval_seed + 1000 x 10 episodes, test = 50 shared-CRN episodes)
  20-35   core RL: T, PADC_T, PADC_CO_T, PADC_TS_T x 2 instances x seeds 42-43 (seed-major) = the bcnmixed suite
  36-71   rest of the suite: exp5 ladder HT_PT_T, HT_PT_TS_T, TS_T, CV_T, CVTS_T + exp5-perasset PERASSET_T,
          DECOMP_T, PADC_OH_T, PADC_SE_T x 2 instances x seeds 42-43 (seed-major)
Every PPO arm = the exp5 / exp5-perasset config of bcn20_mk (sf20g) or bcn40_mk (sf38g) exactly (they differ
only in instance and run name), with network, instance and TAP switched.

PPO budget (Robbert, 2026-11-12: "make the 5-day long rungs only 2 days initially, i can resume them later if
desired"): 44 h of training in a 48 h walltime (default --budget-hours 44; exp5 used 110 h in 120 h). SF evaluation
episodes take seconds, so the in-job post-hoc pass (validation selection over every snapshot, 50 test episodes)
fits the 4 h reserve. Curriculum caps scale with the budget (curriculum_phase_budget_frac, the CV ladder's rung
deadlines), so a 44 h run is not exactly the first 44 h of a 110 h run; every curriculum normally exits on its
plateau well inside 44 h. Every PPO run ends with a resume point <run>/resume/{agent/, resume_state.json} (final
weights, normalisation stats, optimizer moments, episode counter, elapsed seconds; training/ppo_trainer.py
_save_resume_point) for a later continuation to the full budget.

TAP: Algorithm B at the strict default tolerance everywhere -- train_tap_rel_gap, tap_rel_gap and the HT tuner's
tap_rel_gap are dropped. Sioux Falls solves take milliseconds, and one tolerance throughout cannot carry the
construction-tolerance travel-baseline offset (the 2026-11-08 exp5-heuristics bug).

Run:      python configs/gen_sfg.py [--budget-hours 44]
Dispatch: WALLTIME=48:00:00  bash hpc/submit.sh hpc/registries/sfg.json 0-3       (floors + untuned SafeReactive)
          WALLTIME=36:00:00  bash hpc/submit.sh hpc/registries/sfg.json 4-19      (heuristics)
          WALLTIME=48:00:00  bash hpc/submit.sh hpc/registries/sfg.json 20-35     (core RL, 44 h training)
          WALLTIME=48:00:00  bash hpc/submit.sh hpc/registries/sfg.json 36-71     (rest of the RL suite)
Process:  python experiments/select_best_heuristic.py --namespace sfg
          python experiments/process_results.py --namespace sfg --baseline T --policy selected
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
import gen_exp5 as _g5                                            # noqa: E402
import gen_exp5_perasset as _gp                                   # noqa: E402
import gen_exp5_heuristics as _gh                                 # noqa: E402

NS = 'sfg'
NS_UNTUNED = 'sfg_untuned'
PREFIX = 'sfg'
NETWORK = 'sioux_falls_tntp'
TAP_BACKEND = 'algb'
INSTANCES = ('sf20g', 'sf38g')
BASE = {'sf20g': 'bcn20_mk', 'sf38g': 'bcn40_mk'}       # exp5 config each instance's arms are built from
SEEDS = (42, 43)
CORE_ARMS = ('T', 'PADC_T', 'PADC_CO_T', 'PADC_TS_T')
REST_ARMS = ('HT_PT_T', 'HT_PT_TS_T', 'TS_T', 'CV_T', 'CVTS_T', 'PERASSET_T', 'DECOMP_T', 'PADC_OH_T', 'PADC_SE_T')
LADDER = {a for a, _fn in _g5.LADDER_ARMS}
FLOOR_EPISODE_S = 97200                    # = exp5 floors (27 h per episode cap)
MAINT_COST_SCALE = 0.37
ALLOWED_AUDIT_FAILS = {'C1 pair zone cut'}  # the heuristics' safeguard handles it; PPO / floor pay for a cut


def _verify_instances():
    """Refuse instances that are not the safeguarded SF Gamma champions."""
    from experiments.instance_audit import structural_audit
    for inst in INSTANCES:
        p = ROOT / 'instances' / f'instance_{inst}.json'
        if not p.exists():
            raise SystemExit(f'missing {p.relative_to(ROOT)}')
        d = json.loads(p.read_text())
        problems = []
        if d.get('network') != NETWORK:
            problems.append(f"network={d.get('network')!r}")
        if d.get('dynamics', 'gamma') != 'gamma' or any(k.startswith('markov_') for k in d):
            problems.append(f"dynamics={d.get('dynamics')!r} (Gamma expected)")
        if d.get('heuristic_safeguard') != 'zone_cut':
            problems.append(f"heuristic_safeguard={d.get('heuristic_safeguard')!r}")
        if d.get('risk_base_per_asset') is None or d.get('risk_rule') is None:
            problems.append('no per-asset risk rule')
        if (d.get('comments') or {}).get('maint_cost_scale') != MAINT_COST_SCALE:
            problems.append(f"maint_cost_scale={(d.get('comments') or {}).get('maint_cost_scale')}")
        rep = structural_audit(p)
        fails = [c['check'] for c in rep.checks if c['status'] == 'FAIL' and c['check'] not in ALLOWED_AUDIT_FAILS]
        if fails:
            problems.append(f'structural audit FAIL: {fails}')
        if problems:
            raise SystemExit(f'{p.name}: ' + '; '.join(problems))


def _to_sf(cfg: dict, inst: str, run_name: str) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg['network'] = NETWORK
    cfg['tap_backend'] = TAP_BACKEND
    cfg['instance'] = f'instances/instance_{inst}.json'
    tr = cfg['training']
    for k in ('train_tap_rel_gap', 'tap_rel_gap'):       # one strict tolerance throughout (see docstring)
        tr.pop(k, None)
    if isinstance(tr.get('curriculum_heuristic_tune'), dict):
        tr['curriculum_heuristic_tune'].pop('tap_rel_gap', None)
    cfg['run_name'] = run_name
    return cfg


def ppo_config(inst: str, arm: str, seed: int, budget_s: int) -> dict:
    base = (_g5.ladder_config(BASE[inst], arm, seed, budget_s) if arm in LADDER
            else _gp.arm_config(BASE[inst], arm, seed, budget_s))
    return _to_sf(base, inst, f'{NS}/{inst}_{arm}_s{seed}')


def heuristic_config(inst: str, heuristic: str) -> dict:
    return _to_sf(_gh.heuristic_config(inst, heuristic, 24 * 3600, 4 * 3600), inst, f'{NS}/{inst}_{heuristic}')


def safe_reactive_config(inst: str) -> dict:
    """Untuned SafeReactive through the tuned-heuristic pipeline (validation + test passes): the param space
    pins threshold = 1.0 and has no repair / restrict thresholds, so every trial is the same policy."""
    cfg = _gh.heuristic_config(inst, 'reactive', 60, 60, n_tune=1)
    cfg['agent']['extra']['param_space'] = {'threshold': {'type': 'float', 'low': 1.0, 'high': 1.0}}
    return _to_sf(cfg, inst, f'{NS_UNTUNED}/{inst}_safereactive')


def floor_config(inst: str) -> dict:
    return _to_sf(_g5.floor_config(BASE[inst], 'clairvoyant', FLOOR_EPISODE_S), inst, f'{NS}/{inst}_clairvoyant')


def build(budget_s: int) -> list[tuple[str, dict, str]]:
    out = [(f'{PREFIX}_{inst}_clairvoyant', floor_config(inst), 'floor') for inst in INSTANCES]
    out += [(f'{PREFIX}_{inst}_safereactive', safe_reactive_config(inst), 'safe_reactive') for inst in INSTANCES]
    out += [(f'{PREFIX}_{inst}_{h}', heuristic_config(inst, h), 'heuristic')
            for inst in INSTANCES for h in _gh.HEURISTICS]
    for arms in (CORE_ARMS, REST_ARMS):
        out += [(f'{PREFIX}_{inst}_{arm}_s{s}', ppo_config(inst, arm, s, budget_s), arm)
                for s in SEEDS for inst in INSTANCES for arm in arms]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--budget-hours', type=float, default=44.0)
    ap.add_argument('--ppo-walltime-hours', type=float, default=48.0, help='for the SBU estimate only')
    a = ap.parse_args()
    _verify_instances()
    entries = build(int(round(a.budget_hours * 3600)))
    reg = []
    for stem, cfg, block in entries:
        (HERE / f'{stem}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{stem}.json', 'run_name': None, 'seed': None, 'block': block})
    out = ROOT / 'hpc' / 'registries' / f'{NS}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    for i, (stem, _c, block) in enumerate(entries):
        print(f'{i:3d}  {block:13s} {stem}')
    wall = {'floor': 48, 'safe_reactive': 48, 'heuristic': 36}
    sbu = lambda sel: sum(wall.get(b, a.ppo_walltime_hours) for _s, _c, b in entries if sel(b)) * 16 / 1000
    n_core = len(SEEDS) * len(INSTANCES) * len(CORE_ARMS)
    print(f'wrote {len(entries)} configs -> {out.relative_to(ROOT)} ({a.budget_hours:.0f} h PPO budget); walltime '
          f'ceilings: floors + SafeReactive {sbu(lambda b: b in ("floor", "safe_reactive")):.1f}k SBU, heuristics '
          f'{sbu(lambda b: b == "heuristic"):.1f}k, core RL ({n_core} runs) {sbu(lambda b: b in CORE_ARMS):.1f}k, rest '
          f'{sbu(lambda b: b in REST_ARMS):.1f}k (SBU = cores x hours at the walltime; actual use is lower)')


if __name__ == '__main__':
    main()
