"""bcnmixed20g: the core RL suite, the safeguarded heuristics and the DP floor on BcnMixed20 with Gamma dynamics (2026-11-12).

Why (RL Paper/notes/bcn-gamma-safereactive-2026-11-12.md): Robbert asked for the SF round-2 adjustments on Barcelona
(Gamma dynamics, d_init on [0, 1], safeguarded heuristics, mean ongoing renovations >= 2) and an instance where the DP
floor vs the untuned SafeReactive is > 2x. The route-coverage sets show no closure coupling; on the BcnMixed20 asset
set a 500 x 10 screen gives exact / additive up to 1.40 under SafeReactive. Robbert (2026-11-12, meeting in 3 days):
"give me the barcelona configs to dispatch".

Instance (instances/instance_bcnmixed20g.json): BcnMixed20 (bcnmixed20_mk without the Markov keys: Gamma-Wiener,
sigma_h 0, full durations, tcf 10, maintenance scale 0.37, risk rule #15 as BcnMixed20), heuristic_safeguard =
'zone_cut', d_init = screen candidate 49 (Robbert, 2026-11-12, after the local floors: DP floor vs SafeReactive on
test episodes 0-2 1.94x, 1.72x against the screen's 10-episode SafeReactive mean; 434 = the screen maximum gave 1.75x,
86 1.95x; `--cand` rebuilds the instance from the screen for another candidate). Structural audit all PASS.

Entries (namespace bcnmixed20g, seeds 42-43 = classification):
   0      DP/BCD clairvoyant floor (exp5 settings: 27 h per episode cap, 16 workers)
   1      untuned SafeReactive (reactive d = 1.0, no repair / restrict, + safeguard) -> namespace bcnmixed20g_untuned
   2-9    8 safeguarded heuristics (exp5-heuristics protocol #23: 24 h Optuna, 4 h early stop, 30 tuning episodes,
          validation eval_seed + 1000 x 10, test 50) at the strict TAP throughout (no tap_rel_gap: avoids the
          2026-11-08 travel-baseline offset, as bcnmixed)
  10-17   core RL: T, PADC_T, PADC_CO_T, PADC_TS_T x seeds 42-43 (seed-major) = the exp5 / exp5-perasset bcn20_mk
          configs exactly (train_tap_rel_gap 0.01 as exp5), instance switched
PPO budget: 44 h of training in a 48 h walltime (Robbert, 2026-11-12: 2 days first, resume later if desired; every
PPO run ends with <run>/resume/ for a continuation, which is not built yet). Barcelona trains ~10x slower per episode
than Sioux Falls, so 44 h buys far fewer episodes than exp5's 110 h: read these as early-training results.

Run:      python configs/gen_bcnmixed20g.py [--budget-hours 44] [--cand 49 --screen S]
Dispatch: WALLTIME=48:00:00 bash hpc/submit.sh hpc/registries/bcnmixed20g.json 0-1     (floor + SafeReactive)
          WALLTIME=36:00:00 bash hpc/submit.sh hpc/registries/bcnmixed20g.json 2-9     (heuristics)
          WALLTIME=48:00:00 bash hpc/submit.sh hpc/registries/bcnmixed20g.json 10-17   (core RL, 44 h training)
Process:  python experiments/select_best_heuristic.py --namespace bcnmixed20g
          python experiments/process_results.py --namespace bcnmixed20g --baseline T --policy selected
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

NS = 'bcnmixed20g'
NS_UNTUNED = 'bcnmixed20g_untuned'
PREFIX = 'bcnmg'
INST = 'bcnmixed20g'
BASE = 'bcn20_mk'                           # exp5 config the arms are built from
SEEDS = (42, 43)
CORE_ARMS = ('T', 'PADC_T', 'PADC_CO_T', 'PADC_TS_T')
LADDER = {a for a, _fn in _g5.LADDER_ARMS}
FLOOR_EPISODE_S = 97200


def _verify_instance():
    from experiments.instance_audit import structural_audit
    p = ROOT / 'instances' / f'instance_{INST}.json'
    d = json.loads(p.read_text())
    problems = []
    if d.get('network') != _g5.NETWORK:
        problems.append(f"network={d.get('network')!r}")
    if d.get('dynamics', 'gamma') != 'gamma' or any(k.startswith('markov_') for k in d):
        problems.append('not Gamma dynamics')
    if d.get('heuristic_safeguard') != 'zone_cut':
        problems.append(f"heuristic_safeguard={d.get('heuristic_safeguard')!r}")
    if d.get('risk_base_per_asset') is None or d.get('risk_rule') is None:
        problems.append('no per-asset risk rule')
    if (d.get('comments') or {}).get('maint_cost_scale') != _g5.MAINT_COST_SCALE:
        problems.append('maint_cost_scale')
    fails = [c['check'] for c in structural_audit(p).checks if c['status'] == 'FAIL']
    if fails:
        problems.append(f'structural audit FAIL: {fails}')
    if problems:
        raise SystemExit(f'{p.name}: ' + '; '.join(problems))
    return d


def _retarget(cfg: dict, run_name: str) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg['instance'] = f'instances/instance_{INST}.json'
    cfg['run_name'] = run_name
    return cfg


def ppo_config(arm: str, seed: int, budget_s: int) -> dict:
    base = (_g5.ladder_config(BASE, arm, seed, budget_s) if arm in LADDER
            else _gp.arm_config(BASE, arm, seed, budget_s))
    return _retarget(base, f'{NS}/{INST}_{arm}_s{seed}')


def heuristic_config(heuristic: str) -> dict:
    cfg = _gh.heuristic_config(INST, heuristic, 24 * 3600, 4 * 3600, run_name=f'{NS}/{INST}_{heuristic}')
    cfg['training'].pop('tap_rel_gap', None)        # strict TAP throughout (see docstring)
    return cfg


def safe_reactive_config() -> dict:
    cfg = _gh.heuristic_config(INST, 'reactive', 60, 60, n_tune=1, run_name=f'{NS_UNTUNED}/{INST}_safereactive')
    cfg['training'].pop('tap_rel_gap', None)
    cfg['agent']['extra']['param_space'] = {'threshold': {'type': 'float', 'low': 1.0, 'high': 1.0}}
    return cfg


def floor_config() -> dict:
    return _retarget(_g5.floor_config(BASE, 'clairvoyant', FLOOR_EPISODE_S), f'{NS}/{INST}_clairvoyant')


def build(budget_s: int) -> list[tuple[str, dict, str]]:
    out = [(f'{PREFIX}_{INST}_clairvoyant', floor_config(), 'floor'),
           (f'{PREFIX}_{INST}_safereactive', safe_reactive_config(), 'safe_reactive')]
    out += [(f'{PREFIX}_{INST}_{h}', heuristic_config(h), 'heuristic') for h in _gh.HEURISTICS]
    out += [(f'{PREFIX}_{INST}_{arm}_s{s}', ppo_config(arm, s, budget_s), arm) for s in SEEDS for arm in CORE_ARMS]
    return out


def install_candidate(cand: int, screen: Path) -> None:
    """Rewrite the instance's d_init from screen candidate `cand` (bg_screen.py output, scratch)."""
    import gzip
    p = ROOT / 'instances' / f'instance_{INST}.json'
    d = json.loads(p.read_text())
    raw = gzip.open(screen).read() if screen.suffix == '.gz' else screen.read_bytes()
    c = next(x for x in json.loads(raw)['candidates'] if x['cand'] == cand)
    s = c['summary']
    d['d_init'] = [float(x) for x in c['d_init']]
    d['instance_id'] = d['instance_id'].rsplit('-c', 1)[0] + f'-c{cand}'
    d['comments']['d_init_rule'] = (
        f'screen candidate {cand} of 500 (iid uniform on [0, 1), rng 0); SafeReactive over 10 bg_screen episodes: '
        f'exact {s["exact_mean"] / 1e9:.3f} B, additive {s["add_mean"] / 1e9:.3f} B, exact/additive {s["ratio_total"]:.3f}')
    p.write_text(json.dumps(d, indent=1) + '\n')
    print(f'{p.name}: d_init <- candidate {cand}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--budget-hours', type=float, default=44.0)
    ap.add_argument('--cand', type=int, default=None, help='rewrite d_init from this screen candidate first')
    ap.add_argument('--screen', type=Path, default=None, help='bg_screen.py output (.json or .json.gz) for --cand')
    a = ap.parse_args()
    if a.cand is not None:
        if a.screen is None:
            raise SystemExit('--cand needs --screen')
        install_candidate(a.cand, a.screen)
    inst = _verify_instance()
    entries = build(int(round(a.budget_hours * 3600)))
    reg = []
    for stem, cfg, block in entries:
        (HERE / f'{stem}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{stem}.json', 'run_name': None, 'seed': None, 'block': block})
    out = ROOT / 'hpc' / 'registries' / f'{NS}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    for i, (stem, _c, block) in enumerate(entries):
        print(f'{i:3d}  {block:13s} {stem}')
    wall = {'heuristic': 36}
    sbu = sum(wall.get(b, 48) for _s, _c, b in entries) * 16 / 1000
    print(f"wrote {len(entries)} configs -> {out.relative_to(ROOT)} (instance {inst['instance_id']}, "
          f"{a.budget_hours:.0f} h PPO budget; walltime ceiling {sbu:.1f}k SBU)")


if __name__ == '__main__':
    main()
