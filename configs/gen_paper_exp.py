"""Paper experiments after decision #35 (2026-12-08): Experiment 1 = Sioux Falls, Experiment 2 = Bcn (= BcnMixed, Gamma).

Robbert, 2026-12-08: Markov out, Gamma in; SF is the first experiment, BcnMixed (renamed Bcn) the second; only measures
in the solution narrative; 48 h per PPO run (extensions up to 5 days kept open); R5 with a search-time budget on T,
PADC_CO_T and the best heuristic (configs/gen_r5.py, after training); stochastic durations at CV {0, small, large}.
Plan: RL Paper notes/snellius-run-plan-2026-12-08.md.

Arms (the actor x critic factorial of the bcnmixed20g ablation, configs/gen_bcnmg_ablation.py):
  T              flat actor,        joint critic,     symlog reward
  PERASSET_T     per-asset actor,   joint critic,     symlog reward
  PERASSET_CO_T  per-asset + gate,  joint critic,     symlog reward
  DECOMP_T       flat actor,        per-asset critic, linear reward
  PADC_T         per-asset actor,   per-asset critic, linear reward
  PADC_CO_T      per-asset + gate,  per-asset critic, linear reward      (the champion)
  + on SF only: PADC_ALL_T (PADC_T + warm start + zone guard + travel symlog; configs/gen_sfg_padcfix.py)
Seeds 42-46. Every PPO run: zone-cut guard on (ppo_kwargs.zone_guard; Robbert 2026-12-08: guard on every
policy except R5's root decision search), 48 h of training, one snapshot cadence for every arm (every 30 min until 12 h, then every
2 h; default chosen 2026-12-08, Robbert agreed to one cadence), validation-selected policy (decision #14).
Code: the travel-baseline fix (2398a78) is in, so these runs are not bit-comparable with the pre-fix bcnmixed20g runs;
all Bcn20 cells are retrained.

Namespaces / registries (hpc/registries/<reg>.json):
  exp1_sf        Experiment 1: sf20g, sf38g x 7 arms x 5 seeds = 70 PPO runs. Floors + heuristics: reuse `sfg`
                 (strict-TAP evaluations, unchanged by the fix) -> analysis --ref-namespace sfg.
  exp2_bcn20     Experiment 2, Bcn20 (= instance_bcnmixed20g): 6 arms x 5 seeds = 30. Floor + heuristics: reuse
                 `bcnmixed20g`.
  exp2_bcn40/80  Bcn40 / Bcn80 (instance_bcnmixed{40,80}g; d_init from the screen, experiments/screen_dinit.py):
                 floor + SafeReactive + 8 heuristics + 6 arms x 5 seeds = 40 each. Refused until the instance's
                 d_init comes from the screen.
  exp2_dur       Durations on Bcn20: instance_bcnmixed20g_cv{10,30} (renovation-duration CV 0.10 / 0.30, mean
                 duration per asset unchanged via env.renovation.calibrate, renovation_noise 'project'):
                 floor + SafeReactive + 8 heuristics + T and PADC_CO_T x 5 seeds per CV = 40. CV 0 = exp2_bcn20.
  bcn_screen_floors_<inst>  stage 2 of the d_init screen: top-3 candidates x (DP floor, SafeReactive) on test
                 episodes 0-2.

Usage:
  python configs/gen_paper_exp.py                       # exp1_sf, exp2_bcn20, exp2_dur (+ exp2_bcn40/80 if screened)
  python configs/gen_paper_exp.py --screen-floors bcnmixed40g results/_screen/bcn40g.json
  python configs/gen_paper_exp.py --install bcnmixed40g 123 results/_screen/bcn40g.json
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import gen_exp5 as _g5                                            # noqa: E402
import gen_exp5_perasset as _gp                                   # noqa: E402
import gen_exp5_heuristics as _gh                                 # noqa: E402
import gen_sfg as _sf                                             # noqa: E402
import gen_sfg_padcfix as _pf                                     # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
BUDGET_S = 48 * 3600
PPO_WALL_H = 54               # 48 h training + post-hoc selection (~42 snapshots x 10 validation + 50 test episodes)
FLOOR_EPISODE_S = 97200       # 27 h cap per DP episode (= exp5 / bcnmixed20g floors)
CELLS = ('T', 'PERASSET_T', 'DECOMP_T', 'PADC_T', 'PADC_CO_T', 'PERASSET_CO_T')
SF_EXTRA = ('PADC_ALL_T',)
DUR_ARMS = ('T', 'PADC_CO_T')
DUR_CVS = {'cv10': 0.10, 'cv30': 0.30}
CADENCE = {'snapshot_interval_seconds': 7200.0, 'snapshot_dense_interval_seconds': 1800.0,
           'snapshot_dense_until_seconds': 43200.0, 'eval_interval_seconds': 7200}
BCN = {'bcnmixed20g': ('exp2_bcn20', 'bcn20_mk'), 'bcnmixed40g': ('exp2_bcn40', 'bcn40_mk'),
       'bcnmixed80g': ('exp2_bcn80', 'bcn80_mk')}     # instance -> (namespace, exp5 base config of the arms)
LADDER = {a for a, _fn in _g5.LADDER_ARMS}


# ---------------------------------------------------------------------------
# configs
# ---------------------------------------------------------------------------

def _common(cfg: dict, run_name: str) -> dict:
    cfg = copy.deepcopy(cfg)
    tr = cfg['training']
    tr['time_budget'] = BUDGET_S
    tr.update(CADENCE)
    tr['posthoc_select_on_validation'] = True
    # zone-cut guard on every PPO policy (Robbert, 2026-12-08: "guard on all but root-decision-search");
    # a no-op on the Bcn instances (no zone-splitting asset set), binding on SF38g
    pk = cfg['agent'].setdefault('extra', {}).setdefault('ppo_kwargs', {})
    pk['zone_guard'] = True
    pk.pop('pair_mask', None)
    cfg['run_name'] = run_name
    return cfg


def _coord(cfg: dict) -> dict:
    cfg['agent']['extra']['actor_arch'] = 'per_asset_coord'
    return cfg


def bcn_ppo(inst: str, arm: str, seed: int, ns: str, base: str) -> dict:
    src = 'PERASSET_T' if arm == 'PERASSET_CO_T' else arm
    cfg = (_g5.ladder_config(base, src, seed, BUDGET_S) if src in LADDER
           else _gp.arm_config(base, src, seed, BUDGET_S))
    if arm == 'PERASSET_CO_T':
        _coord(cfg)
    cfg['instance'] = f'instances/instance_{inst}.json'
    return _common(cfg, f'{ns}/{inst}_{arm}_s{seed}')


def sf_ppo(inst: str, arm: str, seed: int) -> dict:
    if arm in SF_EXTRA:
        cfg = _pf.arm_config(inst, arm, seed, BUDGET_S)
    else:
        cfg = _sf.ppo_config(inst, 'PERASSET_T' if arm == 'PERASSET_CO_T' else arm, seed, BUDGET_S)
        if arm == 'PERASSET_CO_T':
            _coord(cfg)
    return _common(cfg, f'exp1_sf/{inst}_{arm}_s{seed}')


def heuristic(inst: str, h: str, ns: str) -> dict:
    cfg = _gh.heuristic_config(inst, h, 24 * 3600, 4 * 3600, run_name=f'{ns}/{inst}_{h}')
    cfg['training'].pop('tap_rel_gap', None)        # strict TAP throughout (as bcnmixed20g)
    return cfg


def safe_reactive(inst: str, ns: str) -> dict:
    cfg = _gh.heuristic_config(inst, 'reactive', 60, 60, n_tune=1, run_name=f'{ns}_untuned/{inst}_safereactive')
    cfg['training'].pop('tap_rel_gap', None)
    cfg['agent']['extra']['param_space'] = {'threshold': {'type': 'float', 'low': 1.0, 'high': 1.0}}
    return cfg


def floor(inst: str, ns: str, base: str, n_episodes: int = 50) -> dict:
    cfg = _g5.floor_config(base, 'clairvoyant', FLOOR_EPISODE_S)
    cfg['instance'] = f'instances/instance_{inst}.json'
    cfg['run_name'] = f'{ns}/{inst}_clairvoyant'
    cfg['training']['n_eval_episodes'] = n_episodes
    if n_episodes != 50:      # run.py's final evaluation reads final_eval_episodes (default 50)
        cfg['training']['final_eval_episodes'] = n_episodes
    return cfg


# ---------------------------------------------------------------------------
# instances
# ---------------------------------------------------------------------------

def _inst_path(inst: str) -> Path:
    return ROOT / 'instances' / f'instance_{inst}.json'


def screened(inst: str) -> bool:
    d = json.loads(_inst_path(inst).read_text())
    return str((d.get('comments') or {}).get('d_init_rule', '')).startswith('screen candidate')


def build_duration_instances() -> list[str]:
    """instance_bcnmixed20g_cv{10,30}: per asset (mu_h, sigma_h) with the deterministic duration as the mean
    and the target CV (env.renovation.calibrate, exact discrete pmf); renovation_noise 'project' (synthesis
    D30: a project's duration does not depend on its start epoch, so the floor cannot pick fast windows)."""
    from env.renovation import calibrate, deterministic_duration
    src = json.loads(_inst_path('bcnmixed20g').read_text())
    dt = float(src['dt'])
    out = []
    for tag, cv in DUR_CVS.items():
        d = copy.deepcopy(src)
        mu, sig = [], []
        for m in src['mu_h']:
            D = deterministic_duration(float(m) * dt)
            mu_dt, sig_sdt = calibrate(float(D), cv)
            mu.append(mu_dt / dt)
            sig.append(sig_sdt / math.sqrt(dt))
        d['mu_h'], d['sigma_h'] = mu, sig
        d['renovation_noise'] = 'project'
        d['instance_id'] = src['instance_id'] + f'-{tag}'
        d.setdefault('comments', {})['duration_rule'] = (
            f'decision #35 (2026-12-08): renovation-duration CV {cv:.2f}; per asset (mu_h, sigma_h) from '
            f'env.renovation.calibrate(D_i, {cv}) with D_i = the sigma = 0 duration of bcnmixed20g, so the mean '
            f'duration is unchanged; renovation_noise = project')
        name = f'bcnmixed20g_{tag}'
        _inst_path(name).write_text(json.dumps(d, indent=1) + '\n')
        out.append(name)
    return out


def install(inst: str, cand: int, screen: Path, floor_ratio: str | None = None) -> None:
    """Write screen candidate `cand` into the instance's d_init (as gen_bcnmixed20g.install_candidate)."""
    raw = gzip.open(screen).read() if screen.suffix == '.gz' else screen.read_bytes()
    res = json.loads(raw)
    c = next(x for x in res['candidates'] if x['cand'] == cand)
    s = c['summary']
    p = _inst_path(inst)
    d = json.loads(p.read_text())
    d['d_init'] = [float(x) for x in c['d_init']]
    d['instance_id'] = d['instance_id'].split('-shuf')[0].rsplit('-c', 1)[0] + f'-{inst}-c{cand}'
    d.setdefault('comments', {})['d_init_rule'] = (
        f"screen candidate {cand} of {res['n_cand']} (iid uniform on [0, 1), rng {res['cand_seed']}); SafeReactive over "
        f"{res['n_roll']} bg_screen episodes: exact {s['exact_mean'] / 1e9:.3f} B, additive {s['add_mean'] / 1e9:.3f} B, "
        f"exact/additive {s['ratio_total']:.3f}" + (f'; floor vs SafeReactive on test episodes 0-2: {floor_ratio}'
                                                   if floor_ratio else ''))
    d['heuristic_safeguard'] = 'zone_cut'
    p.write_text(json.dumps(d, indent=1) + '\n')
    print(f'{p.name}: d_init <- candidate {cand}')


def screen_floor_entries(inst: str, screen: Path, k: int = 3) -> list[tuple[str, dict, str]]:
    """Stage 2: the top-k screen candidates as scratch instances, each with a DP floor and SafeReactive on test
    episodes 0-2 (phase 'evaluation', eval_seed 42), as for Bcn20."""
    sys.path.insert(0, str(ROOT))
    from experiments.screen_dinit import load, ranked
    res = load(screen)
    base = BCN[inst][1]
    out = []
    sdir = ROOT / 'instances' / '_screen'
    sdir.mkdir(exist_ok=True)
    src = json.loads(_inst_path(inst).read_text())
    for c in ranked(res)[:k]:
        name = f'{inst}_c{c["cand"]}'
        d = copy.deepcopy(src)
        d['d_init'] = [float(x) for x in c['d_init']]
        (sdir / f'instance_{name}.json').write_text(json.dumps(d, indent=1) + '\n')
        fl = floor(inst, f'bcn_screen/{inst}', base, n_episodes=3)
        fl['instance'] = f'instances/_screen/instance_{name}.json'
        fl['run_name'] = f'bcn_screen/{name}_clairvoyant'
        sr = safe_reactive(inst, 'bcn_screen')
        sr['instance'] = f'instances/_screen/instance_{name}.json'
        sr['run_name'] = f'bcn_screen/{name}_safereactive'
        sr['training'].update(final_eval_episodes=3, validation_eval_episodes=1)
        out += [(f'scr_{name}_clairvoyant', fl, 'screen_floor'), (f'scr_{name}_safereactive', sr, 'screen_safereactive')]
    return out


# ---------------------------------------------------------------------------
# batches
# ---------------------------------------------------------------------------

def batch_exp1() -> list:
    return [(f'e1_{i}_{a}_s{s}', sf_ppo(i, a, s), a)
            for s in SEEDS for i in _sf.INSTANCES for a in CELLS + SF_EXTRA]


def batch_bcn(inst: str) -> list:
    ns, base = BCN[inst]
    out = []
    if inst != 'bcnmixed20g':                       # Bcn20 baselines exist in namespace bcnmixed20g
        out += [(f'e2_{inst}_clairvoyant', floor(inst, ns, base), 'floor'),
                (f'e2_{inst}_safereactive', safe_reactive(inst, ns), 'safe_reactive')]
        out += [(f'e2_{inst}_{h}', heuristic(inst, h, ns), 'heuristic') for h in _gh.HEURISTICS]
    out += [(f'e2_{inst}_{a}_s{s}', bcn_ppo(inst, a, s, ns, base), a) for s in SEEDS for a in CELLS]
    return out


def batch_dur(insts: list[str]) -> list:
    ns, base = 'exp2_dur', 'bcn20_mk'
    out = []
    for inst in insts:
        out += [(f'e2d_{inst}_clairvoyant', floor(inst, ns, base), 'floor'),
                (f'e2d_{inst}_safereactive', safe_reactive(inst, ns), 'safe_reactive')]
        out += [(f'e2d_{inst}_{h}', heuristic(inst, h, ns), 'heuristic') for h in _gh.HEURISTICS]
    out += [(f'e2d_{inst}_{a}_s{s}', bcn_ppo(inst, a, s, ns, base), a)
            for s in SEEDS for inst in insts for a in DUR_ARMS]
    return out


def extension_entries(registry: str, ids: list[int], days: float) -> list:
    """Continuations of finished PPO runs (decision #35: extensions up to 5 days): same config and run dir,
    training.continue_from = the run dir, time_budget = the TOTAL training time. Walltime per job =
    (days x 24 h - 48 h already trained) + the post-hoc reserve."""
    reg = json.loads((ROOT / 'hpc' / 'registries' / f'{registry}.json').read_text())
    out = []
    for i in ids:
        src = ROOT / reg[i]['config']
        cfg = json.loads(src.read_text())
        if cfg['agent']['agent_type'] != 'ppo':
            raise SystemExit(f'{src.name}: not a PPO run')
        cfg['training']['continue_from'] = f"results/{cfg['run_name']}"
        cfg['training']['time_budget'] = int(days * 86400)
        out.append((f'{src.stem}_ext{days:g}d', cfg, f'ext_{reg[i]["block"]}'))
    return out


def write(entries: list, registry: str) -> Path:
    reg = []
    for stem, cfg, block in entries:
        p = HERE / f'{stem}.json'
        if p.exists() and json.loads(p.read_text()) != cfg:
            raise SystemExit(f'{p.name} exists with different content; refusing to overwrite (registry indices '
                             'must stay stable once dispatched)')
        p.write_text(json.dumps(cfg, indent=2) + '\n')
        reg.append({'config': f'configs/{stem}.json', 'run_name': None, 'seed': None, 'block': block})
    out = ROOT / 'hpc' / 'registries' / f'{registry}.json'
    out.write_text(json.dumps(reg, indent=1) + '\n')
    blocks: dict[str, list[int]] = {}
    for i, (_s, _c, b) in enumerate(entries):
        blocks.setdefault(b, []).append(i)
    span = ', '.join(f'{b} {v[0]}-{v[-1]}' if len(v) > 1 else f'{b} {v[0]}' for b, v in blocks.items())
    print(f'{registry}: {len(entries)} entries ({span})')
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--screen-floors', nargs=2, metavar=('INST', 'SCREEN'))
    ap.add_argument('--install', nargs=3, metavar=('INST', 'CAND', 'SCREEN'))
    ap.add_argument('--floor-ratio', default=None, help='with --install: the stage-2 result, for the record')
    ap.add_argument('--extend', nargs='+', metavar=('REGISTRY', 'ID'),
                    help='continuation configs for registry entries, e.g. --extend exp2_bcn20 4 10 16')
    ap.add_argument('--days', type=float, default=5.0, help='with --extend: total training days')
    a = ap.parse_args()
    if a.extend:
        reg, ids = a.extend[0], [int(x) for x in a.extend[1:]]
        write(extension_entries(reg, ids, a.days), f'{reg}_ext')
        print(f'dispatch: WALLTIME={int(a.days * 24 - 48 + PPO_WALL_H - 48)}:00:00 bash hpc/submit.sh '
              f'hpc/registries/{reg}_ext.json 0-{len(ids) - 1}')
        return
    if a.install:
        install(a.install[0], int(a.install[1]), Path(a.install[2]), a.floor_ratio)
        return
    if a.screen_floors:
        inst = a.screen_floors[0]
        write(screen_floor_entries(inst, Path(a.screen_floors[1])), f'bcn_screen_floors_{inst}')
        return
    write(batch_exp1(), 'exp1_sf')
    write(batch_bcn('bcnmixed20g'), 'exp2_bcn20')
    for inst in ('bcnmixed40g', 'bcnmixed80g'):
        if screened(inst):
            write(batch_bcn(inst), BCN[inst][0])
        else:
            print(f'{BCN[inst][0]}: skipped, instance_{inst}.json has no screened d_init yet')
    write(batch_dur(build_duration_instances()), 'exp2_dur')


if __name__ == '__main__':
    main()
