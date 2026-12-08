"""syn7 — Gamma only (D32): extreme renovation-duration noise, the trafficless arm, the new stall rule.

Robbert, 2026-11-02:
  * Markov out of the picture (D32); everything here is the Gamma family.
  * duration CV 0.80 and 1.60 (`*_dur80`, `*_dur160`; configs/gen_synthesis_duration_ladder.py --levels 80 160)
    because dur10-dur40 (syn5) barely moved PI and the bound;
  * a trafficless arm on every Gamma instance (dur0 = syn3's instance, dur10-dur160): CD1 with the null TAP,
    so travel is 0 in the planner AND in the realized cost. Without travel the assets decouple; CD1-TL is the
    OLFC of that separable problem (an upper bound on its optimum); the per-asset closed-loop DP value
    (analysis/scripts/trafficless_bound.py, local) is the lower side and the bound on C*;
  * GA stall = "over an hour AND >= 2 generations" (`stall_min_generations=2`, agents/ga/config.py) for every
    new t=0 solve. syn5's random-duration t=0 solves stopped after 3-7 generations on four Gamma cells
    (cv50 dur10/dur20/dur40, cv30 dur20: one generation outlasted the 60-min stall) — those are re-solved here
    under the new rule (`--resolve`), with their S and MA1 as syn7 runs (the syn5 runs stay as they are).

Every config is the syn3 config of the lifespan rung (via syn5's derivation) with instance, run name and
snapshot paths changed: 60 h t=0 + 60 h re-optimisation per episode, stall 60 min, tau 50, algb (D27).

  syn7_init  GA t=0 solves: dur80 + dur160 (10) + the 4 re-solves -> results/syn7_init/<inst>_ga_init60h.pkl
  syn7_dep   S (frozen GA plan, 50 eps) + MA1 (16 eps) from those snapshots — afterok syn7_init
  syn7       PI-DP on dur80 + dur160 (10) + IR (travel, lambda 1) on dur0, dur40, dur80, dur160 (20) — no dependency.
             IR uses the multi-start inner solve (agents/clairvoyant.py, 2026-11-03): penalised BCD also from the
             plain PI plan and every start, so the dur0 (syn4ir) and dur40 (syn5) IR cells are re-run with it.
  syn6_tune  folded into this bundle (Robbert 2026-11-03): configs/gen_synthesis_batch6.py --stage tune, Gamma only
  syn7_tl    CD1-TL on all 30 Gamma instances (dur0 ... dur160) — no dependency (CD t=0 in-episode)

Run:      python configs/gen_synthesis_batch7.py        (removes the previous configs/syn7_*.json first)
Dispatch: printed at the end.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NS = 'syn7'
TAGS = ('cv50', 'cv30', 'cv20', 'cv10', 'cv05')
NEW_LEVELS = (80, 160)
TL_LEVELS = (0, 10, 20, 40, 80, 160)
RESOLVE = (('cv50', 10), ('cv50', 20), ('cv50', 40), ('cv30', 20))    # syn5 gamma t=0 solves stalled at the seeds
DEP_ARMS = ('S', 'MA1')
INIT_ARM = 'GA1'
IR_LEVELS = (0, 40, 80, 160)          # dur0/dur40: re-runs of syn4ir/syn5 IR with the multi-start inner solve
IR_BUDGET_S = 100 * 3600               # ~4-5 BCD runs per episode (was 1); syn4ir: 3-8 h per single-start job
STALL_MIN_GENERATIONS = 2


def derive(tag: str, lvl: int, arm_src: str, arm_name: str) -> dict:
    """syn3 config of rung `tag`, moved to duration level `lvl` (0 = the syn3 instance) under NS."""
    short = f'bcn20_gamma_{tag}'
    cfg = json.loads((HERE / f'syn3_{short}_{arm_src}.json').read_text(encoding='utf8'))
    dshort = short if lvl == 0 else f'{short}_dur{lvl:02d}'
    inst = ROOT / 'instances' / 'synthesis' / f'instance_syn_{dshort}.json'
    if not inst.exists():
        raise SystemExit(f'missing {inst.name}: run configs/gen_synthesis_duration_ladder.py --levels 80 160 first')
    cfg['instance'] = f'instances/synthesis/instance_syn_{dshort}.json'
    cfg['run_name'] = f'{NS}/{dshort}_{arm_name}'
    ex = cfg['agent'].get('extra', {})
    if 'init_plan_path' in ex:
        ex['init_plan_path'] = ex['init_plan_path'].replace(f'results/syn3_init/{short}_',
                                                            f'results/{NS}_init/{dshort}_')
    if cfg['agent'].get('agent_type') == 'ga':
        ex['stall_min_generations'] = STALL_MIN_GENERATIONS
    return cfg


def trafficless(tag: str, lvl: int) -> dict:
    """CD1 with the null TAP: CD t=0 plan from the analytical seeds, descent every epoch, travel 0 throughout."""
    cfg = derive(tag, lvl, 'CD1', 'CD1-TL')
    cfg['tap_backend'] = 'null'
    ex = cfg['agent']['extra']
    ex.pop('init_plan_path', None)
    ex.update({'init_method': 'cd', 'seed_lookup': 'exact', 'cd_lookup': 'exact'})
    return cfg


def resume_registries() -> dict[str, list]:
    """syn5 runs whose eval_episodes.csv (local copy of the Snellius results) has fewer episodes than the
    config asks for -> hpc/registries/syn5_resume.json (Gamma) and syn5_resume_markov.json (kept for D32's
    'might bring them back'). Dispatched with hpc/submit_resume.sh (runs exactly the missing episode ids)."""
    import csv
    out = {'gamma': [], 'markov': []}
    for cp in sorted(HERE.glob('syn5_bcn20_*.json')):
        cfg = json.loads(cp.read_text(encoding='utf8'))
        n = int(cfg['training'].get('final_eval_episodes', 50))
        p = ROOT / 'results' / cfg['run_name'] / 'eval_episodes.csv'
        if not p.exists():
            continue
        with open(p, newline='') as f:
            have = {int(r['episode']) for r in csv.DictReader(f)}
        if len(have & set(range(n))) < n:
            fam = 'markov' if '_markov_' in cp.name else 'gamma'
            out[fam].append({'config': f'configs/{cp.name}', 'missing': sorted(set(range(n)) - have)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--no-resolve', action='store_true', help='skip the 4 syn5 re-solves')
    a = ap.parse_args(argv)
    for old in HERE.glob(f'{NS}_*.json'):
        old.unlink()
    reg, ir_reg, dep, tl, solves = [], [], [], [], []

    def write(cfg, registry, block):
        name = cfg['run_name'].replace('/', '_')
        (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf8')
        if registry is not None:
            registry.append({'config': f'configs/{name}.json', 'run_name': None, 'seed': None, 'block': block})
        return f'configs/{name}.json'

    cells = [(tag, lvl) for lvl in NEW_LEVELS for tag in TAGS]
    cells += [] if a.no_resolve else list(RESOLVE)
    for tag, lvl in cells:
        solves.append({'config': write(derive(tag, lvl, INIT_ARM, INIT_ARM), None, 'init')})
        for arm in DEP_ARMS:
            write(derive(tag, lvl, arm, arm), dep, arm.rstrip('1'))
    for lvl in NEW_LEVELS:
        for tag in TAGS:
            write(derive(tag, lvl, 'PI-DP', 'PI-DP'), reg, 'PI')
    for lvl in IR_LEVELS:
        for tag in TAGS:
            ir = derive(tag, lvl, 'PI-DP', 'IR-travel-l100')
            ir['agent']['extra'].update({'time_budget_s': IR_BUDGET_S, 'ir_penalty': 'travel', 'ir_lambda': 1.0})
            write(ir, ir_reg, 'IR')
    for lvl in TL_LEVELS:
        for tag in TAGS:
            write(trafficless(tag, lvl), tl, 'TL')
    reg += ir_reg                         # PI-DP first, then IR (two walltimes)
    if len(solves) > 16:
        raise SystemExit('more than 16 t=0 solves: split the init bundle')
    tasks = [{'solves': solves, 'procs': 16}]
    regs = ROOT / 'hpc' / 'registries'
    for suffix, obj in (('', reg), ('_dep', dep), ('_init', tasks), ('_tl', tl)):
        (regs / f'{NS}{suffix}.json').write_text(json.dumps(obj, indent=1) + '\n', encoding='utf8')
    res = resume_registries()
    for fam, suffix in (('gamma', ''), ('markov', '_markov')):
        (regs / f'syn5_resume{suffix}.json').write_text(json.dumps(res[fam], indent=1) + '\n', encoding='utf8')
        print(f'syn5_resume{suffix}: {len(res[fam])} incomplete runs, '
              f'{sum(len(r["missing"]) for r in res[fam])} missing episodes')
    n_pi = sum(1 for r in reg if r['block'] == 'PI')
    print(f'{NS}_init: {len(solves)} solves in 1 task; {NS}_dep: {len(dep)} runs; {NS}: {len(reg)} runs '
          f'(PI-DP + IR); {NS}_tl: {len(tl)} runs')
    print('Dispatch:')
    print(f'  INIT=$(sbatch --parsable --time=63:00:00 --job-name=rl_{NS}_init --array=0 '
          f'hpc/submit_ga_init.sh hpc/registries/{NS}_init.json)')
    print(f'  sbatch --dependency=afterok:${{INIT}} --time=110:00:00 --job-name=rl_{NS}_dep '
          f'--array=0-{len(dep) - 1} hpc/submit_array.sh hpc/registries/{NS}_dep.json')
    print(f'  sbatch --time=120:00:00 --job-name=rl_{NS} --array=0-{n_pi - 1} hpc/submit_array.sh '
          f'hpc/registries/{NS}.json     # PI-DP')
    print(f'  sbatch --time=120:00:00 --job-name=rl_{NS}_ir --array={n_pi}-{len(reg) - 1} hpc/submit_array.sh '
          f'hpc/registries/{NS}.json     # IR')
    print(f'  sbatch --time=24:00:00 --job-name=rl_{NS}_tl --array=0-{len(tl) - 1} hpc/submit_array.sh '
          f'hpc/registries/{NS}_tl.json')
    print(f'  sbatch --time=90:00:00 --job-name=rl_syn5_resume --array=0-{len(res["gamma"]) - 1} '
          f'hpc/submit_resume.sh hpc/registries/syn5_resume.json')


if __name__ == '__main__':
    main()
