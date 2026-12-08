"""syn5 — the second uncertainty axis of the synthesis paper: random renovation durations (D29).

The 30 duration-ladder instances (configs/gen_synthesis_duration_ladder.py: duration CV 0.10 / 0.20 /
0.40, Wiener progress for both families, mean-preserving) x the core decomposition arms. Every config is
the syn3 config of the same lifespan rung with only the instance, the run name and the snapshot paths
changed, so budgets, stopping rules, MA parameters and the TAP backend are syn3's (D27 items 6-8: 60 h t=0
+ 60 h re-optimisation per episode, stall 60 min, tau 50, algb); the duration-CV-0 level IS syn3 (+ syn4ir).

  syn5_init  GA t=0 solves (the syn3 GA1 config of the rung; writes results/syn5_init/<inst>_ga_init60h.pkl)
  syn5       PI-DP (DP+BCD clairvoyant) and IR (penalised PI, travel, lambda 1; syn4ir) on --pi-levels
             only — no dependency
  syn5_dep   S (frozen GA plan, 50 eps), MA1 (from the GA t=0 snapshot) — afterok syn5_init.
             CD1 dropped 2026-10-27 (MA1 beats it on syn3; Snellius share goes to the RL runs).

Run:      python configs/gen_synthesis_batch5.py [--levels 10 20 40] [--pi-levels 40]
          (removes the previous configs/syn5_*.json first)
Dispatch: printed at the end.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NS = 'syn5'
FAMILIES = ('gamma', 'markov')
TAGS = ('cv50', 'cv30', 'cv20', 'cv10', 'cv05')
LEVELS = (10, 20, 40)
DEP_ARMS = ('S', 'MA1')
INIT_ARM = 'GA1'                          # its config drives the GA t=0 solve (snapshot)
IR_BUDGET_S = 24 * 3600


def derive(short: str, lvl: int, arm_src: str, arm_name: str) -> dict:
    cfg = json.loads((HERE / f'syn3_{short}_{arm_src}.json').read_text(encoding='utf8'))
    dshort = f'{short}_dur{lvl:02d}'
    inst = ROOT / 'instances' / 'synthesis' / f'instance_syn_{dshort}.json'
    if not inst.exists():
        raise SystemExit(f'missing {inst.name}: run configs/gen_synthesis_duration_ladder.py first')
    cfg['instance'] = f'instances/synthesis/instance_syn_{dshort}.json'
    cfg['run_name'] = f'{NS}/{dshort}_{arm_name}'
    ex = cfg['agent'].get('extra', {})
    if 'init_plan_path' in ex:
        ex['init_plan_path'] = ex['init_plan_path'].replace(f'results/syn3_init/{short}_',
                                                            f'results/{NS}_init/{dshort}_')
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--levels', type=int, nargs='*', default=list(LEVELS))
    ap.add_argument('--pi-levels', type=int, nargs='*', default=None,
                    help='duration levels that get PI-DP + IR (default: all --levels)')
    a = ap.parse_args(argv)
    pi_levels = set(a.levels if a.pi_levels is None else a.pi_levels)
    for old in HERE.glob(f'{NS}_*.json'):
        old.unlink()
    reg, ir_reg, dep, solves = [], [], [], []

    def write(cfg, registry, block):
        name = cfg['run_name'].replace('/', '_')
        (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf8')
        if registry is not None:
            registry.append({'config': f'configs/{name}.json', 'run_name': None, 'seed': None,
                             'block': block})
        return f'configs/{name}.json'

    for lvl in a.levels:
        for fam in FAMILIES:
            for tag in TAGS:
                short = f'bcn20_{fam}_{tag}'
                solves.append({'config': write(derive(short, lvl, INIT_ARM, INIT_ARM), None, 'init')})
                for arm in DEP_ARMS:
                    write(derive(short, lvl, arm, arm), dep, arm.rstrip('1'))
                if lvl not in pi_levels:
                    continue
                write(derive(short, lvl, 'PI-DP', 'PI-DP'), reg, 'PI')
                ir = derive(short, lvl, 'PI-DP', 'IR-travel-l100')
                ir['agent']['extra'].update({'time_budget_s': IR_BUDGET_S, 'ir_penalty': 'travel',
                                             'ir_lambda': 1.0})
                write(ir, ir_reg, 'IR')
    reg += ir_reg                         # PI-DP first, then IR (two walltimes)
    n_tasks = 2 if len(solves) <= 32 else 3
    per = -(-len(solves) // n_tasks)
    tasks = [{'solves': solves[i * per:(i + 1) * per], 'procs': 16} for i in range(n_tasks)]
    regs = ROOT / 'hpc' / 'registries'
    (regs / f'{NS}.json').write_text(json.dumps(reg, indent=1) + '\n', encoding='utf8')
    (regs / f'{NS}_dep.json').write_text(json.dumps(dep, indent=1) + '\n', encoding='utf8')
    (regs / f'{NS}_init.json').write_text(json.dumps(tasks, indent=1) + '\n', encoding='utf8')
    print(f'{NS}: {len(reg)} runs (PI-DP + IR); {NS}_dep: {len(dep)} runs; init: {len(solves)} solves '
          f'in {n_tasks} tasks')
    print('Dispatch:')
    print(f'  INIT=$(sbatch --parsable --time=63:00:00 --job-name=rl_{NS}_init --array=0-{n_tasks - 1} '
          f'hpc/submit_ga_init.sh hpc/registries/{NS}_init.json)')
    n_pi = sum(1 for r in reg if r['block'] == 'PI')
    print(f'  sbatch --time=120:00:00 --job-name=rl_{NS} --array=0-{n_pi - 1} hpc/submit_array.sh '
          f'hpc/registries/{NS}.json     # PI-DP')
    print(f'  sbatch --time=30:00:00 --job-name=rl_{NS}_ir --array={n_pi}-{len(reg) - 1} hpc/submit_array.sh '
          f'hpc/registries/{NS}.json     # IR')
    print(f'  sbatch --dependency=afterok:${{INIT}} --time=63:00:00 --job-name=rl_{NS}_dep '
          f'--array=0-{len(dep) - 1} hpc/submit_array.sh hpc/registries/{NS}_dep.json')


if __name__ == '__main__':
    main()
