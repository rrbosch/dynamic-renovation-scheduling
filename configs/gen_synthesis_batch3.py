"""syn3 — Option A of the synthesis paper (decomposition of the value of adaptability) and the memetic
algorithm (MA) against GA and CD (Robbert, 2026-10-20; paper folder analysis/optionA_framework.md, D26/D27).

Ten 20-asset instances (Gamma and Markov x CV 0.5/0.3/0.2/0.1/0.05), 16 shared-CRN episodes (eval seed 42),
the syn2 rules (analytical fitness, gated F2 pricing with audit, 10-min time stall, proportional shares,
24 h t=0 pool + 24 h re-opt pool per episode).

--network barcelona (DEFAULT since D27, ladder instances/synthesis/instance_syn_bcn20_*): nothing from syn1/syn2
is reusable (those are Anaheim), so syn3 carries the full Option A set:
  syn3_init  (3 tasks): GA t=0 x10 (+ seeds 43/44 on the 3 replicate instances), MA t=0 x10 (+ replicates),
             CD t=0 (init_method 'cd') x10.
  syn3       PI-DP (DP+BCD clairvoyant) and PI-MA (memetic clairvoyant, logs LB0) x10 — no dependency.
  syn3_dep   S (frozen GA plan, 50 eps), GA1, GAE, CD1, CDE, MA1, MAE (from the GA t=0 snapshot), SMA, SCD
             (frozen MA / CD plans, 50 eps), CD1 from the MA snapshot on the 3 replicate instances.
--network anaheim (the 2026-10-20 build, ladder syn_ana20_*): reuses syn2 (S, GA/CD arms, GA snapshots) and the
syn1 floors; syn3_init = MA + CD t=0 solves, syn3 = MA1, MAE, PI-MA, syn3_dep = SMA, SCD, CD1fromMA.

SO bounds: experiments/so_bound.py (certified travel floor), computed with --so into results/syn3_so/.
Memetic parameters (Sudholt's handbook chapter): frequency tau = MEMETIC_EVERY generations, depth = cd_sweeps
(10 = descend to convergence), targets = the 3 best distinct not-yet-descended plans; phases only when the
pricing gate is open. tau = 100 from the Anaheim calibration of 2026-10-20 (EXPERIMENTS.md); 50 on Barcelona.

Barcelona budgets (Robbert, 2026-10-20: "increase the total compute budget, max on Snellius is 5 days"): a Barcelona
TAP solve is ~16x an Anaheim one (a GA generation ~15 min, a descent sweep ~10 min, three constructive seeds ~1.5 h on
a cold cache), so the per-episode budget is 60 h t=0 + 60 h re-optimisation = 120 h, matching the RL experiments'
120 h (Robbert, 2026-10-21). The PI solvers get 117 h per episode (120 h requested; 117 h + the 3 h margin is the
120 h walltime cap). The time stall is 60 min (10 min would end a t=0 solve after one non-improving 15-min
generation). Memetic frequency tau = 50 (Robbert 2026-10-21: generations should speed up as the cache fills).
Walltime = solver budget + 3 h (overrun of the last generation / descent asset, episode simulation, bounds,
snapshot writing); SLURM bills the time used, not the cap. Anaheim keeps 24 h + 24 h, a 10-min stall, tau = 100.

Run:      python configs/gen_synthesis_batch3.py [--network barcelona] [--episodes 16] [--budget-hours 120]
                 [--pi-episode-hours 117] [--stall-minutes 60] [--tau 50] [--so]   (Barcelona defaults: 120 / 117 / 60 / 50)
Dispatch: printed at the end.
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
from gen_synthesis_batch import (NETWORKS, REPLICATE_SEEDS, STATIC_EPISODES,  # noqa: E402
                                 _eval_base, _verify, instances)
from gen_synthesis_batch2 import LADDER, arms as syn2_arms, init_path as syn2_init_path  # noqa: E402

NS = 'syn3'
# 2026-10-21 (Robbert, RL session): every syn3 run uses the Algorithm B TAP (env/tap_algb.py, commit
# 15d6956: warm-started bushes, 10x faster per solve at gap 1e-2 and 27x at 1e-3 on Barcelona, same
# equilibrium); the shared _eval_base keeps 'fast' so syn1/syn2 stay as dispatched.
TAP_BACKEND = 'algb'
MEMETIC_TOP = 3
MAX_WALL_H = 120            # Snellius maximum walltime (5 days)
# per-network defaults: (total budget h per episode, PI h per episode, stall min, tau)
DEFAULTS = {'anaheim': (48.0, 6.0, 10.0, 100),       # tau calibrated 2026-10-20 (EXPERIMENTS.md)
            'barcelona': (120.0, 117.0, 60.0, 50)}   # D27: 60 h + 60 h (= the RL setup's 120 h); PI 117 h (+3 h = the
                                                     # 120 h walltime cap); 60-min stall; tau 50 (Robbert 2026-10-21)
REPLICATE_KINDS = ('gamma_cv50', 'gamma_cv10', 'markov_cv30')   # same three rungs as syn1/syn2


def snap(inst: str, kind: str, t0_hours: float = 24.0) -> str:
    return f'results/{NS}_init/{inst.replace("syn_", "")}_{kind}_init{t0_hours:g}h.pkl'


def memetic(scope: str, tau: int) -> dict:
    return {'memetic': True, 'memetic_scope': scope, 'memetic_every': int(tau), 'memetic_top': MEMETIC_TOP}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--network', choices=sorted(NETWORKS), default='barcelona')
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--budget-hours', type=float, default=None, help='per-episode total (default per network)')
    ap.add_argument('--stall-minutes', type=float, default=None)
    ap.add_argument('--pi-episode-hours', type=float, default=None)
    ap.add_argument('--tau', type=int, default=None)
    ap.add_argument('--so', action='store_true', help='also compute the SO travel floors (results/syn3_so)')
    a = ap.parse_args(argv)
    net = a.network
    full = net != 'anaheim'
    d_budget, d_pi, d_stall, d_tau = DEFAULTS[net]
    a.budget_hours = a.budget_hours or d_budget
    a.stall_minutes = a.stall_minutes or d_stall
    a.tau = a.tau or d_tau
    pi_hours = a.pi_episode_hours or d_pi
    _verify(net)
    ladder = json.loads(LADDER.read_text(encoding='utf8'))
    budget_s = int(round(a.budget_hours * 3600))
    stall_s = float(a.stall_minutes * 60.0)
    reg, dep, solves, so_configs = [], [], [], []

    def write(name, cfg, registry, block):
        cfg['tap_backend'] = TAP_BACKEND
        (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf8')
        registry.append({'config': f'configs/{name}.json', 'run_name': None, 'seed': None, 'block': block})
        return f'configs/{name}.json'

    def emit(inst, arm, extra, registry, block, n_ep):
        short = inst.replace('syn_', '')
        cfg = _eval_base(inst, n_ep, net)
        cfg['agent'] = {'agent_type': 'ga', 'extra': extra}
        cfg['run_name'] = f'{NS}/{short}_{arm}'
        return write(f'{NS}_{short}_{arm}', cfg, registry, block)

    for inst in instances(net):
        short = inst.replace('syn_', '')
        replicate = any(short.endswith(k) for k in REPLICATE_KINDS)
        base = dict(syn2_arms(inst, ladder, budget_s, stall_s))          # the syn2 arm extras
        ga_snap = snap(inst, 'ga', a.budget_hours / 2) if full else syn2_init_path(inst)

        # --- GA t=0 snapshot + the arms that start from it ---
        if full:
            s_path = emit(inst, 'S', {**base['S'], 'init_plan_path': ga_snap}, dep, 'S', STATIC_EPISODES)
            for arm in ('GA1', 'GAE', 'CD1', 'CDE'):
                path = emit(inst, arm, {**base[arm], 'init_plan_path': ga_snap}, dep, arm.rstrip('1E'), a.episodes)
                if arm == 'GA1':
                    solves.append({'config': path})
                    if replicate:
                        solves += [{'config': path, 'seed': s} for s in REPLICATE_SEEDS]
            so_configs.append(s_path)
        for arm, src in (('MA1', 'GA1'), ('MAE', 'GAE')):
            emit(inst, arm, {**base[src], **memetic('reopt', a.tau), 'init_plan_path': ga_snap},
                 dep if full else reg, 'MA', a.episodes)

        # --- MA and CD t=0 plans (frozen), their configs drive the init solves ---
        sma = {**base['S'], **memetic('all', a.tau), 'init_plan_path': snap(inst, 'ma', a.budget_hours / 2)}
        scd = {**base['S'], 'init_method': 'cd', 'init_plan_path': snap(inst, 'cd', a.budget_hours / 2)}
        for arm, extra in (('SMA', sma), ('SCD', scd)):
            path = emit(inst, arm, extra, dep, 'S', STATIC_EPISODES)
            solves.append({'config': path})
            if arm == 'SMA' and replicate:
                solves += [{'config': path, 'seed': s} for s in REPLICATE_SEEDS]
        if replicate:
            emit(inst, 'CD1fromMA', {**base['CD1'], **memetic('all', a.tau), 'init_plan_path': snap(inst, 'ma', a.budget_hours / 2)},
                 dep, 'CD', a.episodes)

        # --- perfect information: memetic clairvoyant (+ DP/BCD on Barcelona) ---
        pi = {k: v for k, v in base['S'].items() if k not in ('init_plan_path', 'init_frac', 'budget_alloc',
                                                               'reopt_method', 'reopt_policy', 'reopt_every')}
        pi.update({'mode': 'clairvoyant', 'total_budget_s': int(round(pi_hours * 3600)),
                   'report_bounds': True, **memetic('all', a.tau)})
        emit(inst, 'PI-MA', pi, reg, 'PI', a.episodes)
        if full:
            cfg = _eval_base(inst, a.episodes, net)
            cfg['agent'] = {'agent_type': 'clairvoyant',
                            'extra': {'use_dp': True, 'time_budget_s': int(round(pi_hours * 3600))}}
            cfg['run_name'] = f'{NS}/{short}_PI-DP'
            write(f'{NS}_{short}_PI-DP', cfg, reg, 'PI')
        if not full:
            so_configs.append(f'configs/{NS}_{short}_MA1.json')

    n_tasks = 3 if len(solves) > 32 else 2
    per = -(-len(solves) // n_tasks)
    tasks = [{'solves': solves[i * per:(i + 1) * per], 'procs': 16} for i in range(n_tasks)]
    regs = ROOT / 'hpc' / 'registries'
    (regs / f'{NS}.json').write_text(json.dumps(reg, indent=1) + '\n', encoding='utf8')
    (regs / f'{NS}_dep.json').write_text(json.dumps(dep, indent=1) + '\n', encoding='utf8')
    (regs / f'{NS}_init.json').write_text(json.dumps(tasks, indent=1) + '\n', encoding='utf8')
    if a.so:
        from experiments.so_bound import main as so_main
        so_main(so_configs + ['--out', f'results/{NS}_so'])

    # walltime = solver budget + 3 h margin; SLURM bills the time used, not the cap
    import math
    if pi_hours + 3 > MAX_WALL_H:
        raise SystemExit(f'PI budget {pi_hours} h + 3 h margin exceeds the {MAX_WALL_H} h walltime cap')
    wall_arm = min(MAX_WALL_H, math.ceil(a.budget_hours / 2 + 3))
    wall_pi = min(MAX_WALL_H, math.ceil(pi_hours + 3))
    wall_init = min(MAX_WALL_H, math.ceil(a.budget_hours / 2 + 3))
    wall_reg = wall_pi if full else wall_arm
    print(f'{NS} [{net}]: {len(reg)} runs; {NS}_dep: {len(dep)} runs; init: {len(solves)} solves in {n_tasks} tasks; '
          f'budget {a.budget_hours / 2:g} h t=0 + {a.budget_hours / 2:g} h re-opt, PI {pi_hours:g} h/episode, '
          f'stall {a.stall_minutes:g} min, tau {a.tau}, top {MEMETIC_TOP}')
    print('dispatch (from ~/Code_v2):')
    print(f'  INIT=$(sbatch --parsable --time={wall_init}:00:00 --job-name=rl_{NS}_init --array=0-{n_tasks - 1} '
          f'hpc/submit_ga_init.sh hpc/registries/{NS}_init.json)')
    print(f'  sbatch --time={wall_reg}:00:00 --job-name=rl_{NS} --array=0-{len(reg) - 1} '
          f'hpc/submit_array.sh hpc/registries/{NS}.json')
    print(f'  sbatch --dependency=afterok:${{INIT}} --time={wall_arm}:00:00 --job-name=rl_{NS}_dep '
          f'--array=0-{len(dep) - 1} hpc/submit_array.sh hpc/registries/{NS}_dep.json')


if __name__ == '__main__':
    main()
