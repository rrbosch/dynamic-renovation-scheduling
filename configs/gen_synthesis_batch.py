"""syn1 — first synthesis-paper batch on the ana20 lifespan-CV ladders (D19-D23).

Ten instances: instances/synthesis/instance_syn_ana20_{gamma|markov}_cv{50,30,20,10,05}.json
(copies of the decision-#15/#16 exp3 ana20 base, only the degradation block differs).
All runs evaluate on the same shared-CRN episodes (eval_seed 42, episode k identical
across arms), so every comparison is paired.

GA belief planner (agents/ga, mode 'analytical'), 17 arms per instance, 48 h planning budget
per episode (D20; `total_budget_s`, wall-clock):
    S            static: one plan at t = 0 with the whole budget, never re-optimized
    P{k}_{eq|pr} periodic re-optimization every k in {1,2,5,10,20} epochs, 50/50 split,
                 per-round budget equal or proportional to the remaining horizon
    E{n}_{eq|pr} event trigger (D21/D22): a free asset at condition >= theta crosses a 1/K
                 band; theta = (K - n)/K - 1e-6 for the top n in {1,2,3} bands, lead 0, 50/50
Shared t=0 solve (2026-09-29, agents/ga/init_snapshot.py): the t=0 problem is the same in
every episode AND in every re-optimizing arm of an instance (same root, same belief, same
24 h init pool), so it is solved once per instance and loaded by every episode; S gets its
own 48 h solve. Per-episode budgets are unchanged (24 h t=0 plan + 24 h re-opt pool for P/E,
48 h plan for S); the duplicated t=0 work and the GA's t=0 run-to-run noise disappear.

Registries (results under results/syn1*/; snapshots under results/syn1_init/):
  syn1_init    (bundle for hpc/submit_ga_init.sh) task 0: the ten 48 h solves (S) + replicate
               solves; task 1: the ten 24 h solves (P/E) + replicates. Replicates (agent seeds
               43/44 on three instances) measure the GA's own t=0 variance; unused by the arms.
  syn1_static  S x 10, 50 episodes (plan execution only — cheap). Depends on init task 0.
  syn1_ga      P/E x 10 = 160 runs, `--episodes` per run (one wave = 16). Depends on task 1.
               Sample size is sequential: episodes already in a run's eval_episodes.csv are
               skipped on a re-run (Trainer.evaluate resume), so raising --episodes and
               re-dispatching adds episodes only.
  syn1_floors  perfect-information floors: PLBE-GA clairvoyant and DP/BCD, 50 episodes, 27 h each.
  syn1_ppo     PPO (protocol v2 arm(s) from the RL paper; default HT_PT_TS_T) x 5 seeds.

Refuses to run on a checkout without the decision-#15 cost model (EnvConfig.risk_rate) or on
instances without the per-asset risk base.

Run:      python configs/gen_synthesis_batch.py [--episodes 16] [--budget-hours 48]
                 [--ppo-arms HT_PT_TS_T] [--ppo-budget-hours 110]
Dispatch: printed at the end (the init job's id feeds the evaluation arrays' dependencies).
Process:  python experiments/process_results.py --namespace syn1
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

NS = 'syn1'
CV_TAGS = ('cv50', 'cv30', 'cv20', 'cv10', 'cv05')
FAMILIES = ('gamma', 'markov')
PERIODS = (1, 2, 5, 10, 20)
EVENT_TOPS = (1, 2, 3)
THETA_EPS = 1e-6
ALLOCS = (('eq', 'equal'), ('pr', 'proportional'))
PPO_SEEDS = (42, 43, 44, 45, 46)
REPLICATE_INSTANCES = ('syn_ana20_gamma_cv50', 'syn_ana20_gamma_cv10', 'syn_ana20_markov_cv30')
REPLICATE_SEEDS = (43, 44)
STATIC_EPISODES = 50
LADDER = ROOT / 'configs' / 'synthesis_event_ladder.json'

# the PLBE settings of the exp4 floor GA (configs/gen_exp_clairvoyant.py::_arm_ga)
GA_COMMON = {
    'budget_mode': 'wallclock',
    'stall_generations': 300,
    'pop_size': 32,
    'search_fidelity': 'exact',
    'search_tap_rel_gap': 0.01,
    'surrogate_quantile': 0.2,
    'surrogate_min_train': 500,
    'surrogate_retrain_interval': 1000,
    'n_constructive_seeds': 3,
    'seed_lookup': 'f1',
    'dp_n_grid': 64,
    'dp_nf_max': 12,
    'adaptive_operators': True,
    'attribution_bias': True,
    'min_round_budget_s': 1.0,
    'report_bounds': False,
}


NETWORKS = {'anaheim': 'ana20', 'barcelona': 'bcn20'}     # network -> ladder tag (D27: barcelona)


def instances(net: str = 'anaheim') -> list[str]:
    tag = NETWORKS[net]
    return [f'syn_{tag}_{fam}_{cv}' for cv in CV_TAGS for fam in FAMILIES]


def _verify(net: str = 'anaheim') -> None:
    from env.mdp import EnvConfig
    if not hasattr(EnvConfig, 'risk_rate'):
        raise SystemExit('this checkout lacks the decision-#15 cost model (EnvConfig.risk_rate): '
                         'merge exp3b-ts-fixes first')
    if net == 'barcelona':
        import env.network as _n
        if not hasattr(_n, 'load_barcelona'):
            raise SystemExit('this checkout lacks the Barcelona loader (env/network.py load_barcelona): '
                             'merge exp3b-ts-fixes (>= 3af1141) first')
    for inst in instances(net):
        p = ROOT / 'instances' / 'synthesis' / f'instance_{inst}.json'
        d = json.loads(p.read_text(encoding='utf8'))
        cs = (d.get('comments') or {}).get('candidate_set') or {}
        d23 = cs.get('n_freeway_bridges') == 14 if net == 'anaheim' else d.get('network') == 'barcelona'
        if d.get('risk_base_per_asset') is None or not d23 \
                or float(d.get('traffic_cost_factor', 1)) != 10.0:
            raise SystemExit(f'{p.name}: not a D23/D27 instance — rerun configs/gen_synthesis_instances.py')


def _eval_base(inst: str, n_episodes: int, net: str = 'anaheim') -> dict:
    return {
        'network': net,
        'tap_backend': 'fast',
        'seed': 42,
        'instance': f'instances/synthesis/instance_{inst}.json',
        # experiments/run.py's final evaluation reads final_eval_episodes (default 50),
        # not n_eval_episodes: both are set so one run is exactly n_episodes episodes
        'training': {'n_episodes': 1, 'n_eval_episodes': n_episodes,
                     'final_eval_episodes': n_episodes, 'n_workers': 16, 'eval_seed': 42},
    }


def init_path(inst: str, init_hours: float) -> str:
    return f'results/{NS}_init/{inst.replace("syn_", "")}_init{init_hours:g}h.pkl'


def ga_arms(inst: str, ladder: dict, budget_s: int) -> list[tuple[str, dict]]:
    """(arm, agent.extra) for the 17 GA-belief arms of one instance."""
    base = {'mode': 'analytical', 'total_budget_s': budget_s, **GA_COMMON}
    full_h, half_h = budget_s / 3600, budget_s / 7200
    arms = [('S', {**base, 'reopt_policy': 'periodic', 'reopt_every': 100_000,
                   'init_frac': 1.0, 'budget_alloc': 'equal',
                   'init_plan_path': init_path(inst, full_h)})]
    shared = {'init_frac': 0.5, 'init_plan_path': init_path(inst, half_h)}
    for k in PERIODS:
        for tag, alloc in ALLOCS:
            arms.append((f'P{k}_{tag}', {**base, 'reopt_policy': 'periodic', 'reopt_every': k,
                                         'budget_alloc': alloc, **shared}))
    rungs = {r['n_top']: r for r in ladder['instances'][f'instance_{inst}']['rungs']}
    for n in EVENT_TOPS:
        r = rungs[n]
        # D21: theta_n = (K - n)/K - eps, band = 1/K, from the Markov twin's K. Derived here,
        # not copied, so a rounded theta can never land above its grid state.
        K = int(r['K'])
        theta, band = (K - n) / K - THETA_EPS, 1.0 / K
        if abs(theta - r['theta']) > 1e-4 or abs(band - r['band']) > 1e-4:
            raise SystemExit(f'{inst} rung {n}: ladder JSON theta/band disagree with K={K}')
        for tag, alloc in ALLOCS:
            arms.append((f'E{n}_{tag}', {**base, 'reopt_policy': 'event', 'reopt_every': 1,
                                         'reopt_event_threshold': theta,
                                         'reopt_event_band': band,
                                         'reopt_event_lead': 0,
                                         'budget_alloc': alloc, **shared}))
    return arms


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--episodes', type=int, default=16,
                    help='episodes per P/E run (16 = one wave on 16 cores); raise and '
                         're-dispatch to add episodes (completed ones are skipped)')
    ap.add_argument('--budget-hours', type=float, default=48.0,
                    help='GA planning budget per episode (D20: 48 h)')
    ap.add_argument('--floor-episode-hours', type=float, default=27.0)
    ap.add_argument('--ppo-arms', nargs='*', default=['HT_PT_TS_T'])
    ap.add_argument('--ppo-budget-hours', type=float, default=110.0)
    a = ap.parse_args(argv)
    _verify()
    ladder = json.loads(LADDER.read_text(encoding='utf8'))
    budget_s = int(round(a.budget_hours * 3600))
    waves = -(-a.episodes // 16)
    reopt_h = a.budget_hours / 2
    wall_ga = int(waves * (reopt_h * 1.1 + 1.0) + 2)          # re-opt pool + env steps + slack
    wall_init = int(a.budget_hours * 1.03 + 2)

    def write(name: str, cfg: dict, reg: list, block: str) -> None:
        (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf8')
        reg.append({'config': f'configs/{name}.json', 'run_name': None, 'seed': None,
                    'block': block})

    # --- GA belief: static (S) and re-optimizing (P/E) arms ---
    reg_static, reg_ga, init_reps = [], [], {}
    for inst in instances():
        short = inst.replace('syn_', '')
        for arm, extra in ga_arms(inst, ladder, budget_s):
            n_ep = STATIC_EPISODES if arm == 'S' else a.episodes
            cfg = _eval_base(inst, n_ep)
            cfg['agent'] = {'agent_type': 'ga', 'extra': extra}
            cfg['run_name'] = f'{NS}/{short}_{arm}'
            name = f'{NS}_{short}_{arm}'
            write(name, cfg, reg_static if arm == 'S' else reg_ga, arm.split('_')[0])
            # one representative config per snapshot (all arms sharing it are identical at t=0)
            init_reps.setdefault(extra['init_plan_path'], f'configs/{name}.json')

    # --- shared t=0 solves: task 0 = full-budget (S) snapshots, task 1 = half-budget (P/E) ---
    tasks = [{'solves': [], 'procs': 16}, {'solves': [], 'procs': 16}]
    for path, cfgp in init_reps.items():
        task = tasks[0] if path.endswith(f'_init{a.budget_hours:g}h.pkl') else tasks[1]
        task['solves'].append({'config': cfgp})
        if any(f'/{r.replace("syn_", "")}_' in f'/{Path(path).name}' for r in REPLICATE_INSTANCES):
            task['solves'] += [{'config': cfgp, 'seed': s} for s in REPLICATE_SEEDS]
    for t in tasks:
        if len(t['solves']) > 16:
            raise SystemExit(f'init task has {len(t["solves"])} solves > 16 cores')

    # --- perfect-information floors ---
    import gen_exp_clairvoyant as gcl
    gcl.EPISODE_BUDGET_S = int(round(a.floor_episode_hours * 3600))
    reg_fl = []
    for arm, fn, block in (('clairvoyant_ga', gcl._arm_ga, 'GA'), ('clairvoyant', gcl._arm_dp, 'DP')):
        for inst in instances():
            short = inst.replace('syn_', '')
            cfg = fn('exp3_ana20')
            cfg['instance'] = f'instances/synthesis/instance_{inst}.json'
            cfg['run_name'] = f'{NS}_floors/{short}_{arm}'
            write(f'{NS}f_{short}_{arm}', cfg, reg_fl, block)

    # --- PPO ---
    import gen_exp3b_configs as g3b
    from gen_exp4_arteries import ARMS as PPO_ARMS
    builders = dict(PPO_ARMS)
    unknown = [x for x in a.ppo_arms if x not in builders]
    if unknown:
        raise SystemExit(f'unknown PPO arm(s) {unknown}; choose from {sorted(builders)}')
    g3b.BUDGET_S = int(round(a.ppo_budget_hours * 3600))
    reg_ppo = []
    for inst in instances():
        short = inst.replace('syn_', '')
        base_inst = 'exp3_ana20_mk' if '_markov_' in inst else 'exp3_ana20'
        for seed in PPO_SEEDS:
            for arm in a.ppo_arms:
                cfg = builders[arm](base_inst, seed)
                cfg['instance'] = f'instances/synthesis/instance_{inst}.json'
                cfg['training']['time_budget'] = g3b.BUDGET_S
                cfg['training']['posthoc_select_on_validation'] = True
                g3b._check_v2(cfg, arm)
                cfg['run_name'] = f'{NS}_ppo/{short}_{arm}_s{seed}'
                write(f'{NS}p_{short}_{arm}_s{seed}', cfg, reg_ppo, arm)

    regs = ROOT / 'hpc' / 'registries'
    for name, reg in (('init', tasks), ('static', reg_static), ('ga', reg_ga),
                      ('floors', reg_fl), ('ppo', reg_ppo)):
        (regs / f'{NS}_{name}.json').write_text(json.dumps(reg, indent=1) + '\n', encoding='utf8')

    sbu = lambda n, h: n * h * 16 / 1000                                   # noqa: E731
    n_s0, n_s1 = len(tasks[0]['solves']), len(tasks[1]['solves'])
    print(f'syn1_init:   2 tasks (task 0: {n_s0} x {a.budget_hours:g} h solves, task 1: {n_s1} x '
          f'{a.budget_hours / 2:g} h), walltime {wall_init} h, <= {sbu(2, wall_init):.1f}k SBU')
    print(f'syn1_static: {len(reg_static)} runs (S), {STATIC_EPISODES} episodes of plan execution, '
          f'walltime 4 h, <= {sbu(len(reg_static), 4):.1f}k SBU')
    print(f'syn1_ga:     {len(reg_ga)} runs ({len(reg_ga) // 10} P/E arms x 10), {a.episodes} episodes x '
          f'{reopt_h:g} h re-opt pool (+ shared {reopt_h:g} h t=0), walltime {wall_ga} h, '
          f'<= {sbu(len(reg_ga), wall_ga):.0f}k SBU')
    print(f'syn1_floors: {len(reg_fl)} runs (GA 0-9, DP/BCD 10-19), '
          f'{a.floor_episode_hours:.0f} h per episode, <= {sbu(len(reg_fl), 120):.0f}k SBU')
    print(f'syn1_ppo:    {len(reg_ppo)} runs ({"/".join(a.ppo_arms)} x 10 instances x '
          f'{len(PPO_SEEDS)} seeds), {a.ppo_budget_hours:.0f} h budget, '
          f'<= {sbu(len(reg_ppo), 120):.0f}k SBU')
    print('dispatch (from ~/Code_v2):')
    print(f'  INIT=$(sbatch --parsable --time={wall_init}:00:00 --job-name=rl_{NS}_init --array=0-1 '
          f'hpc/submit_ga_init.sh hpc/registries/{NS}_init.json)')
    print(f'  sbatch --dependency=afterok:${{INIT}}_0 --time=04:00:00 --job-name=rl_{NS}_static '
          f'--array=0-{len(reg_static) - 1} hpc/submit_array.sh hpc/registries/{NS}_static.json')
    print(f'  sbatch --dependency=afterok:${{INIT}}_1 --time={wall_ga}:00:00 --job-name=rl_{NS}_ga '
          f'--array=0-{len(reg_ga) - 1} hpc/submit_array.sh hpc/registries/{NS}_ga.json')
    print(f'  WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{NS}_floors.json 0-{len(reg_fl) - 1}')
    print(f'  WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/{NS}_ppo.json 0-{len(reg_ppo) - 1}')


if __name__ == '__main__':
    main()
