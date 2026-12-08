"""syn6 — tuned OLFC objective: the planning discount rho (Robbert, 2026-10-30).

The re-optimised plan's open-loop tail prices the far future as if the plan were never revised, which biases
every round towards hedging now. A cost function approximation (Powell 2019) of the OLFC objective: the planner
discounts with rho * gamma per epoch (GAConfig.plan_discount; rho = 1 is the plain OLFC), realized costs keep the
true gamma. The carrier is CD1 (descent-only rounds every epoch, ~0.8 h per Barcelona episode in syn3). rho acts in
re-optimisation rounds only (plan_discount_scope 'reopt'), so every arm starts from the shared syn3 GA t=0 snapshot
and epoch 0 is identical to syn3's CD1.

Two stages (Robbert: tune on separate episodes, so the reported cost is not tuned on its own episodes):
  --stage tune    the rho grid (rho = 1 included) on TUNE_EPISODES episodes of the independent eval seed 1042,
                  x the 10 bcn20 instances.
  --stage final   per instance the rho with the lowest mean realized tuning cost (read from results/syn6_tune/,
                  written to configs/syn6_rho_choice.json), as arm CDT1 on the 16 shared-CRN episodes (eval seed 42)
                  of syn3 — paired with syn3's CD1. --rho X forces one rho for all instances.

Run:      python configs/gen_synthesis_batch6.py --stage tune [--rhos 1.0 0.99 0.98 0.96 0.93 0.90]
          python configs/gen_synthesis_batch6.py --stage final [--rho 0.96]
Dispatch: printed at the end (needs results/syn3_init/*.pkl on Snellius).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NS = 'syn6'
FAMILIES = ('gamma',)                        # D32 (2026-11-03): Markov out; --families gamma markov brings it back
TAGS = ('cv50', 'cv30', 'cv20', 'cv10', 'cv05')
TUNE_SEED, TUNE_EPISODES = 1042, 8
RHOS = (1.0, 0.99, 0.98, 0.96, 0.93, 0.90)   # effective planning horizon 1/(1 - rho*gamma): 66 ... 9 epochs
WALL_H = 63                                  # as syn3's re-opt arms (60 h pool + 3 h); billed by use


def rho_tag(rho: float) -> str:
    return f"r{int(round(rho * 1000)):04d}"


def tuning_costs(short: str, rhos) -> dict:
    """Mean realized discounted cost per rho on the tuning episodes (missing runs left out)."""
    out = {}
    for rho in rhos:
        run = ROOT / 'results' / f'{NS}_tune' / f'{short}_CD1-{rho_tag(rho)}'
        cfg_path, ep_path = run / 'config.json', run / 'eval_episodes.csv'
        if not ep_path.exists():
            continue
        inst = json.loads((ROOT / json.loads(cfg_path.read_text(encoding='utf8'))['instance'])
                          .read_text(encoding='utf8'))
        gamma = inst['gamma'] ** inst['dt']          # per-epoch discount (the env's), not the annual one
        tot: dict[int, float] = {}
        with open(ep_path, newline='') as f:
            for row in csv.DictReader(f):
                ep = int(row['episode'])
                tot[ep] = tot.get(ep, 0.0) + gamma ** int(row['t']) * float(row['cost'])
        out[rho] = {'mean': sum(tot.values()) / len(tot), 'episodes': len(tot)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('tune', 'final'), required=True)
    ap.add_argument('--rhos', nargs='+', type=float, default=list(RHOS))
    ap.add_argument('--rho', type=float, default=None, help='final: one rho for all instances')
    ap.add_argument('--episodes', type=int, default=16)
    ap.add_argument('--families', nargs='+', default=list(FAMILIES), choices=('gamma', 'markov'))
    a = ap.parse_args(argv)
    ns = f'{NS}_{a.stage}'
    reg, choice = [], {}
    for old in HERE.glob(f'{ns}_bcn20_*.json'):
        old.unlink()
    for fam in a.families:
        for tag in TAGS:
            short = f'bcn20_{fam}_{tag}'
            base = json.loads((HERE / f'syn3_{short}_CD1.json').read_text(encoding='utf8'))
            if a.stage == 'tune':
                seed, n_ep = TUNE_SEED, TUNE_EPISODES
                arms = [(f'CD1-{rho_tag(r)}', r) for r in a.rhos]
            else:
                seed, n_ep = 42, a.episodes
                if a.rho is not None:
                    rho = a.rho
                else:
                    costs = tuning_costs(short, a.rhos)
                    if len(costs) < len(a.rhos):
                        raise SystemExit(f'{short}: tuning results for {len(costs)}/{len(a.rhos)} rhos in '
                                         f'results/{NS}_tune/ - finish the tune stage or pass --rho')
                    rho = min(costs, key=lambda r: costs[r]['mean'])
                    choice[short] = {'rho': rho, 'tuning': {str(r): v for r, v in costs.items()}}
                arms = [('CDT1', rho)]
            for arm, rho in arms:
                cfg = json.loads(json.dumps(base))
                cfg['run_name'] = f'{ns}/{short}_{arm}'
                cfg['training'].update({'n_eval_episodes': n_ep, 'final_eval_episodes': n_ep,
                                        'n_workers': min(16, n_ep), 'eval_seed': seed})
                cfg['agent']['extra'].update({'plan_discount': float(rho), 'plan_discount_scope': 'reopt'})
                name = f'{ns}_{short}_{arm}'
                (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf8')
                reg.append({'config': f'configs/{name}.json', 'run_name': None, 'seed': None, 'block': 'CDT'})
    if choice:
        (HERE / f'{NS}_rho_choice.json').write_text(json.dumps(choice, indent=2) + '\n', encoding='utf8')
        for short, c in choice.items():
            print(f'  {short}: rho* = {c["rho"]:g}')
    regs = ROOT / 'hpc' / 'registries'
    (regs / f'{ns}.json').write_text(json.dumps(reg, indent=1) + '\n', encoding='utf8')
    print(f'{len(reg)} configs -> hpc/registries/{ns}.json')
    print(f'Dispatch: sbatch --time={WALL_H}:00:00 --job-name=rl_{ns} --array=0-{len(reg) - 1} '
          f'hpc/submit_array.sh hpc/registries/{ns}.json')


if __name__ == '__main__':
    main()
