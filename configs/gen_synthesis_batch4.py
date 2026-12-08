"""syn4ir — information-relaxation dual bound for the synthesis paper's decomposition (Option A, D26 item 6).

The penalised perfect-information problem (Brown, Smith & Sun 2010) per episode: PI-DP (per-asset DP + BCD,
agents/clairvoyant.py) with the separable value-function penalty of agents/ga/info_relax.py. Each run is a
copy of the syn3 PI-DP config with agent.extra.ir_penalty / ir_lambda; agent_metrics.csv logs ir_inner (the
episode's term of the bound), ir_penalty and the unpenalised cost of the chosen plan (clairvoyant_cost).

Two stages:
  --stage pilot   lambda selection on 4 episodes of an INDEPENDENT eval seed (1042), so the reported bound is not
                  tuned on its own episodes; kinds x lambdas x the 10 bcn20 instances.
  --stage final   the chosen (kind, lambda) per run on the 16 shared-CRN episodes (eval seed 42) of syn3.

Budget: plain PI-DP converged in ~2.5 h per episode on Barcelona (syn3); the penalised solve is the same size.
time_budget_s 24 h per episode, walltime 30 h.

Run:      python configs/gen_synthesis_batch4.py --stage pilot [--kinds netfree travel] [--lams 0.25 0.5 0.75 1.0]
          python configs/gen_synthesis_batch4.py --stage final --kinds travel --lams 1.0
Dispatch: printed at the end.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NS = 'syn4ir'
FAMILIES = ('gamma', 'markov')
TAGS = ('cv50', 'cv30', 'cv20', 'cv10', 'cv05')
PILOT_SEED, PILOT_EPISODES = 1042, 4
BUDGET_H, WALL_H = 24.0, 30


def lam_tag(lam: float) -> str:
    return f"l{int(round(lam * 100)):03d}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('pilot', 'final'), required=True)
    ap.add_argument('--kinds', nargs='+', default=['netfree', 'travel'])
    ap.add_argument('--lams', nargs='+', type=float, default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument('--episodes', type=int, default=16)
    a = ap.parse_args(argv)
    seed, n_ep = (PILOT_SEED, PILOT_EPISODES) if a.stage == 'pilot' else (42, a.episodes)
    ns = f'{NS}_{a.stage}'
    reg = []
    for fam in FAMILIES:
        for tag in TAGS:
            short = f'bcn20_{fam}_{tag}'
            base = json.loads((HERE / f'syn3_{short}_PI-DP.json').read_text(encoding='utf8'))
            arms = [('PI-DP', None, None)] if a.stage == 'pilot' else []   # plain PI on the pilot seed too
            arms += [(f'IR-{k}-{lam_tag(l)}', k, l) for k in a.kinds for l in a.lams]
            for arm, kind, lam in arms:
                cfg = json.loads(json.dumps(base))
                cfg['run_name'] = f'{ns}/{short}_{arm}'
                cfg['training'].update({'n_eval_episodes': n_ep, 'final_eval_episodes': n_ep,
                                        'n_workers': min(16, n_ep), 'eval_seed': seed})
                ex = cfg['agent']['extra']
                ex['time_budget_s'] = int(BUDGET_H * 3600)
                if kind is not None:
                    ex['ir_penalty'], ex['ir_lambda'] = kind, float(lam)
                name = f'{ns}_{short}_{arm}'
                (HERE / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf8')
                reg.append({'config': f'configs/{name}.json', 'run_name': None, 'seed': None,
                            'block': 'IR'})
    regs = ROOT / 'hpc' / 'registries'
    (regs / f'{ns}.json').write_text(json.dumps(reg, indent=1) + '\n', encoding='utf8')
    print(f'{len(reg)} configs -> hpc/registries/{ns}.json')
    print(f'Dispatch: sbatch --time={WALL_H}:00:00 --job-name=rl_{ns} --array=0-{len(reg) - 1} '
          f'hpc/submit_array.sh hpc/registries/{ns}.json')


if __name__ == '__main__':
    main()
