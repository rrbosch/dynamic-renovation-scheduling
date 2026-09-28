"""Write the per-asset, closure-anchored (floored) risk base into instance files.

Decision #15 (2026-09-29): for every asset i the escalation base becomes
    r_i = max(risk_base, R_i / (L_i * dt * K(K+1)/2)),   K = k_years / dt,
    R_i = c_ren_i + C_close_i / (mu_h_i * dt),
so that K years of holding asset i failed costs at least one renovation of it
(construction + single-closure travel over the expected closure duration).
C_close_i is the exact single-closure travel cost per epoch (2N TAP solves on the
instance's network at the strict tolerance). See env.mdp.closure_anchored_risk_base
and .claude/rules/mdp-cost-model.md.

The instance gets two new fields, everything else is untouched:
    risk_base_per_asset : list[float] (N,)  — read by experiments/configs.py
    risk_rule           : dict — kind, k_years, floor, the per-asset ingredients

Usage:
    python experiments/apply_risk_rule.py instances/instance_exp3_ana20.json [...]
    python experiments/apply_risk_rule.py --all-exp3            # the eight Exp-3 instances
    python experiments/apply_risk_rule.py --dry-run --all-exp3  # table only, no write
Options: --k-years 4.0 (default), --floor <€/m> (default: the instance's risk_base).
Idempotent: the rule is recomputed from the instance's own parameters every time.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

EXP3 = ['ana20', 'ana20_mk', 'ana40', 'ana40_mk', 'ana80', 'ana80_mk', 'ana150', 'ana150_mk']


def build_env(instance_path: Path, tap_backend: str = 'fast'):
    """Env for the instance with the exact TAP (network from the instance file)."""
    from experiments.configs import ExperimentConfig, build_experiment
    inst = json.loads(instance_path.read_text())
    cfg = ExperimentConfig.from_json(json.dumps({
        'network': inst.get('network', 'sioux_falls'), 'tap_backend': tap_backend,
        'seed': 42, 'run_name': '_apply_risk_rule/tmp',
        'instance': str(instance_path),
        'agent': {'agent_type': 'reactive'},
        'training': {'n_episodes': 1, 'n_eval_episodes': 1, 'eval_seed': 42},
    }))
    env, _agent, _trainer = build_experiment(cfg)
    return env, inst


def apply(instance_path: Path, k_years: float = 4.0, floor: float | None = None,
          dry_run: bool = False, tap_backend: str = 'fast') -> dict:
    from env.mdp import closure_anchored_risk_base
    env, inst = build_env(instance_path, tap_backend)
    r, info = closure_anchored_risk_base(env, k_years=k_years, floor=floor)
    n = len(r)
    ratio = r / float(inst.get('risk_base', 10_000.0))
    lifted = ratio > 1.0 + 1e-9
    summary = {'instance': instance_path.name, 'n_assets': n,
               'n_lifted': int(lifted.sum()),
               'ratio_max': float(ratio.max()),
               'ratio_median_lifted': float(np.median(ratio[lifted])) if lifted.any() else 1.0,
               'lifted_assets': [int(i) for i in np.flatnonzero(lifted)]}
    if not dry_run:
        inst['risk_base_per_asset'] = [float(x) for x in r]
        inst['risk_rule'] = {k: v for k, v in info.items()}
        inst['risk_rule']['applied'] = '2026-09-29 decision #15'
        instance_path.write_text(json.dumps(inst, indent=2) + '\n')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('instances', nargs='*', help='instance JSON files')
    ap.add_argument('--all-exp3', action='store_true', help='the eight Exp-3 Anaheim instances')
    ap.add_argument('--k-years', type=float, default=4.0)
    ap.add_argument('--floor', type=float, default=None,
                    help='scalar floor in €/m (default: the instance risk_base)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--tap-backend', default='fast')
    a = ap.parse_args()
    paths = [Path(p) for p in a.instances]
    if a.all_exp3:
        paths += [_ROOT / 'instances' / f'instance_exp3_{n}.json' for n in EXP3]
    if not paths:
        ap.error('no instances given')
    print(f"{'instance':32s} {'N':>4s} {'lifted':>6s} {'max ratio':>10s} {'median lifted':>14s}  assets")
    for p in paths:
        s = apply(p, k_years=a.k_years, floor=a.floor, dry_run=a.dry_run, tap_backend=a.tap_backend)
        print(f"{s['instance']:32s} {s['n_assets']:4d} {s['n_lifted']:6d} {s['ratio_max']:10.0f} "
              f"{s['ratio_median_lifted']:14.0f}  {s['lifted_assets']}")
    if a.dry_run:
        print('(dry run: nothing written)')


if __name__ == '__main__':
    main()
