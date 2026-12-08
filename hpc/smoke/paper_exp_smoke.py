"""Smoke for the decision-#35 config families (2026-12-08): build each config and train/tune briefly.

  python -P hpc/smoke/paper_exp_smoke.py e1_sf38g_PERASSET_CO_T_s42 e2d_bcnmixed20g_cv30_T_s42 ...
PPO / heuristic configs train for --seconds with 2 workers, snapshots and post-hoc eval off; floors only build.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stems', nargs='+')
    ap.add_argument('--seconds', type=int, default=120)
    a = ap.parse_args()
    from experiments.configs import ExperimentConfig, build_experiment
    for stem in a.stems:
        raw = json.loads((ROOT / 'configs' / f'{stem}.json').read_text())
        raw['run_name'] = f'_smoke_paper/{stem}'
        tr = raw['training']
        at = raw['agent']['agent_type']
        tr.update(time_budget=a.seconds, n_workers=2, posthoc_eval=False, defer_eval=True,
                  snapshot_interval_seconds=0, eval_interval_seconds=10 ** 9, n_eval_episodes=1)
        tr.pop('snapshot_dense_interval_seconds', None); tr.pop('snapshot_dense_until_seconds', None)
        ht = tr.get('curriculum_heuristic_tune')
        if isinstance(ht, dict):                        # HT stage (warm-start arms): a token budget
            ht.update(seconds=min(60, a.seconds // 2), plateau_seconds=30, n_episodes=1)
        if at == 'optuna_heuristic':
            tr.update(early_stopping_seconds=a.seconds, final_eval_episodes=1, validation_eval_episodes=1)
        t0 = time.time()
        env, agent, trainer = build_experiment(ExperimentConfig.from_json(json.dumps(raw)))
        msg = f'{stem}: built {type(agent).__name__} on {env.config.n_assets} assets ({time.time() - t0:.0f}s)'
        if at != 'clairvoyant':
            t1 = time.time()
            trainer.train()
            msg += f'; trained {time.time() - t1:.0f}s OK'
        print('SMOKE', msg, flush=True)


if __name__ == '__main__':
    main()
