"""Run only the MISSING evaluation episodes of a finished-but-incomplete run (synthesis, 2026-11-02).

Why not the normal resume: `Trainer.evaluate(resume=True)` counts the completed episodes c and then runs
indices c..n-1. That is right only when the completed set is the prefix 0..c-1. The parallel evaluation
(`imap_unordered`, one episode per worker) finishes episodes out of order, so a walltime kill leaves holes:
syn5 `bcn20_gamma_cv10_dur40_MA1` has 9 episodes from {1, ..., 15}; the normal resume would rerun 9..15
(duplicating some) and never run episode 0. This driver reads the episode ids present in eval_episodes.csv,
runs exactly the missing ones of 0..n-1 with the trainer's own worker (`training.trainer._run_eval_episode`,
same CRN key (phase 'evaluation', eval_seed, episode)), and appends their rows to eval_episodes.csv and
agent_metrics.csv. Nothing in the shared trainer changes.

Usage (from the repo root, as hpc/submit_resume.sh does):
  python hpc/resume_missing_eval.py --config configs/syn5_bcn20_gamma_cv10_dur40_MA1.json [--dry-run]
  python hpc/resume_missing_eval.py --registry hpc/registries/syn5_resume.json --expe_id 3
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def present_episodes(run_dir: Path) -> set[int]:
    p = run_dir / 'eval_episodes.csv'
    if not p.exists():
        return set()
    with open(p, newline='') as f:
        return {int(r['episode']) for r in csv.DictReader(f)}


def append_metrics_aligned(logger, run_dir: Path, ep_idx: int, ep_data: list) -> None:
    """Append one episode's agent metrics under the EXISTING agent_metrics.csv header: a newer code
    version may emit extra keys (dropped) or lack some (left empty); a header-less append would
    shift the columns."""
    p = run_dir / 'agent_metrics.csv'
    if not p.exists():
        logger.append_agent_metrics(ep_idx, ep_data)
        return
    with open(p, newline='') as f:
        header = next(csv.reader(f))
    new = set(ep_data[0].get('agent_metrics', {}) or {}) if ep_data else set()
    if new - set(header):
        print(f'[resume] episode {ep_idx}: metric keys not in the header, dropped: {sorted(new - set(header))}')
    with open(p, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction='ignore')
        for step in ep_data:
            row = {'episode': ep_idx, 't': step['t']}
            row.update({k: v for k, v in (step.get('agent_metrics') or {}).items() if k not in ('episode', 't')})
            w.writerow(row)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config')
    ap.add_argument('--registry')
    ap.add_argument('--expe_id', type=int)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if a.config is None:
        reg = json.loads(Path(a.registry).read_text(encoding='utf8'))
        a.config = reg[a.expe_id]['config']
    from utils.logging import enable_timestamped_stdout
    enable_timestamped_stdout()
    from experiments.configs import ExperimentConfig, build_experiment
    raw = json.loads(Path(a.config).read_text(encoding='utf8'))
    n = int((raw.get('training') or {}).get('final_eval_episodes', 50))
    run_dir = ROOT / 'results' / raw['run_name']
    have = present_episodes(run_dir)
    missing = [e for e in range(n) if e not in have]
    print(f'[resume] {raw["run_name"]}: {len(have)}/{n} present, missing {missing}', flush=True)
    if not missing or a.dry_run:
        return
    config = ExperimentConfig.from_json(json.dumps(raw))
    env, agent, trainer = build_experiment(config)
    trainer.train(start_ep=0, already_elapsed=0.0)          # no-op for non-learners (GA, clairvoyant)
    tail_epochs = int(trainer.config.T_tail / env.config.dt)
    eval_length = env.config.T + tail_epochs
    from training.trainer import _run_eval_episode, _init_worker
    args = [(agent, env.config, env.network, trainer._tap_backend, trainer.eval_seed, e, eval_length)
            for e in missing]
    trainer.logger.start_eval(append=bool(have))
    if trainer.config.n_workers > 1 and len(missing) > 1:
        # robust pool (2026-11-13): a worker lost to the OOM killer raises at the end instead of
        # hanging until the walltime; the episodes that did finish are already appended.
        from training.robust_pool import robust_imap_unordered
        for ep_idx, cost, ep_data in robust_imap_unordered(
                _run_eval_episode, args, min(trainer.config.n_workers, len(missing)), _init_worker,
                labels=[f'episode {e}' for e in missing]):
            trainer.logger.append_episode(ep_idx, ep_data)
            append_metrics_aligned(trainer.logger, run_dir, ep_idx, ep_data)
            print(f'[resume] episode {ep_idx} done: discounted cost {cost:.6e}', flush=True)
    else:
        for arg in args:
            ep_idx, cost, ep_data = _run_eval_episode(arg)
            trainer.logger.append_episode(ep_idx, ep_data)
            append_metrics_aligned(trainer.logger, run_dir, ep_idx, ep_data)
            print(f'[resume] episode {ep_idx} done: discounted cost {cost:.6e}', flush=True)
    print(f'[resume] {raw["run_name"]}: now {len(present_episodes(run_dir))}/{n} present', flush=True)


if __name__ == '__main__':
    main()
