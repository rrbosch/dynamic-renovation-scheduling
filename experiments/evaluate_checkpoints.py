"""Post-mortem evaluation of training snapshots (item 6: decouple eval from training).

A learner run with `training.snapshot_interval_seconds > 0` writes lightweight agent-only
snapshots to `results/<run>/snapshots/t_<elapsed>s/` during training (see Trainer._save_snapshot).
This script reconstructs the env + agent from the config, loads each snapshot's artifacts, runs the
shared-CRN evaluation offline (so eval never competes with the training budget), and writes a
cost-vs-wallclock curve with mean + tail statistics (CVaR/P90 — item 7).

Usage:
  python experiments/evaluate_checkpoints.py --config configs/sf20_adp.json [--n-episodes 50]
      [--workers 16] [--run-name exp0/sf20_adp] [--only-final]

Outputs (under results/<run>/):
  eval_curve.csv                      one row per snapshot: elapsed, episode, mean/p50/p90/cvar/...
  snapshots/t_<E>s/eval_summary.csv   per-episode discounted cost + component split for that snapshot
"""
from __future__ import annotations
import argparse, csv, json, os, sys
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
from experiments.configs import ExperimentConfig, build_experiment
from utils.logging import write_episode_csv
from utils.metrics import cost_summary


def _episode_costs(episodes, gamma):
    """Per-episode discounted total + component splits from evaluate()'s step dicts."""
    rows = []
    for ep in episodes:
        D = Dt = Dm = Dr = 0.0
        for step in ep:
            t = int(step['t']); g = gamma ** t
            D += g * float(step['cost'])
            Dt += g * float(step.get('c_travel', 0.0))
            Dm += g * float(step.get('c_maint', 0.0))
            Dr += g * float(step.get('c_risk', 0.0))
        rows.append((D, Dt, Dm, Dr))
    return rows


def _find_snapshots(run_dir: Path):
    snap_root = run_dir / 'snapshots'
    if not snap_root.exists():
        return []
    snaps = []
    for d in snap_root.glob('t_*s'):
        meta_p = d / 'meta.json'
        if not (d / 'agent').exists() or not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        snaps.append((float(meta.get('elapsed_seconds', 0.0)), int(meta.get('episode', 0)),
                      d, str(meta.get('phase', 'interval'))))
    return sorted(snaps, key=lambda x: x[0])


def _tuned_heuristic(trainer, run_dir: Path, env):
    """The run's BC-target heuristic for the agreement probe: the live tuned
    agent in-job; post-hoc, rebuilt from <run>/ht_best_params.json (HT) or the
    config's static curriculum_heuristic. None when the arm had no PT."""
    live = getattr(trainer, 'heuristic_agent', None)
    if live is not None:
        return live
    try:
        from experiments.configs import AgentConfig, _build_agent
        cfg = json.loads((run_dir / 'config.json').read_text())
        tr = cfg.get('training', {}) or {}
        hp = run_dir / 'ht_best_params.json'
        if hp.exists() and tr.get('curriculum_heuristic_tune'):
            params = {k: v for k, v in json.loads(hp.read_text()).items()
                      if not k.startswith('_')}
            at = tr['curriculum_heuristic_tune'].get('agent_type', 'valuedensity')
            return _build_agent(AgentConfig.from_dict({'agent_type': at, 'extra': params}),
                                env, int(cfg.get('seed', 42)))
        if tr.get('curriculum_heuristic') and int(tr.get('curriculum_phase0_episodes', 0)) > 0:
            return _build_agent(AgentConfig.from_dict(tr['curriculum_heuristic']),
                                env, int(cfg.get('seed', 42)))
    except Exception as e:
        print(f'[posthoc] heuristic for agreement probe unavailable: {e}')
    return None


def posthoc_eval(config_path=None, *, trainer=None, agent=None, n_episodes=50,
                 workers=None, run_name=None, cvar_alpha=0.1, only_final=False,
                 save_episodes=False, agent_dir=None, eval_seed=None,
                 snapshot_eval_episodes=None, probes=True, episode_traces='final'):
    """Shared-CRN POST-HOC evaluation of a run: every snapshot (wall-clock
    cadence + tagged PT/TS exits) and the final agent, then the critic/actor/
    heuristic-agreement probes on each evaluation (W8 protocol, 2026-09-07:
    evaluation never competes with training time).

    Entry modes: standalone (config_path -> rebuild env/agent/trainer) or
    in-job (trainer+agent reused right after training). Episode budgets:
    n_episodes for the final agent and the tagged (PT/TS) snapshots,
    snapshot_eval_episodes (default = n_episodes) for interval snapshots.
    Outputs under results/<run>/: eval_curve.csv (one row per entry, with the
    phase tag), <entry dir>/eval_summary.csv (+ eval_episodes.csv), <entry
    dir>/probe.json, and phase_probes.json (the PT/TS/final probes).

    ``episode_traces`` (2026-09-15, disk footprint): with ``save_episodes`` the
    full per-asset episode trace (``eval_episodes.csv``, 8-57 MB per 50
    episodes on Anaheim) is written for the FINAL agent only ('final', the
    default -- process_results reads only that one); 'all' also writes it for
    every snapshot entry (~55 interval + tagged entries -> 100-700 MB per run,
    ~86 GB for a 240-run batch, which is what would have filled the Snellius
    quota at hour 110 of exp3b-ladder-v2 had the runs got that far). Snapshot
    entries always keep eval_summary.csv (per-episode totals) + probe.json.
    """
    if trainer is None:
        raw = json.loads(Path(config_path).read_text())
        if eval_seed is not None:
            raw.setdefault('training', {})['eval_seed'] = int(eval_seed)
        config = ExperimentConfig.from_json(json.dumps(raw))
        if run_name is not None:
            import dataclasses
            config = dataclasses.replace(config, run_name=run_name)
        if workers is not None:
            config.training['n_workers'] = int(workers)
        env, agent, trainer = build_experiment(config)
    else:
        assert agent is not None
        env = trainer.env
    if not hasattr(agent, 'load') or not callable(getattr(agent, 'load')):
        print(f"Agent {type(agent).__name__} has no load(); nothing to post-mortem-evaluate.")
        return
    run_dir = Path(trainer.logger.run_dir)
    gamma = env.config.gamma
    n_snap = int(snapshot_eval_episodes) if snapshot_eval_episodes else int(n_episodes)

    entries = []   # (elapsed, episode, tag, agent_path, out_dir, n_eps)
    if agent_dir:
        out_dir = run_dir / 'posthoc_eval'
        entries.append((0.0, 0, 'agent', Path(agent_dir), out_dir, int(n_episodes)))
    else:
        snaps = _find_snapshots(run_dir)
        if only_final and snaps:
            snaps = snaps[-1:]
        for elapsed, episode, d, tag in snaps:
            n_eps = int(n_episodes) if tag in ('PT', 'TS') else n_snap
            entries.append((elapsed, episode, tag, d / 'agent', d, n_eps))
        if (run_dir / 'agent').exists() and not only_final:
            # final agent as its own entry (elapsed from phase_timing.json when known)
            el = (snaps[-1][0] + 1.0) if snaps else 0.0
            pt = run_dir / 'phase_timing.json'
            if pt.exists():
                try:
                    tev = [e for e in json.loads(pt.read_text()) if e.get('phase') == 'T']
                    if tev:
                        el = float(tev[-1]['end_s'])
                except Exception:
                    pass
            ep_final = snaps[-1][1] if snaps else 0
            entries.append((el, ep_final, 'final', run_dir / 'agent',
                            run_dir / 'posthoc_eval', int(n_episodes)))
        if not entries:
            print(f"No snapshots under {run_dir/'snapshots'} and no saved agent — "
                  f"nothing to evaluate.")
            return
    heuristic = _tuned_heuristic(trainer, run_dir, env) if probes else None
    _nw = getattr(getattr(trainer, 'config', None), 'n_workers', '?')
    print(f"{type(agent).__name__}: post-hoc evaluating {len(entries)} entr"
          f"{'y' if len(entries) == 1 else 'ies'} (final/tagged x {n_episodes}, "
          f"interval x {n_snap} CRN eps; workers={_nw}) -> {run_dir/'eval_curve.csv'}")

    phase_probes = []
    curve_path = run_dir / 'eval_curve.csv'
    with open(curve_path, 'w', newline='') as cf:
        cw = csv.writer(cf)
        cw.writerow(['elapsed_seconds', 'episode', 'n', 'mean', 'p50', 'p90',
                     f'cvar{int(cvar_alpha*100)}', 'std', 'cv', 'max',
                     'mean_travel', 'mean_maint', 'mean_risk', 'phase'])
        for elapsed, episode, tag, agent_path, out_dir, n_eps in entries:
            out_dir.mkdir(parents=True, exist_ok=True)
            agent.load(str(agent_path))
            # Surrogate arms: the snapshot's fitted surrogate is part of the
            # deployed policy (F2 search) — load it so the evaluated policy
            # matches the trained one.
            _ts = getattr(trainer, 'travel_surrogate', None)
            _sur_path = agent_path.parent / 'travel_surrogate.pkl'
            if _ts is not None and _sur_path.exists():
                _ts.load(str(_sur_path))
            res = trainer.evaluate(n_episodes=n_eps)
            rows = _episode_costs(res['episodes'], gamma)
            totals = [r[0] for r in rows]
            s = cost_summary(totals, cvar_alpha=cvar_alpha)
            mt = float(np.mean([r[1] for r in rows])); mm = float(np.mean([r[2] for r in rows]))
            mr = float(np.mean([r[3] for r in rows]))
            cw.writerow([elapsed, episode, s['n'], s['mean'], s['p50'], s['p90'], s['cvar'],
                         s['std'], s['cv'], s['max'], mt, mm, mr, tag])
            cf.flush()
            with open(out_dir / 'eval_summary.csv', 'w', newline='') as sf:
                sw = csv.writer(sf); sw.writerow(['episode', 'disc_cost', 'c_travel', 'c_maint', 'c_risk'])
                for i, r in enumerate(rows):
                    sw.writerow([i, *r])
            if save_episodes and (episode_traces == 'all' or tag in ('final', 'agent')):
                write_episode_csv(out_dir / 'eval_episodes.csv', res['episodes'])
            if probes:
                try:
                    from experiments.process_results import agent_probe
                    m = agent_probe(agent, env, res['episodes'], heuristic, gamma)
                    if m:
                        m.update({'phase': tag, 'elapsed_s': float(elapsed),
                                  'episode': int(episode),
                                  'mean_cost': float(s['mean']), 'n': int(s['n'])})
                        with open(out_dir / 'probe.json', 'w') as pf:
                            json.dump(m, pf, indent=2)
                        if tag in ('PT', 'TS', 'final', 'agent'):
                            phase_probes.append(m)
                except Exception as e:      # probes must never fail the eval
                    print(f"  [probe:{tag}] skipped: {e}")
            print(f"  t={elapsed:8.0f}s ep={episode:6d} [{tag}] n={s['n']}: "
                  f"mean={s['mean']/1e6:8.0f}M p50={s['p50']/1e6:8.0f}M "
                  f"p90={s['p90']/1e6:8.0f}M "
                  f"cvar{int(cvar_alpha*100)}={s['cvar']/1e6:8.0f}M (CV {s['cv']:.2f})")
    if phase_probes:
        with open(run_dir / 'phase_probes.json', 'w') as f:
            json.dump(phase_probes, f, indent=2)
    print(f"\nWrote {curve_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--n-episodes', type=int, default=50)
    ap.add_argument('--workers', type=int, default=None, help='override n_workers for eval')
    ap.add_argument('--run-name', default=None, help='override run_name from config')
    ap.add_argument('--cvar-alpha', type=float, default=0.1)
    ap.add_argument('--only-final', action='store_true', help='evaluate only the last snapshot')
    ap.add_argument('--save-episodes', action='store_true',
                    help='also write snapshots/t_*/eval_episodes.csv (full per-asset state + '
                         'action traces, same schema as the online eval CSV) — Exp-1 figure '
                         'pipeline input')
    ap.add_argument('--agent-dir', default=None,
                    help="evaluate ONE saved agent dir (e.g. results/<run>/agent) instead of "
                         "the run's snapshots; artifacts go to results/<run>/posthoc_eval/. "
                         "For finished runs without snapshots (e.g. PPO seed replicates).")
    ap.add_argument('--eval-seed', type=int, default=None,
                    help="override training.eval_seed (CRN base seed of the 'evaluation' "
                         "phase). Exp-1 convention: 42, so all runs share eval scenarios.")
    ap.add_argument('--snapshot-episodes', type=int, default=None,
                    help='episodes per INTERVAL snapshot (default = --n-episodes); '
                         'tagged PT/TS snapshots and the final agent always get --n-episodes')
    ap.add_argument('--no-probes', action='store_true',
                    help='skip the critic/actor/heuristic-agreement probes')
    ap.add_argument('--all-traces', action='store_true',
                    help='with --save-episodes: write eval_episodes.csv for EVERY snapshot '
                         'entry, not only the final agent (100-700 MB per run)')
    args = ap.parse_args()
    posthoc_eval(args.config, n_episodes=args.n_episodes, workers=args.workers,
                 run_name=args.run_name, cvar_alpha=args.cvar_alpha,
                 only_final=args.only_final, save_episodes=args.save_episodes,
                 agent_dir=args.agent_dir, eval_seed=args.eval_seed,
                 snapshot_eval_episodes=args.snapshot_episodes,
                 probes=not args.no_probes,
                 episode_traces='all' if args.all_traces else 'final')


if __name__ == '__main__':
    main()
