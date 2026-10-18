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
import argparse, csv, json, os, sys, time
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
from experiments.configs import ExperimentConfig, build_experiment
from utils.logging import write_episode_csv
from utils.metrics import cost_summary


def _episode_costs(episodes, gamma, partner=None, T=None):
    """Per-episode discounted total + component splits from evaluate()'s step
    dicts, plus (exp4-collapse) `pair_hits`: the number of decision epochs
    (t < T) in which a zone-splitting asset pair was closed post-decision
    ((h > 0) | (action == 2)); 0 when `partner` is None or has no pair."""
    from env.zone_pairs import pair_hit
    rows = []
    for ep in episodes:
        D = Dt = Dm = Dr = 0.0
        hits = 0
        for step in ep:
            t = int(step['t']); g = gamma ** t
            D += g * float(step['cost'])
            Dt += g * float(step.get('c_travel', 0.0))
            Dm += g * float(step.get('c_maint', 0.0))
            Dr += g * float(step.get('c_risk', 0.0))
            if partner is not None and (T is None or t < int(T)) and 'state' in step:
                closed = (np.asarray(step['state'].h) > 0) | (np.asarray(step['action']) == 2)
                hits += int(pair_hit(closed, partner))
        rows.append((D, Dt, Dm, Dr, hits))
    return rows


def _bisection_order(n: int) -> list[int]:
    """Index order that refines a chronological series coarse-to-fine:
    first, last, middle, quarter points, ... so a walltime-truncated pass still
    spans the whole run (a learning curve at coarse resolution instead of the
    first hours at full resolution). Deterministic; every index exactly once."""
    if n <= 0:
        return []
    order, seen = [], set()

    def _take(i):
        if 0 <= i < n and i not in seen:
            seen.add(i)
            order.append(i)

    _take(0)
    _take(n - 1)
    spans = [(0, n - 1)]
    while spans:
        nxt = []
        for a, b in spans:
            if b - a < 2:
                continue
            m = (a + b) // 2
            _take(m)
            nxt += [(a, m), (m, b)]
        spans = nxt
    return order


def _order_entries(entries):
    """Post-hoc evaluation order (2026-09-28): the FINAL agent first (the
    number the paper reports), then the tagged PT/TS exits (phase probes),
    then the interval snapshots in bisection order. The exp3b-ladder-v2 batch
    evaluated snapshots chronologically with the final agent LAST, and at
    N >= 40 the 10 h reserve ran out after 15-20 snapshots: 113 of 130
    finished runs came back without a final evaluation."""
    final = [e for e in entries if e[2] in ('final', 'agent')]
    tagged = [e for e in entries if e[2] in ('PT', 'TS')]
    interval = [e for e in entries if e[2] not in ('final', 'agent', 'PT', 'TS')]
    interval = sorted(interval, key=lambda e: (e[0], e[1]))
    interval = [interval[i] for i in _bisection_order(len(interval))]
    return final + tagged + interval


_PROJ_SAFETY = 1.5   # 2026-10-18: a snapshot's projected duration = slowest per-episode
                     # time seen so far x n x this factor (exp4_collapse: 9 of 30 N = 40 passes
                     # were killed by the walltime mid-snapshot - a collapsed policy with many
                     # closures evaluates slower than anything scored before it)


def _posthoc_deadline(deadline_s):
    """Epoch-seconds deadline for the post-hoc pass: the explicit argument,
    else SLURM's job end time (SLURM_JOB_END_TIME, set on Snellius), else
    None (no deadline)."""
    if deadline_s is not None:
        return float(deadline_s)
    v = os.environ.get('SLURM_JOB_END_TIME')
    if v:
        try:
            return float(v)
        except ValueError:
            pass
    return None


def _row_from_summary_csv(path: Path, cvar_alpha: float):
    """Rebuild an eval_curve row from an existing per-episode eval_summary.csv
    (skip_existing: entries scored by an earlier pass are not re-evaluated)."""
    tot, tr, mt, rk, ph = [], [], [], [], []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            tot.append(float(r['disc_cost'])); tr.append(float(r.get('c_travel', 0.0)))
            mt.append(float(r.get('c_maint', 0.0))); rk.append(float(r.get('c_risk', 0.0)))
            if r.get('pair_hits', '') not in ('', None):
                ph.append(float(r['pair_hits']))
    if not tot:
        return None
    s = cost_summary(tot, cvar_alpha=cvar_alpha)
    return (s, float(np.mean(tr)), float(np.mean(mt)), float(np.mean(rk)),
            float(np.mean(ph)) if ph else '')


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
                 snapshot_eval_episodes=None, probes=True, episode_traces='final',
                 skip_existing=False, deadline_s=None, deadline_margin_s=900.0,
                 select_on_validation=False, validation_seed_offset=1000):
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

    Order + deadline (2026-09-28): the final agent is evaluated FIRST, then the
    tagged PT/TS exits, then the interval snapshots coarse-to-fine
    (_order_entries). Under a deadline (deadline_s epoch seconds, default
    SLURM_JOB_END_TIME) an entry is skipped when its projected duration (from
    the per-episode time of the entries done so far) would cross
    deadline - deadline_margin_s, so a walltime-bounded pass always returns the
    final number and a coarse learning curve. skip_existing=True keeps the
    eval_summary.csv of entries an earlier pass already scored (their curve
    rows are rebuilt from those files; with select_on_validation only entries
    scored on the validation seed are kept. A PROVISIONAL selected.json
    ({'provisional': True}, the best validation entry so far, no test
    evaluation) is written after every scored validation entry, so a pass
    killed by the walltime still records its choice (2026-10-18); the final
    record (test evaluation of the chosen entry) replaces it.
    scored on the same validation seed are kept, see eval_meta.json).

    select_on_validation (2026-09-28, decision #14): the reported policy is
    chosen by EARLY STOPPING on validation episodes, never on the test
    episodes. The snapshot entries (interval + tagged) and the final agent are
    scored on a VALIDATION CRN seed (training.eval_seed + validation_seed_offset)
    with n_snap episodes each; the entry with the lowest validation mean is then
    evaluated on the TEST seed with n_episodes -> <run>/posthoc_eval_selected/
    (eval_summary.csv, eval_episodes.csv, probe.json) + <run>/selected.json.
    The final agent's TEST evaluation (posthoc_eval/) is always done first, so
    both "final" and "selected" policies are reported. Under a deadline the
    pass reserves the time for the selected entry's test evaluation (projected
    from the final agent's). Motivation: exp3b-ladder-v2 learning curves peak
    after 10-40 h and degrade 2-3x by hour 110 (the final policy was 2.5x worse
    than the best snapshot on the same episodes in all 17 evaluated runs).
    Returns {'env', 'agent', 'trainer', 'run_dir', 'n_done',
    'n_skipped_deadline', 'selected'}.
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
            return None
    entries = _order_entries(entries)
    deadline = _posthoc_deadline(deadline_s)
    if deadline is not None:
        print(f"[posthoc] deadline in {(deadline - time.time()) / 3600:.2f} h "
              f"(margin {deadline_margin_s / 60:.0f} min)")
    # Validation seed for selection: the configured reporting seed + offset.
    test_seed = getattr(getattr(trainer, 'config', None), 'eval_seed', None)
    val_seed = None
    if select_on_validation:
        if test_seed is None:
            raise ValueError("select_on_validation needs training.eval_seed (the test "
                             "CRN seed) to derive a disjoint validation seed")
        val_seed = int(test_seed) + int(validation_seed_offset)
        print(f"[posthoc] snapshot selection on VALIDATION seed {val_seed} "
              f"(test seed {test_seed}); test episodes are never used for selection")
    import inspect
    _eval_accepts_seed = 'eval_seed' in inspect.signature(trainer.evaluate).parameters
    if select_on_validation and not _eval_accepts_seed:
        raise ValueError(f"{type(trainer).__name__}.evaluate() has no eval_seed "
                         f"parameter; cannot select on validation episodes")

    def _evaluate(n_eps, seed):
        if seed is None or not _eval_accepts_seed:
            return trainer.evaluate(n_episodes=n_eps)
        return trainer.evaluate(n_episodes=n_eps, eval_seed=seed)

    def _write_meta(out_dir, seed, n, kind):
        with open(out_dir / 'eval_meta.json', 'w') as f:
            json.dump({'eval_seed': (int(test_seed) if seed is None and test_seed is not None
                                     else seed), 'n': int(n), 'kind': kind}, f)

    def _meta_matches(out_dir, seed):
        mp = out_dir / 'eval_meta.json'
        want = int(test_seed) if (seed is None and test_seed is not None) else seed
        if not mp.exists():
            return want is None or seed is None     # legacy files = test seed
        try:
            return json.loads(mp.read_text()).get('eval_seed') == want
        except Exception:
            return False
    heuristic = _tuned_heuristic(trainer, run_dir, env) if probes else None
    _nw = getattr(getattr(trainer, 'config', None), 'n_workers', '?')
    print(f"{type(agent).__name__}: post-hoc evaluating {len(entries)} entr"
          f"{'y' if len(entries) == 1 else 'ies'} (final/tagged x {n_episodes}, "
          f"interval x {n_snap} CRN eps; workers={_nw}) -> {run_dir/'eval_curve.csv'}")

    phase_probes = []
    curve_path = run_dir / 'eval_curve.csv'
    curve_hdr = ['elapsed_seconds', 'episode', 'n', 'mean', 'p50', 'p90',
                 f'cvar{int(cvar_alpha*100)}', 'std', 'cv', 'max',
                 'mean_travel', 'mean_maint', 'mean_risk', 'mean_pair_hits', 'phase']
    _PH = curve_hdr.index('phase')
    _partner = env.pair_partner if env.zone_pairs else None
    _T_dec = int(env.config.T)
    curve_rows = []
    sec_per_ep = 0.0          # slowest per-episode time seen so far (deadline projection)
    n_done = n_skipped = 0
    val_scores = []           # (val_mean, elapsed, episode, tag, agent_path, out_dir)
    final_test_secs = None    # duration of the final agent's test evaluation

    def _provisional():
        # best validation entry so far, before its test evaluation exists
        if not val_scores:
            return
        v = min(val_scores, key=lambda v: (v[0], v[1]))
        with open(run_dir / 'selected.json', 'w') as f:
            json.dump({'tag': v[3], 'elapsed_seconds': float(v[1]), 'episode': int(v[2]),
                       'agent_path': str(v[4]), 'validation_mean': float(v[0]),
                       'validation_seed': val_seed, 'n_validation_episodes': int(n_snap),
                       'n_candidates': len(val_scores), 'test_dir': None,
                       'provisional': True}, f, indent=2)
    if select_on_validation:
        # every snapshot entry is scored on the validation seed with n_snap
        # episodes; the final agent additionally gets a validation entry
        ent = []
        for elapsed, episode, tag, agent_path, out_dir, n_eps in entries:
            if tag in ('final', 'agent'):
                ent.append((elapsed, episode, tag, agent_path, out_dir, n_eps))
                ent.append((elapsed, episode, 'final_val', agent_path,
                            run_dir / 'posthoc_eval_val', n_snap))
            else:
                # tagged PT/TS exits keep n_episodes (phase probes), interval
                # snapshots n_snap — all on the validation seed
                ent.append((elapsed, episode, tag, agent_path, out_dir, n_eps))
        entries = ent
    with open(curve_path, 'w', newline='') as cf:
        cw = csv.writer(cf)
        cw.writerow(curve_hdr)
        for elapsed, episode, tag, agent_path, out_dir, n_eps in entries:
            out_dir.mkdir(parents=True, exist_ok=True)
            is_test = tag in ('final', 'agent') or not select_on_validation
            seed_here = None if is_test else val_seed
            if skip_existing and (out_dir / 'eval_summary.csv').exists() \
                    and _meta_matches(out_dir, seed_here):
                prev = _row_from_summary_csv(out_dir / 'eval_summary.csv', cvar_alpha)
                if prev is not None:
                    s, mt, mm, mr, mph = prev
                    row = [elapsed, episode, s['n'], s['mean'], s['p50'], s['p90'], s['cvar'],
                           s['std'], s['cv'], s['max'], mt, mm, mr, mph, tag]
                    if tag != 'final_val':          # selection record only, not a curve point
                        curve_rows.append(row); cw.writerow(row); cf.flush()
                    if not is_test:
                        val_scores.append((float(s['mean']), elapsed, episode, tag,
                                           agent_path, out_dir))
                        _provisional()
                    print(f"  t={elapsed:8.0f}s ep={episode:6d} [{tag}] kept "
                          f"(eval_summary.csv exists, n={s['n']})")
                    continue
            if deadline is not None and sec_per_ep > 0.0:
                reserve = 0.0
                if select_on_validation and final_test_secs is not None:
                    reserve = 1.1 * final_test_secs       # the selected entry's test eval
                proj = _PROJ_SAFETY * sec_per_ep * n_eps
                if time.time() + proj + reserve > deadline - deadline_margin_s:
                    n_skipped += 1
                    print(f"  t={elapsed:8.0f}s ep={episode:6d} [{tag}] skipped: "
                          f"{proj / 60:.0f} min projected, deadline")
                    continue
            _t0 = time.time()
            agent.load(str(agent_path))
            # Surrogate arms: the snapshot's fitted surrogate is part of the
            # deployed policy (F2 search) — load it so the evaluated policy
            # matches the trained one.
            _ts = getattr(trainer, 'travel_surrogate', None)
            _sur_path = agent_path.parent / 'travel_surrogate.pkl'
            if _ts is not None and _sur_path.exists():
                _ts.load(str(_sur_path))
            res = _evaluate(n_eps, seed_here)
            rows = _episode_costs(res['episodes'], gamma, _partner, _T_dec)
            totals = [r[0] for r in rows]
            s = cost_summary(totals, cvar_alpha=cvar_alpha)
            mt = float(np.mean([r[1] for r in rows])); mm = float(np.mean([r[2] for r in rows]))
            mr = float(np.mean([r[3] for r in rows])); mph = float(np.mean([r[4] for r in rows]))
            row = [elapsed, episode, s['n'], s['mean'], s['p50'], s['p90'], s['cvar'],
                   s['std'], s['cv'], s['max'], mt, mm, mr, mph, tag]
            if tag != 'final_val':                  # selection record only, not a curve point
                curve_rows.append(row); cw.writerow(row); cf.flush()
            n_done += 1
            _dur = time.time() - _t0
            sec_per_ep = max(sec_per_ep, _dur / max(1, int(s['n'])))
            if tag in ('final', 'agent'):
                final_test_secs = _dur
            _write_meta(out_dir, seed_here, s['n'], 'test' if is_test else 'validation')
            if not is_test:
                val_scores.append((float(s['mean']), elapsed, episode, tag,
                                   agent_path, out_dir))
            with open(out_dir / 'eval_summary.csv', 'w', newline='') as sf:
                sw = csv.writer(sf)
                sw.writerow(['episode', 'disc_cost', 'c_travel', 'c_maint', 'c_risk', 'pair_hits'])
                for i, r in enumerate(rows):
                    sw.writerow([i, *r])
            if not is_test:
                _provisional()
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
    # ---- selection on validation -> test evaluation of the chosen entry ----
    selected = None
    if select_on_validation and val_scores:
        val_scores.sort(key=lambda v: (v[0], v[1]))
        v_mean, v_el, v_ep, v_tag, v_path, v_dir = val_scores[0]
        fv = [v for v in val_scores if v[3] == 'final_val']
        selected = {'tag': v_tag, 'elapsed_seconds': float(v_el), 'episode': int(v_ep),
                    'agent_path': str(v_path), 'validation_mean': v_mean,
                    'validation_seed': val_seed, 'n_validation_episodes': int(n_snap),
                    'n_candidates': len(val_scores),
                    'final_validation_mean': (fv[0][0] if fv else None),
                    'test_dir': None}
        sel_dir = run_dir / 'posthoc_eval_selected'
        if v_tag == 'final_val':
            selected['test_dir'] = str(run_dir / 'posthoc_eval')
            print(f"[posthoc] selected = final agent (validation {v_mean / 1e6:.0f}M); "
                  f"test evaluation already in posthoc_eval/")
        else:
            fits = True
            if deadline is not None and final_test_secs is not None:
                fits = time.time() + 1.05 * final_test_secs <= deadline - deadline_margin_s
            prev_sel = None
            if skip_existing and (sel_dir / 'eval_summary.csv').exists()                     and (run_dir / 'selected.json').exists() and _meta_matches(sel_dir, None):
                try:
                    prev_sel = json.loads((run_dir / 'selected.json').read_text())
                except Exception:
                    prev_sel = None
                if prev_sel is not None and prev_sel.get('agent_path') != str(v_path):
                    prev_sel = None
            if prev_sel is not None:
                prev = _row_from_summary_csv(sel_dir / 'eval_summary.csv', cvar_alpha)
                selected['test_dir'] = str(sel_dir)
                selected['test_mean'] = float(prev[0]['mean']) if prev else None
                print(f"[posthoc] selected [{v_tag}] t={v_el:.0f}s kept (test evaluation exists)")
            elif not fits:
                print(f"[posthoc] selected entry [{v_tag}] t={v_el:.0f}s NOT evaluated on the "
                      f"test seed: deadline (rerun with --skip-existing)")
            else:
                sel_dir.mkdir(parents=True, exist_ok=True)
                agent.load(str(v_path))
                _ts = getattr(trainer, 'travel_surrogate', None)
                _sur_path = Path(v_path).parent / 'travel_surrogate.pkl'
                if _ts is not None and _sur_path.exists():
                    _ts.load(str(_sur_path))
                res = _evaluate(int(n_episodes), None)
                rows = _episode_costs(res['episodes'], gamma, _partner, _T_dec)
                s = cost_summary([r[0] for r in rows], cvar_alpha=cvar_alpha)
                with open(sel_dir / 'eval_summary.csv', 'w', newline='') as sf:
                    sw = csv.writer(sf)
                    sw.writerow(['episode', 'disc_cost', 'c_travel', 'c_maint', 'c_risk', 'pair_hits'])
                    for i, r in enumerate(rows):
                        sw.writerow([i, *r])
                _write_meta(sel_dir, None, s['n'], 'test')
                if save_episodes:
                    write_episode_csv(sel_dir / 'eval_episodes.csv', res['episodes'])
                if probes:
                    try:
                        from experiments.process_results import agent_probe
                        m = agent_probe(agent, env, res['episodes'], heuristic, gamma)
                        if m:
                            m.update({'phase': 'selected', 'elapsed_s': float(v_el),
                                      'episode': int(v_ep), 'mean_cost': float(s['mean']),
                                      'n': int(s['n'])})
                            with open(sel_dir / 'probe.json', 'w') as pf:
                                json.dump(m, pf, indent=2)
                    except Exception as e:
                        print(f"  [probe:selected] skipped: {e}")
                selected['test_dir'] = str(sel_dir)
                selected['test_mean'] = float(s['mean'])
                print(f"[posthoc] selected [{v_tag}] t={v_el:.0f}s ep={v_ep} "
                      f"(validation {v_mean / 1e6:.0f}M) -> test mean {s['mean'] / 1e6:.0f}M "
                      f"over {s['n']} episodes -> {sel_dir}")
        with open(run_dir / 'selected.json', 'w') as f:
            json.dump(selected, f, indent=2)

    # chronological curve (entries were evaluated final-first / coarse-to-fine);
    # the final agent is the end of training and always the last row
    curve_rows.sort(key=lambda r: (r[_PH] in ('final', 'agent'), float(r[0]), int(r[1])))
    with open(curve_path, 'w', newline='') as cf:
        cw = csv.writer(cf)
        cw.writerow(curve_hdr)
        cw.writerows(curve_rows)
    if phase_probes:
        with open(run_dir / 'phase_probes.json', 'w') as f:
            json.dump(phase_probes, f, indent=2)
    print(f"\nWrote {curve_path} ({n_done} evaluated, "
          f"{len(curve_rows) - n_done} kept, {n_skipped} skipped for the deadline)")
    return {'env': env, 'agent': agent, 'trainer': trainer, 'run_dir': run_dir,
            'n_done': n_done, 'n_skipped_deadline': n_skipped, 'selected': selected}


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
    ap.add_argument('--skip-existing', action='store_true',
                    help='keep entries that already have an eval_summary.csv (resume a '
                         'walltime-truncated pass; their curve rows are rebuilt)')
    ap.add_argument('--select-on-validation', action='store_true',
                    help='score snapshots on a validation CRN seed (eval_seed + 1000) and '
                         'evaluate the best one on the test seed -> posthoc_eval_selected/')
    ap.add_argument('--deadline-margin-min', type=float, default=15.0,
                    help='minutes kept free before the SLURM job end time (deadline = '
                         'SLURM_JOB_END_TIME when set; entries that would cross it are skipped)')
    args = ap.parse_args()
    posthoc_eval(args.config, n_episodes=args.n_episodes, workers=args.workers,
                 run_name=args.run_name, cvar_alpha=args.cvar_alpha,
                 only_final=args.only_final, save_episodes=args.save_episodes,
                 agent_dir=args.agent_dir, eval_seed=args.eval_seed,
                 snapshot_eval_episodes=args.snapshot_episodes,
                 probes=not args.no_probes,
                 episode_traces='all' if args.all_traces else 'final',
                 skip_existing=args.skip_existing,
                 deadline_margin_s=60.0 * args.deadline_margin_min,
                 select_on_validation=args.select_on_validation)


if __name__ == '__main__':
    main()
