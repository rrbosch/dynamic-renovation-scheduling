"""Standardized results processing with seed variance (EXPERIMENTS.md W8).

Walks one results namespace (e.g. results/exp3/), groups runs by
(instance, arm) over seeds, and emits a tidy summary CSV plus a printed table:

  mean            grand mean of per-seed mean discounted episode cost
  seed_std        std of the per-seed means (the seed-variance the paper reports)
  ci95_lo/hi      t-based 95% CI on the grand mean over seeds (df = n_seeds-1)
  p50/p90/cvar10  pooled over all episodes of all seeds
  d_vs_base_pct   paired mean delta vs --baseline on the shared-CRN episode
                  profile (episode-indexed means over seeds), in % of baseline
  wilcoxon_p      paired Wilcoxon on that episode profile (n = common episodes)
  n_paired        number of common CRN episodes behind d_vs_base_pct/wilcoxon_p
                  (< 50 when a wrap arm was walltime-truncated: its trace keeps
                  the CRN episode index, so pairing stays aligned)

Run layout expected (the W8 in-job posthoc eval writes exactly this):
  results/<ns>/<instance>_<arm>_s<seed>/eval_curve.csv
  results/<ns>/<instance>_<arm>_s<seed>/(posthoc_eval|snapshots/t_*s)/eval_summary.csv
Runs without a seed suffix count as seed 42 (read from config.json when present).

Usage:
  python experiments/process_results.py --namespace exp3 [--baseline T] [--out summary.csv]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))   # env./experiments. imports when run as a script

# t-distribution 97.5% quantiles for df = 1..9 (enough for <=10 seeds; falls
# back to 1.96 beyond) — avoids a hard scipy dependency for the CI itself.
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
         6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


_EVAL_SOURCE: dict[str, str] = {}   # run dir name -> where its costs came from
_EVAL_PATH: dict[str, Path] = {}    # run dir name -> the eval_summary.csv that was used
_POLICY = 'final'                    # 'final' | 'selected' (--policy)


def _episode_costs(run_dir: Path) -> np.ndarray | None:
    """Per-episode discounted costs of the run's FINAL policy, CRN-ordered.

    Source precedence: posthoc_eval/eval_summary.csv (the final agent), else
    the NEWEST scored interval snapshot (a stand-in: fewer episodes, earlier
    policy) — recorded in _EVAL_SOURCE and reported in the `eval_source`
    column / a warning, so a snapshot stand-in is never mistaken for a final
    result (exp3b-ladder-v2, 2026-09-28: 113 finished runs had only early
    snapshots scored)."""
    candidates = []
    if _POLICY == 'selected':
        # decision #14: the snapshot chosen on validation episodes, scored on
        # the test seed (posthoc_eval(select_on_validation=True))
        candidates.append((run_dir / 'posthoc_eval_selected' / 'eval_summary.csv', 'selected'))
        sj = run_dir / 'selected.json'
        if sj.exists():
            try:
                _sel = json.loads(sj.read_text())
                if _sel.get('provisional'):             # pass killed before the test eval
                    candidates.append((run_dir / 'posthoc_eval' / 'eval_summary.csv',
                                       'posthoc(selection pending)'))
                elif _sel.get('tag') == 'final_val':    # the final agent won selection
                    candidates.append((run_dir / 'posthoc_eval' / 'eval_summary.csv',
                                       'selected=final'))
            except Exception:
                pass
    candidates.append((run_dir / 'posthoc_eval' / 'eval_summary.csv', 'posthoc'))
    snap_root = run_dir / 'snapshots'
    if snap_root.exists():
        snaps = sorted(snap_root.glob('t_*s'),
                       key=lambda d: int(d.name[2:-1]))
        candidates += [(d / 'eval_summary.csv',
                        f'snapshot@{int(d.name[2:-1]) / 3600:.0f}h') for d in reversed(snaps)]
    for p, src in candidates:
        if p.exists():
            rows = list(csv.DictReader(io.open(p, newline='')))
            if rows:
                _EVAL_SOURCE[run_dir.name] = src
                _EVAL_PATH[run_dir.name] = p
                return np.array([float(r['disc_cost']) for r in rows])
    # wrap arms (rollout-on-eval) write only the online per-epoch trace:
    # discount it here (gamma from config.json -> instance file)
    ee = run_dir / 'eval_episodes.csv'
    if ee.exists():
        gamma = 0.97 ** 0.5
        try:
            cfg = json.loads((run_dir / 'config.json').read_text())
            inst = json.loads((_ROOT / cfg['instance']).read_text())
            gamma = float(inst.get('gamma', 0.97)) ** float(inst.get('dt', 0.5))
        except Exception:
            pass
        ep, t, c = [], [], []
        with io.open(ee, newline='') as f:
            rd = csv.reader(f)
            hdr = next(rd)
            ie, it, ic = hdr.index('episode'), hdr.index('t'), hdr.index('cost')
            for row in rd:
                ep.append(int(row[ie])); t.append(int(row[it])); c.append(float(row[ic]))
        if ep:
            _EVAL_SOURCE[run_dir.name] = 'online-trace'
            ep = np.array(ep); t = np.array(t); c = np.array(c)
            T = t.max() + 1
            disc = np.zeros(ep.max() + 1)
            np.add.at(disc, ep, c * gamma ** t)
            full = np.bincount(ep, minlength=len(disc)) == T   # drop truncated
            if not full.any():
                return None
            out = np.full(len(disc), np.nan)      # CRN-indexed; NaN = not evaluated
            out[full] = disc[full]                # (partial runs keep alignment)
            return out
    return None


def _pad(arrs) -> np.ndarray:
    """Stack CRN-indexed cost vectors of unequal length, NaN-padded."""
    n = max(len(a) for a in arrs)
    m = np.full((len(arrs), n), np.nan)
    for i, a in enumerate(arrs):
        m[i, :len(a)] = a
    return m


def _nanmean_rows(arrs) -> np.ndarray:
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmean(_pad(arrs), axis=0)


def _parse_run(run_dir: Path):
    """(instance, arm, seed) from the run dir; config.json wins where present."""
    name = run_dir.name
    seed = None
    m = re.search(r'_s(\d+)$', name)
    if m:
        seed = int(m.group(1))
        name = name[: m.start()]
    cfg_p = run_dir / 'config.json'
    instance = None
    if cfg_p.exists():
        try:
            cfg = json.loads(cfg_p.read_text())
            if seed is None:
                seed = int(cfg.get('seed', 42))
            inst_path = cfg.get('instance', '')
            instance = Path(inst_path).stem.replace('instance_', '')
        except Exception:
            pass
    if seed is None:
        seed = 42
    if instance and name.startswith(instance.replace('exp3_', '') + '_'):
        arm = name[len(instance.replace('exp3_', '')) + 1:]
        instance = instance.replace('exp3_', '')
    elif instance:
        arm = name[len(instance) + 1:] if name.startswith(instance + '_') else name
    else:
        # fall back: longest instance-ish prefix before the arm
        parts = name.split('_')
        instance, arm = parts[0], '_'.join(parts[1:])
    return instance, arm, seed


_SECONDARY_KEYS = ('HT_trials', 'PT_eps_per_h', 'TS_eps_per_h', 'T_eps_per_h',
                   'T_hours', 'critic_bias_pct', 'critic_mae_pct', 'critic_corr',
                   'actor_entropy', 'train_entropy_last', 'critic_ev_last',
                   'renov_per_ep', 'repair_per_ep', 'restrict_per_ep',
                   'mean_closures', 'mean_restricted',
                   # exp4-collapse: epochs per episode with a zone-splitting
                   # asset pair closed at once (policy of record)
                   'pair_hits',
                   # phase-exit probes (post-hoc on the tagged snapshots)
                   'PT_critic_bias_pct', 'PT_critic_corr', 'PT_actor_entropy',
                   'PT_heur_agree', 'PT_mean_cost',
                   'TS_critic_bias_pct', 'TS_critic_corr', 'TS_actor_entropy',
                   'TS_heur_agree', 'TS_mean_cost')


_PAIR_CACHE: dict[str, tuple] = {}   # instance path -> (partner matrix, T)


def _pair_partner_for_run(rd: Path):
    """(partner matrix, decision horizon T) of the run's instance, from the
    graph (env/zone_pairs.py); cached per instance file. None when unavailable."""
    try:
        cfg = json.loads((rd / 'config.json').read_text())
        inst_p = str(cfg['instance'])
        if inst_p not in _PAIR_CACHE:
            inst = json.loads((_ROOT / inst_p).read_text())
            from env.zone_pairs import partner_matrix, zone_splitting_pairs
            from env.network import load_network
            net = load_network(cfg.get('network', 'anaheim'), n_assets=inst['n_assets'],
                               asset_links=inst.get('asset_links'))
            pairs = zone_splitting_pairs(net)
            T = int(round(float(inst['years']) / float(inst['dt'])))
            _PAIR_CACHE[inst_p] = (partner_matrix(pairs, net.n_assets), T)
        return _PAIR_CACHE[inst_p]
    except Exception:
        return None


def _pair_hits_of_run(rd: Path) -> float | None:
    """Mean pair_hits per episode of the policy of record: the column of the
    eval_summary.csv the costs came from, else recounted from the episode
    trace (runs scored before the column existed, e.g. the exp4_arteries control)."""
    p = _EVAL_PATH.get(rd.name)
    if p is not None and p.exists():
        vals = [float(r['pair_hits']) for r in csv.DictReader(io.open(p, newline=''))
                if r.get('pair_hits', '') not in ('', None)]
        if vals:
            return float(np.mean(vals))
    frames = _eval_episode_frames(rd)
    pp = _pair_partner_for_run(rd)
    if not frames or pp is None or 'a' not in frames[0] or 'h' not in frames[0]:
        return None
    from env.zone_pairs import count_pair_hits
    partner, T = pp
    if not partner.any():
        return 0.0
    return float(np.mean([count_pair_hits(fr['h'], fr['a'], partner, T, fr['t'])
                          for fr in frames]))


def _secondary_metrics(inst, arm, seed_dirs: dict, critic_csv: dict) -> dict:
    """Seed-mean secondary metrics for one (instance, arm) cell, from
    per-run artifacts written in-job (phase_timing.json, critic_probe.json,
    training_log.csv, eval episode traces). Missing sources -> blank."""
    acc: dict[str, list] = {k: [] for k in _SECONDARY_KEYS}
    for seed, rd in seed_dirs.items():
        _ph = _pair_hits_of_run(rd)
        if _ph is not None:
            acc['pair_hits'].append(_ph)
        pt = rd / 'phase_timing.json'
        if pt.exists():
            try:
                for ev in json.loads(pt.read_text()):
                    ph = ev.get('phase')
                    if ph == 'HT' and ev.get('n_trials') is not None:
                        acc['HT_trials'].append(float(ev['n_trials']))
                    elif ph in ('PT', 'TS', 'T') and ev.get('eps_per_h') is not None:
                        acc[f'{ph}_eps_per_h'].append(float(ev['eps_per_h']))
                        if ph == 'T':
                            acc['T_hours'].append(
                                (float(ev['end_s']) - float(ev['start_s'])) / 3600.0)
            except Exception:
                pass
        cj = rd / 'critic_probe.json'
        crow = None
        if cj.exists():
            try:
                crow = json.loads(cj.read_text())
            except Exception:
                crow = None
        # a namespace critic_probe.csv recomputed with the fixed probe (has
        # critic_units, 2026-12-08) wins over an in-job JSON from the old probe
        _cc = critic_csv.get((inst, arm, seed))
        if crow is None or (_cc and _cc.get('critic_units') and not crow.get('critic_units')):
            crow = _cc
        if crow:
            for src, dst in (('bias_pct', 'critic_bias_pct'), ('mae_pct', 'critic_mae_pct'),
                             ('pearson', 'critic_corr'), ('actor_entropy', 'actor_entropy'),
                             ('renov_per_ep', 'renov_per_ep'), ('repair_per_ep', 'repair_per_ep'),
                             ('restrict_per_ep', 'restrict_per_ep'),
                             ('mean_closures', 'mean_closures'),
                             ('mean_restricted', 'mean_restricted')):
                v = crow.get(src, '')
                if v not in ('', None):
                    try:
                        acc[dst].append(float(v))
                    except (TypeError, ValueError):
                        pass
        # action mix straight from the eval traces when no probe carried it
        if not acc['renov_per_ep'] or len(acc['renov_per_ep']) < len(seed_dirs):
            frames = _eval_episode_frames(rd)
            if frames:
                st = action_stats(frames)
                for k in ('renov_per_ep', 'repair_per_ep', 'restrict_per_ep',
                          'mean_closures', 'mean_restricted'):
                    if k in st and (not crow or crow.get(k, '') in ('', None)):
                        acc[k].append(float(st[k]))
        pp = rd / 'phase_probes.json'
        if pp.exists():
            try:
                for ev in json.loads(pp.read_text()):
                    ph = ev.get('phase')
                    if ph in ('PT', 'TS'):
                        for src, dst in (('bias_pct', 'critic_bias_pct'),
                                         ('pearson', 'critic_corr'),
                                         ('actor_entropy', 'actor_entropy'),
                                         ('heur_agree', 'heur_agree'),
                                         ('mean_cost', 'mean_cost')):
                            v = ev.get(src, '')
                            if v not in ('', None):
                                acc[f'{ph}_{dst}'].append(float(v))
            except Exception:
                pass
        tl = rd / 'training_log.csv'
        if tl.exists():
            try:
                last = list(csv.DictReader(io.open(tl, newline='')))[-1]
                if last.get('entropy', '') != '':
                    acc['train_entropy_last'].append(float(last['entropy']))
                if last.get('critic_ev', '') != '':
                    acc['critic_ev_last'].append(float(last['critic_ev']))
            except Exception:
                pass
    return {k: (float(np.mean(v)) if v else '') for k, v in acc.items()}


def process(namespace: str, baseline: str | None = None,
            out: str | None = None, cvar_alpha: float = 0.1,
            policy: str = 'final', baseline_from: str | None = None):
    """baseline_from (exp4-collapse): a second namespace whose runs of the
    `baseline` arm serve as the control for cells this namespace lacks (the
    exp4_arteries T runs for exp4_collapse); their eval_source is tagged
    '@<namespace>'."""
    global _POLICY
    if policy not in ('final', 'selected'):
        raise ValueError(f"policy must be 'final' or 'selected', got {policy!r}")
    _POLICY = policy
    _EVAL_SOURCE.clear()
    _EVAL_PATH.clear()
    ns_dir = _ROOT / 'results' / namespace
    if not ns_dir.exists():
        raise SystemExit(f'{ns_dir} does not exist')

    # (instance, arm) -> {seed: per-episode costs}
    cells: dict[tuple[str, str], dict[int, np.ndarray]] = {}
    run_dirs: dict[tuple[str, str], dict[int, Path]] = {}
    skipped = []
    for run_dir in sorted(d for d in ns_dir.iterdir() if d.is_dir()):
        costs = _episode_costs(run_dir)
        if costs is None:
            skipped.append(run_dir.name)
            continue
        instance, arm, seed = _parse_run(run_dir)
        cells.setdefault((instance, arm), {})[seed] = costs
        run_dirs.setdefault((instance, arm), {})[seed] = run_dir
    if baseline_from and baseline:
        b_dir = _ROOT / 'results' / baseline_from
        if not b_dir.exists():
            raise SystemExit(f'--baseline-from: {b_dir} does not exist')
        n_imported = 0
        for run_dir in sorted(d for d in b_dir.iterdir() if d.is_dir()):
            instance, arm, seed = _parse_run(run_dir)
            if arm != baseline or seed in cells.get((instance, arm), {}):
                continue
            costs = _episode_costs(run_dir)
            if costs is None:
                continue
            _EVAL_SOURCE[run_dir.name] = f"{_EVAL_SOURCE.get(run_dir.name, '?')}@{baseline_from}"
            cells.setdefault((instance, arm), {})[seed] = costs
            run_dirs.setdefault((instance, arm), {})[seed] = run_dir
            n_imported += 1
        print(f'baseline {baseline!r}: {n_imported} run(s) imported from results/{baseline_from}')
    # namespace-level critic probe CSV (legacy runs without per-run JSON)
    critic_csv: dict[tuple[str, str, int], dict] = {}
    cp = ns_dir / 'critic_probe.csv'
    if cp.exists():
        for r in csv.DictReader(io.open(cp, newline='')):
            critic_csv[(r['instance'], r['arm'], int(r['seed']))] = r
    if skipped:
        print(f'skipped (no eval_summary): {", ".join(skipped)}')
    _standins = sorted(k for k, v in _EVAL_SOURCE.items() if v.startswith('snapshot'))
    if _standins:
        print(f'WARNING: {len(_standins)} run(s) have NO final-agent evaluation; their '
              f'costs are the newest scored interval snapshot (see eval_source): '
              f'{", ".join(_standins)}')

    rows = []
    # per-instance baseline episode profile (episode-indexed mean over seeds)
    base_profiles: dict[str, np.ndarray] = {}
    if baseline:
        for (inst, arm), seeds in cells.items():
            if arm == baseline:
                base_profiles[inst] = _nanmean_rows(list(seeds.values()))

    for (inst, arm), seeds in sorted(cells.items()):
        per_seed_mean = np.array([np.nanmean(c) for c in seeds.values()])
        n_seeds = len(per_seed_mean)
        mean = float(per_seed_mean.mean())
        seed_std = float(per_seed_mean.std(ddof=1)) if n_seeds > 1 else 0.0
        if n_seeds > 1:
            t = _T975.get(n_seeds - 1, 1.96)
            half = t * seed_std / np.sqrt(n_seeds)
        else:
            half = 0.0
        pooled = np.concatenate([c[~np.isnan(c)] for c in seeds.values()])
        k = max(1, int(len(pooled) * cvar_alpha))
        cvar = float(np.sort(pooled)[-k:].mean())
        d_pct = wp = ''
        n_paired = ''
        bp = base_profiles.get(inst)
        if bp is not None and arm != baseline:
            prof = _nanmean_rows(list(seeds.values()))
            n = min(len(prof), len(bp))
            mask = ~np.isnan(prof[:n]) & ~np.isnan(bp[:n])   # common CRN episodes
            n_paired = int(mask.sum())
            if n_paired:
                delta = prof[:n][mask] - bp[:n][mask]
                d_pct = float(delta.mean() / bp[:n][mask].mean() * 100.0)
                try:
                    from scipy.stats import wilcoxon
                    wp = (float(wilcoxon(delta).pvalue)
                          if n_paired > 1 and np.any(delta != 0) else 1.0)
                except Exception:
                    wp = ''
        _srcs = sorted({_EVAL_SOURCE.get(run_dirs[(inst, arm)][sd].name, '?')
                        for sd in seeds})
        rows.append({
            'instance': inst, 'arm': arm, 'n_seeds': n_seeds,
            'n_episodes_per_seed': min(int((~np.isnan(c)).sum())
                                       for c in seeds.values()),
            'n_paired': n_paired,
            'eval_source': '/'.join(_srcs),
            'seeds': '/'.join(str(s) for s in sorted(seeds)),
            'mean': mean, 'seed_std': seed_std,
            'ci95_lo': mean - half, 'ci95_hi': mean + half,
            'p50': float(np.median(pooled)),
            'p90': float(np.percentile(pooled, 90)),
            f'cvar{int(cvar_alpha*100)}': cvar,
            'd_vs_base_pct': d_pct, 'wilcoxon_p': wp,
            **_secondary_metrics(inst, arm, run_dirs.get((inst, arm), {}),
                                 critic_csv),
        })

    out_p = Path(out) if out else ns_dir / ('summary.csv' if policy == 'final'
                                            else 'summary_selected.csv')
    with io.open(out_p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {out_p} ({len(rows)} cells)')

    fmt2 = '{:14s} {:16s} {:>7s} {:>7s} {:>6s} {:>7s} {:>7s} {:>6s} {:>6s} {:>6s} {:>6s} {:>7s}'
    print('\nsecondary metrics (seed means; blank = not logged for these runs):')
    print(fmt2.format('instance', 'arm', 'T ep/h', 'TS ep/h', 'HT tr', 'V bias%',
                      'V mae%', 'V corr', 'pi H', 'ren/ep', 'closr', 'pairhit'))

    def _f(v, d=1):
        return '' if v in ('', None) else f'{v:.{d}f}'

    for r in rows:
        print(fmt2.format(r['instance'][:14], r['arm'][:16],
                          _f(r.get('T_eps_per_h'), 0), _f(r.get('TS_eps_per_h'), 0),
                          _f(r.get('HT_trials'), 0), _f(r.get('critic_bias_pct')),
                          _f(r.get('critic_mae_pct')), _f(r.get('critic_corr'), 2),
                          _f(r.get('actor_entropy'), 2), _f(r.get('renov_per_ep')),
                          _f(r.get('mean_closures'), 2), _f(r.get('pair_hits'), 2)))

    fmt = '{:16s} {:22s} {:>2s} {:>10s} {:>9s} {:>10s} {:>8s} {:>9s}  {:s}'
    print(fmt.format('instance', 'arm', 'ns', 'mean(M)', 'std(M)',
                     'cvar10(M)', 'd_base%', 'wilcoxon', 'source'))
    for r in rows:
        print(fmt.format(
            r['instance'][:16], r['arm'][:22], str(r['n_seeds']),
            f"{r['mean']/1e6:,.0f}", f"{r['seed_std']/1e6:,.0f}",
            f"{r[f'cvar{int(cvar_alpha*100)}']/1e6:,.0f}",
            (f"{r['d_vs_base_pct']:+.1f}" if r['d_vs_base_pct'] != '' else ''),
            (f"{r['wilcoxon_p']:.3f}" if isinstance(r['wilcoxon_p'], float) else ''),
            ('' if r['eval_source'] == 'posthoc' else r['eval_source'])))
    return rows




# ---------------------------------------------------------------------------
# W8 probes: surrogate held-out accuracy + critic calibration
# ---------------------------------------------------------------------------

def _build_shell(run_dir: Path, null_tap: bool):
    """(env, agent, trainer) rebuilt from the run's own config.json.

    null_tap=True swaps the TAP backend for the critic probe (no solves
    needed); the surrogate probe keeps the real backend so the additive-LUT
    feature column is rebuilt exactly as in training (deterministic TAP =>
    identical features)."""
    from experiments.configs import ExperimentConfig, build_experiment
    raw = json.loads((run_dir / 'config.json').read_text())
    if null_tap:
        raw['tap_backend'] = 'null'
    raw.setdefault('training', {})['posthoc_eval'] = False
    # build_experiment writes <results>/<run_name>/config.json: build the shell under a
    # scratch name so a probe never overwrites the run's own config (2026-11-15: the
    # null_tap shell had rewritten tap_backend in the probed run dirs)
    raw['run_name'] = f"_probe_shell/{run_dir.parent.name}_{run_dir.name}"
    return build_experiment(ExperimentConfig.from_json(json.dumps(raw)))


def _eval_episode_frames(run_dir: Path):
    """Parse eval_episodes.csv -> list of per-episode dicts of arrays. Under
    --policy selected the selected snapshot's trace is preferred (unless the
    final agent won the selection), so the action statistics describe the
    policy of record."""
    cands = []
    if _POLICY == 'selected':
        sel_final = False
        sj = run_dir / 'selected.json'
        if sj.exists():
            try:
                sel_final = json.loads(sj.read_text()).get('tag') == 'final_val'
            except Exception:
                sel_final = False
        if not sel_final:
            cands.append(run_dir / 'posthoc_eval_selected' / 'eval_episodes.csv')
    cands += [run_dir / 'posthoc_eval' / 'eval_episodes.csv',
              run_dir / 'eval_episodes.csv']
    for cand in cands:
        if cand.exists():
            break
    else:
        return None
    # pandas' C parser is ~20x faster than row-wise float() on these wide
    # (5N+ columns x T*episodes rows) traces; csv fallback keeps the
    # dependency optional.
    try:
        import pandas as pd
        df = pd.read_csv(cand)
        hdr = list(df.columns)
        n = sum(1 for h in hdr if h.startswith('d_'))
        out = []
        for e, g in df.groupby('episode', sort=True):
            g = g.sort_values('t')
            fr = {'t': g['t'].to_numpy(dtype=int),
                  'cost': g['cost'].to_numpy(dtype=float)}
            for f_ in ('d', 'h', 'ell', 'n_fail', 'r', 'a'):
                cols = [f'{f_}_{i}' for i in range(n)]
                if cols[0] in df.columns:
                    fr[f_] = g[cols].to_numpy(dtype=float)
            out.append(fr)
        return out
    except ImportError:
        pass
    with io.open(cand, newline='') as f:
        rd = csv.reader(f)
        hdr = next(rd)
        rows = [r for r in rd]
    col = {h: i for i, h in enumerate(hdr)}
    n = sum(1 for h in hdr if h.startswith('d_'))
    eps = {}
    for r in rows:
        e = int(r[col['episode']])
        eps.setdefault(e, []).append(r)
    out = []
    for e in sorted(eps):
        rs = sorted(eps[e], key=lambda r: int(r[col['t']]))
        fr = {'t': np.array([int(r[col['t']]) for r in rs]),
              'cost': np.array([float(r[col['cost']]) for r in rs])}
        for f_ in ('d', 'h', 'ell', 'n_fail', 'r', 'a'):
            key0 = f'{f_}_0'
            if key0 in col:
                fr[f_] = np.array([[float(r[col[f'{f_}_{i}']]) for i in range(n)]
                                   for r in rs])
        out.append(fr)
    return out


def probe_surrogate_one(ts, max_solves: int = 1000,
                        fallback_kappas=None) -> dict:
    """Per-run core: raw F2 predictions vs exact TAP on the most-demanded
    UNLABELED closure configs from the surrogate's own demand tracker
    (fallback_kappas used when the tracker is empty). Works on a live
    surrogate (in-job, run.py) or a .load()ed one (local). Needs ts._exact."""
    if not ts.fitted:
        return {'n_labels': ts.n_labels, 'n_probe': 0, 'bias_pct': '',
                'mape_pct': '', 'spearman': '', 'note': 'not fitted'}
    reqs = getattr(ts, '_requests', {})
    order_bits = getattr(ts, '_ORDER_BITS')
    ranked = sorted(reqs.items(), key=lambda kv: -(kv[1] >> order_bits))
    kappas = [np.frombuffer(k, dtype=np.uint8) for k, _ in ranked
              if k not in ts._labels]
    if not kappas and fallback_kappas is not None:
        kappas = [k for k in fallback_kappas if k.tobytes() not in ts._labels]
    kappas = kappas[:max_solves]
    if not kappas:
        return {'n_labels': ts.n_labels, 'n_probe': 0, 'bias_pct': '',
                'mape_pct': '', 'spearman': '', 'note': 'no held-out configs'}
    K = np.stack(kappas)
    pred = ts.predict_evh(K)
    assert ts._exact is not None, 'probe needs the exact travel model wired'
    truth = np.array([ts._exact.evh_from_config(k) for k in K])
    eps_ = np.maximum(np.abs(truth), 1e-9)
    bias = float(100.0 * (pred - truth).mean() / max(truth.mean(), 1e-9))
    mape = float(100.0 * np.mean(np.abs(pred - truth) / eps_))
    try:
        from scipy.stats import spearmanr
        rho = float(spearmanr(pred, truth).statistic)
    except Exception:
        rho = ''
    return {'n_labels': ts.n_labels, 'n_probe': len(K), 'bias_pct': bias,
            'mape_pct': mape, 'spearman': rho, 'note': ''}


def action_stats(frames) -> dict:
    """Actor behaviour on the eval episodes (data-only, no agent needed):
    renovate / repair / restrict decisions per episode, mean concurrent
    closures (assets under renovation) and restrictions per epoch."""
    from env.mdp import InfraEnv
    if not frames or 'a' not in frames[0]:
        return {}
    ren = rep_ = res = clos = restr = 0.0
    n_ep = len(frames)
    n_epochs = 0
    for fr in frames:
        a = fr['a']
        ren += float((a == InfraEnv.ACTION_RENOVATE).sum())
        rep_ += float((a == InfraEnv.ACTION_REPAIR).sum())
        res += float((a == InfraEnv.ACTION_RESTRICT).sum())
        if 'h' in fr:
            clos += float((fr['h'] > 0).sum(axis=1).sum())
        if 'ell' in fr:
            restr += float((fr['ell'] > 0).sum(axis=1).sum())
        n_epochs += len(fr['t'])
    return {'renov_per_ep': ren / n_ep, 'repair_per_ep': rep_ / n_ep,
            'restrict_per_ep': res / n_ep,
            'mean_closures': clos / max(n_epochs, 1),
            'mean_restricted': restr / max(n_epochs, 1)}


def actor_entropy(agent, frames) -> float | None:
    """Mean per-asset entropy (nats) of the stochastic policy on the eval
    states — the actor's residual uncertainty after training (0 = fully
    deterministic per asset; ln 4 = uniform over the 4 actions)."""
    from env.mdp import State
    if not hasattr(agent, 'actor') or not hasattr(agent, '_state_to_tensor'):
        return None
    import torch
    ents = []
    with torch.no_grad():
        if hasattr(agent, 'log_probs_and_entropy') and 'a' in frames[0]:
            # actor-agnostic (the AR actor has no prefix-free forward): the
            # entropy of the sampling distribution along the recorded actions,
            # per asset, in chunks of states
            N = int(agent.n_assets)
            X, A, M = [], [], []
            for fr in frames:
                for j in range(len(fr['t'])):
                    st = State(d=fr['d'][j], h=fr['h'][j], ell=fr['ell'][j],
                               r=fr['r'][j], n_fail=fr['n_fail'][j], t=int(fr['t'][j]))
                    a = np.asarray(fr['a'][j]).astype(int)
                    X.append(agent._state_to_tensor(st)); A.append(a)
                    M.append(agent.mask_for_action(st, a))
            for lo in range(0, len(X), 512):
                xs = torch.cat(X[lo:lo + 512])
                aa = torch.as_tensor(np.stack(A[lo:lo + 512]), dtype=torch.long)
                mm = torch.as_tensor(np.stack(M[lo:lo + 512]))
                _lp, ent = agent.log_probs_and_entropy(xs, aa, mm)
                ents.extend((ent / N).tolist())
            return float(np.mean(ents)) if ents else None
        for fr in frames:
            for j in range(len(fr['t'])):
                st = State(d=fr['d'][j], h=fr['h'][j], ell=fr['ell'][j],
                           r=fr['r'][j], n_fail=fr['n_fail'][j],
                           t=int(fr['t'][j]))
                logits = agent.actor.forward(agent._state_to_tensor(st))[0]
                mask = torch.as_tensor(agent._env.feasible_actions(st))
                logits = logits.masked_fill(~mask, -1e9)
                logp = torch.log_softmax(logits, dim=-1)
                ents.append(float(-(logp.exp() * logp).sum(dim=-1).mean()))
    return float(np.mean(ents)) if ents else None


def agent_probe(agent, env, episodes, heuristic=None, gamma=None) -> dict:
    """One-stop probe of an agent on evaluate()'s episode records: critic
    bias/MAE/corr + actor entropy + action mix (probe_critic_one) and, when a
    BC-target heuristic is given, agreement with it (overall and on the
    heuristic's acting decisions). Used post-hoc per snapshot and in-job."""
    from training.ppo_trainer import _episodes_to_frames
    frames = _episodes_to_frames(episodes)
    if not frames:
        return {}
    g = gamma if gamma is not None else env.config.gamma
    if hasattr(agent, 'predict_value'):
        m = probe_critic_one(agent, g, frames)
    else:
        m = action_stats(frames)
    if heuristic is not None:
        agree = agree_act = n_all = n_act = 0
        for ep in episodes:
            for step in ep:
                st = step['state']
                a_pi = np.asarray(step['action'])
                a_h = np.asarray(heuristic.act(st))
                eq = (a_pi == a_h)
                agree += int(eq.sum()); n_all += eq.size
                acting = a_h > 0
                agree_act += int((eq & acting).sum()); n_act += int(acting.sum())
        m['heur_agree'] = agree / max(n_all, 1)
        m['heur_agree_acting'] = agree_act / max(n_act, 1)
    return m


def _critic_step_reward(agent, st, a, cost: float) -> float:
    """One step's reward in the units the critic is trained on: the sum of the
    component rewards for the per-asset critic (critic_mode 'asset': -cost /
    comp_cost_scale, PADC_TSYM's symlog travel included), else the agent's training
    reward (-symlog(cost / cost_scale) under the symlog transform, -cost otherwise;
    risk shaping included). Agents without these hooks: -cost (euros)."""
    if getattr(agent, 'critic_mode', None) == 'asset' and hasattr(agent, 'cost_components'):
        return float(np.sum(agent.cost_components(st, a, cost)))
    if hasattr(agent, 'training_reward'):
        return float(agent.training_reward(st, a, cost))
    return -float(cost)


def probe_critic_one(agent, gamma: float, frames) -> dict:
    """Per-run core: expected future cost -V(s_t) vs the realized discounted future
    cost over every eval-episode state, both in the CRITIC'S OWN units (the reward it
    is trained on). Until 2026-12-08 the realized side was in raw euros while V is in
    training-reward units (symlog or cost / comp_cost_scale), so bias read -100 % and
    MAE 100 % for every run; only the (scale-free) correlation was meaningful.
    `critic_units` records the units: 'eur', 'eur/comp_cost_scale' or
    'symlog_reward'. `agent` must expose predict_value (PPO); `frames` from
    _eval_episode_frames (each frame needs the action column 'a')."""
    from env.mdp import State
    exp_all, real_all, t_all = [], [], []
    T = None
    for fr in frames:
        c = fr['cost']
        T = len(c)
        states = [State(d=fr['d'][j], h=fr['h'][j], ell=fr['ell'][j],
                        r=fr['r'][j], n_fail=fr['n_fail'][j], t=int(fr['t'][j]))
                  for j in range(T)]
        acts = fr.get('a')
        rew = np.array([(_critic_step_reward(agent, states[j],
                                             acts[j].astype(int) if acts is not None else None,
                                             c[j]) if acts is not None else -float(c[j]))
                        for j in range(T)])
        real = np.zeros(T)
        acc = 0.0
        for j in range(T - 1, -1, -1):
            acc = -rew[j] + gamma * acc          # realized future cost in critic units
            real[j] = acc
        for j in range(T):
            exp_all.append(-agent.predict_value(states[j]))
            real_all.append(real[j])
            t_all.append(int(fr['t'][j]))
    e = np.array(exp_all); r_ = np.array(real_all); t_ = np.array(t_all)
    mr = max(float(r_.mean()), 1e-9)
    half = (T or 2) // 2
    if getattr(agent, 'critic_mode', None) == 'asset':
        units = 'eur/comp_cost_scale'
    elif getattr(agent, 'reward_transform', 'none') == 'symlog':
        units = 'symlog_reward'
    else:
        units = 'eur'
    out = {'n_states': len(e), 'critic_units': units,
           'bias_pct': float(100.0 * (e - r_).mean() / mr),
           'mae_pct': float(100.0 * np.abs(e - r_).mean() / mr),
           'pearson': (float(np.corrcoef(e, r_)[0, 1]) if len(e) > 2 else ''),
           'bias_pct_1st_half': float(100.0 * (e[t_ < half] - r_[t_ < half]).mean() / mr),
           'bias_pct_2nd_half': float(100.0 * (e[t_ >= half] - r_[t_ >= half]).mean() / mr)}
    # actor-side metrics on the same states (policy entropy + action mix)
    ae = actor_entropy(agent, frames)
    if ae is not None:
        out['actor_entropy'] = ae
    out.update(action_stats(frames))
    return out


def probe_surrogate(namespace: str, max_solves: int = 1000,
                    out: str | None = None):
    """Held-out surrogate accuracy per run: raw F2 predictions vs exact TAP on
    the most-demanded UNLABELED closure configs from the run's own demand
    tracker (fallback: configs visited in the eval episodes). Bias and
    accuracy in extra-veh-hours space (cost is a fixed positive multiple, so
    relative metrics are identical)."""
    ns_dir = _ROOT / 'results' / namespace
    rows = []
    shells: dict[str, tuple] = {}
    for run_dir in sorted(d for d in ns_dir.iterdir() if d.is_dir()):
        pkl = run_dir / 'travel_surrogate.pkl'
        if not pkl.exists():
            continue
        instance, arm, seed = _parse_run(run_dir)
        injob = run_dir / 'surrogate_probe.json'
        if injob.exists():                      # computed on-node by run.py
            m = json.loads(injob.read_text())
            m.setdefault('note', '')
            rows.append({'instance': instance, 'arm': arm, 'seed': seed,
                         **{k: m.get(k, '') for k in
                            ('n_labels', 'n_probe', 'bias_pct', 'mape_pct',
                             'spearman', 'note')}, 'source': 'in-job'})
            print(f'  {run_dir.name}: in-job probe -> {m}')
            continue
        cfg = json.loads((run_dir / 'config.json').read_text())
        key = cfg['instance']
        if key not in shells:
            print(f'[probe-surrogate] building shell for {key} '
                  f'(TAP + additive LUT)...')
            env, agent, trainer = _build_shell(run_dir, null_tap=False)
            shells[key] = (env, trainer)
        env, trainer = shells[key]
        ts = getattr(trainer, 'travel_surrogate', None)
        if ts is None:
            print(f'  {run_dir.name}: config has no surrogate block — skipped')
            continue
        ts.load(str(pkl))
        # fallback held-out set: closure configs visited in the eval episodes
        fb = []
        frames = _eval_episode_frames(run_dir) or []
        seen = {}
        for fr in frames:
            if 'h' not in fr or 'ell' not in fr:
                break
            for j in range(len(fr['t'])):
                kap = ((fr['h'][j] > 0) * 2 + ((fr['ell'][j] > 0) &
                       (fr['h'][j] <= 0)) * 1).astype(np.uint8)
                if kap.any():
                    seen.setdefault(kap.tobytes(), kap)
        fb = list(seen.values())
        m = probe_surrogate_one(ts, max_solves, fallback_kappas=fb)
        rows.append({'instance': instance, 'arm': arm, 'seed': seed, **m,
                     'source': 'local'})
        print(f'  {run_dir.name}: {m}')
    if rows:
        out_p = Path(out) if out else ns_dir / 'surrogate_probe.csv'
        with io.open(out_p, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f'wrote {out_p} ({len(rows)} runs)')
    else:
        print('probe-surrogate: no runs with travel_surrogate.pkl found')
    return rows


def probe_critic(namespace: str, out: str | None = None, recompute: bool = False):
    """Critic calibration on the eval episodes: expected future cost
    (-V(s_t), raw euro units) vs realized discounted future cost, per state
    of every eval episode. Reports bias (signed, % of mean realized), MAE%,
    Pearson correlation, and the first-/second-half-of-horizon bias split."""
    ns_dir = _ROOT / 'results' / namespace
    rows = []
    shells: dict[str, tuple] = {}
    for run_dir in sorted(d for d in ns_dir.iterdir() if d.is_dir()):
        if not (run_dir / 'agent' / 'ppo_critic.pt').exists():
            continue
        frames = _eval_episode_frames(run_dir)
        if not frames or 'r' not in frames[0] or 'n_fail' not in frames[0]:
            continue
        instance, arm, seed = _parse_run(run_dir)
        injob = run_dir / 'critic_probe.json'
        if injob.exists() and not recompute:    # computed on-node by run.py
            m = json.loads(injob.read_text())
            rows.append({'instance': instance, 'arm': arm, 'seed': seed,
                         **{k: m.get(k, '') for k in
                            ('n_states', 'bias_pct', 'mae_pct', 'pearson',
                             'bias_pct_1st_half', 'bias_pct_2nd_half')},
                         'source': 'in-job'})
            print(f'  {run_dir.name}: in-job probe -> {m}')
            continue
        cfg = json.loads((run_dir / 'config.json').read_text())
        # one shell per (instance, agent spec): arms differ in actor/critic architecture
        key = (cfg['instance'], json.dumps(cfg['agent'], sort_keys=True))
        if key not in shells:
            shells[key] = _build_shell(run_dir, null_tap=True)
        env, agent, trainer = shells[key]
        agent_dir = run_dir / 'agent'
        if _POLICY == 'selected' and (run_dir / 'selected.json').exists():
            # the frames are the selected snapshot's trace: probe that snapshot's critic
            _sel = json.loads((run_dir / 'selected.json').read_text())
            if _sel.get('tag') != 'final_val' and _sel.get('agent_path'):
                agent_dir = _ROOT / _sel['agent_path']
        agent.load(str(agent_dir))
        m = probe_critic_one(agent, env.config.gamma, frames)
        rows.append({'instance': instance, 'arm': arm, 'seed': seed, **m,
                     'source': 'local'})
        print(f'  {run_dir.name}: {m}')
    if rows:
        out_p = Path(out) if out else ns_dir / 'critic_probe.csv'
        with io.open(out_p, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f'wrote {out_p} ({len(rows)} runs)')
    else:
        print('probe-critic: no PPO runs with eval episode traces found')
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--namespace', required=True, help='results/<namespace> to walk')
    ap.add_argument('--baseline', default=None,
                    help='arm name for paired-delta columns (e.g. T)')
    ap.add_argument('--out', default=None, help='output CSV (default results/<ns>/summary.csv)')
    ap.add_argument('--cvar-alpha', type=float, default=0.1)
    ap.add_argument('--policy', default='final', choices=('final', 'selected'),
                    help="which reported policy: the final agent (posthoc_eval/) or the "
                         "snapshot selected on validation episodes (posthoc_eval_selected/, "
                         "decision #14); output summary_selected.csv for the latter")
    ap.add_argument('--probe-surrogate', action='store_true',
                    help='held-out F2-vs-exact accuracy per run with a saved '
                         'travel_surrogate.pkl (writes surrogate_probe.csv)')
    ap.add_argument('--probe-solves', type=int, default=1000,
                    help='max exact TAP solves per run for --probe-surrogate')
    ap.add_argument('--probe-critic', action='store_true',
                    help='critic calibration (expected vs realized future '
                         'cost) per PPO run (writes critic_probe.csv)')
    ap.add_argument('--probe-critic-recompute', action='store_true',
                    help='with --probe-critic: ignore in-job critic_probe.json (written by the '
                         'pre-2026-12-08 probe, euros vs reward units) and recompute locally')
    ap.add_argument('--baseline-from', default=None,
                    help='second namespace whose runs of the --baseline arm serve as '
                         'the control for cells this namespace lacks (exp4-collapse: '
                         '--baseline T --baseline-from exp4_arteries)')
    a = ap.parse_args()
    process(a.namespace, baseline=a.baseline, out=a.out, cvar_alpha=a.cvar_alpha,
            policy=a.policy, baseline_from=a.baseline_from)
    if a.probe_surrogate:
        probe_surrogate(a.namespace, max_solves=a.probe_solves)
    if a.probe_critic:
        probe_critic(a.namespace, recompute=a.probe_critic_recompute)
        if a.probe_critic_recompute:        # re-emit the summary with the fixed probe values
            process(a.namespace, baseline=a.baseline, out=a.out, cvar_alpha=a.cvar_alpha,
                    policy=a.policy, baseline_from=a.baseline_from)


if __name__ == '__main__':
    main()
