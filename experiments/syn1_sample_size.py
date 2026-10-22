"""How many evaluation episodes does syn1 need? Sequential answer from the first wave.

The syn1 GA runs are paired: episode k is the same degradation realization in every arm
(shared CRN, eval_seed 42), and all re-optimizing arms of an instance start from the same
shared t=0 plan. The quantity that sets the sample size is therefore not the spread of the
episode costs but the spread of the PAIRED DIFFERENCES between arms, which the first wave
(16 episodes) estimates. For each instance this script computes, for every P/E arm vs the
static arm S (50 episodes, cheap) and for the best arm vs the runner-up:

    mean paired difference, its SD, the 95 % half-width at the current n, and
    n_precision = (t * SD / (rel * mean_cost_S))^2   (half-width <= rel of the S cost)
    n_sign      = (t * SD / |mean diff|)^2            (enough to tell the sign)

and recommends the total episodes per instance, rounded up to whole 16-episode waves and
capped. Adding episodes = regenerate with a larger --episodes and re-dispatch the same
registry entries: episodes already in eval_episodes.csv are skipped (Trainer.evaluate resume).
The replicate t=0 solves (results/syn1_init/*_seed*.json) report the GA's own run-to-run
spread of the planned cost, for comparison with the episode-to-episode spread.

Run:  python experiments/syn1_sample_size.py [--rel 0.01] [--max-episodes 64]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WAVE = 16


def _t95(dof: int) -> float:
    from scipy.stats import t
    return float(t.ppf(0.975, max(dof, 1)))


def episode_costs(run_dir: Path, gamma: float) -> dict[int, float]:
    """{episode: discounted total cost} from a run's eval_episodes.csv."""
    p = run_dir / 'eval_episodes.csv'
    if not p.exists():
        return {}
    acc: dict[int, float] = {}
    with open(p, newline='') as f:
        for r in csv.DictReader(f):
            ep, t = int(r['episode']), int(r['t'])
            acc[ep] = acc.get(ep, 0.0) + gamma ** t * float(r['cost'])
    return acc


def paired(a: dict[int, float], b: dict[int, float]) -> np.ndarray:
    common = sorted(set(a) & set(b))
    return np.array([a[k] - b[k] for k in common])


def n_needed(sd: float, target_halfwidth: float, n_now: int = 0, cap: int = 10 ** 6) -> int:
    """Smallest n >= 2 with t_{0.975, n-1} * sd / sqrt(n) <= target. The half-width is
    decreasing in n, so a doubling + bisection search is exact (a fixed-point iteration
    on n = (t sd / target)^2 oscillates: t_{1} = 12.7 at n = 2)."""
    if target_halfwidth <= 0 or not np.isfinite(sd):
        return cap
    ok = lambda n: _t95(n - 1) * sd / math.sqrt(n) <= target_halfwidth    # noqa: E731
    if ok(2):
        return 2
    hi = 4
    while not ok(hi):
        if hi >= cap:
            return cap
        hi *= 2
    lo = hi // 2                          # ok(lo) is False, ok(hi) is True
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def assess(costs: dict[str, dict[int, float]], static: str = 'S', rel: float = 0.01) -> dict:
    """Per-instance assessment from {arm: {episode: cost}}."""
    s = costs.get(static, {})
    mean_s = float(np.mean(list(s.values()))) if s else float('nan')
    rows, n_prec, n_sign = [], [], []
    for arm, c in costs.items():
        if arm == static or not c:
            continue
        d = paired(c, s)
        if len(d) < 2:
            continue
        sd = float(d.std(ddof=1))
        hw = _t95(len(d) - 1) * sd / math.sqrt(len(d))
        rows.append({'arm': arm, 'n': len(d), 'mean_diff': float(d.mean()), 'sd_diff': sd,
                     'halfwidth': hw, 'rel_mean_diff': float(d.mean()) / mean_s})
        n_prec.append(n_needed(sd, rel * mean_s, len(d)))
        n_sign.append(n_needed(sd, abs(float(d.mean())), len(d)))
    # ranking resolution: best vs runner-up among the re-optimizing arms
    means = sorted(((np.mean(list(c.values())), a) for a, c in costs.items()
                    if a != static and c), key=lambda x: x[0])
    top2 = None
    if len(means) >= 2:
        d = paired(costs[means[0][1]], costs[means[1][1]])
        if len(d) >= 2:
            sd = float(d.std(ddof=1))
            top2 = {'best': means[0][1], 'runner_up': means[1][1], 'n': len(d),
                    'mean_diff': float(d.mean()), 'sd_diff': sd,
                    'n_sign': n_needed(sd, abs(float(d.mean())), len(d))}
    return {'mean_cost_S': mean_s,
            'sd_cost_S': float(np.std(list(s.values()), ddof=1)) if len(s) > 1 else float('nan'),
            'arms': rows,
            'n_precision_median': int(np.median(n_prec)) if n_prec else None,
            'n_precision_max': int(max(n_prec)) if n_prec else None,
            'n_sign_median': int(np.median(n_sign)) if n_sign else None,
            'top2': top2}


def recommend(a: dict, max_episodes: int = 64) -> int:
    need = a['n_precision_median'] or WAVE
    return int(min(max_episodes, WAVE * math.ceil(need / WAVE)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--namespace', default='syn1')
    ap.add_argument('--rel', type=float, default=0.01,
                    help='target 95%% half-width of an arm-vs-S difference, as a fraction of S cost')
    ap.add_argument('--max-episodes', type=int, default=64)
    a = ap.parse_args(argv)
    res_root = ROOT / 'results' / a.namespace
    sys.path.insert(0, str(ROOT / 'configs'))            # configs/ is not a package
    from gen_synthesis_batch import instances
    out = {}
    print(f"{'instance':24s} {'S mean':>9s} {'S sd':>8s} {'arms':>4s} {'sd(diff) med':>12s} "
          f"{'n@{:.0%}'.format(a.rel):>7s} {'n sign':>6s}  best vs 2nd (n sign)   -> episodes")
    for inst in instances():
        short = inst.replace('syn_', '')
        spec = json.loads((ROOT / 'instances' / 'synthesis' / f'instance_{inst}.json').read_text())
        gamma = float(spec['gamma']) ** float(spec['dt'])     # per-epoch, as the env discounts
        costs = {p.name[len(short) + 1:]: episode_costs(p, gamma)
                 for p in sorted(res_root.glob(f'{short}_*')) if p.is_dir()}
        if not costs.get('S'):
            print(f'{short:24s} (no S results yet)')
            continue
        r = assess(costs, rel=a.rel)
        rec = recommend(r, a.max_episodes)
        out[short] = {**r, 'recommended_episodes': rec}
        sds = [x['sd_diff'] for x in r['arms']]
        t2 = r['top2']
        print(f"{short:24s} {r['mean_cost_S'] / 1e9:8.2f}B {r['sd_cost_S'] / 1e9:7.2f}B {len(sds):4d} "
              f"{(np.median(sds) / 1e9 if sds else float('nan')):11.3f}B {r['n_precision_median'] or 0:7d} "
              f"{r['n_sign_median'] or 0:6d}  "
              + (f"{t2['best']}>{t2['runner_up']} ({t2['n_sign']})" if t2 else '-').ljust(22)
              + f" -> {rec}")
    # GA t=0 run-to-run spread from the replicate solves
    init_dir = ROOT / 'results' / f'{a.namespace}_init'
    reps: dict[str, list[float]] = {}
    for p in sorted(init_dir.glob('*.json')):
        stem = p.stem.split('_seed')[0]
        reps.setdefault(stem, []).append(json.loads(p.read_text()).get('plan_cost'))
    for stem, v in reps.items():
        v = [x for x in v if x is not None]
        if len(v) > 1:
            print(f"t=0 replicates {stem}: planned cost {np.mean(v) / 1e9:.3f}B, "
                  f"spread (sd) {np.std(v, ddof=1) / 1e9:.3f}B over {len(v)} seeds")
    (res_root / 'sample_size.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
