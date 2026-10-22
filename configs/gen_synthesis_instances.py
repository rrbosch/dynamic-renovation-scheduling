"""Synthesis-paper instance ladders — lifespan-CV as the single uncertainty knob.

For every Exp-3 Anaheim base instance (gamma-Wiener, `instances/instance_exp3_ana{N}.json`)
this writes 2 x len(CV_TARGETS) instances that are IDENTICAL to the base (assets, lengths,
costs, d_init, renovation rates, horizon, ...) except for the degradation block:

  gamma  — (alpha0, beta) solved jointly so that the DISCRETE-TIME pristine lifespan
           (first half-year epoch k with d_k >= 1, d_k ~ Gamma(alpha0*k*dt, beta)) has
           mean == e_fail and CV == target. Plain beta/alpha0 = e_fail would let the mean
           drift by ~0.6 yr across the ladder (the half-epoch overshoot shrinks as the
           process becomes deterministic), which would confound the comparison.
  markov — dynamics='markov', hazard='geometric' with the fixed normalized-condition
           hazard curve p(1)/p(0) = HAZARD_RATIO (8 = the legacy 4-state doubling ladder),
           state count K chosen as the integer whose pristine-lifespan CV is nearest the
           target (the chain's mean is e_fail exactly by construction of the table). d_init
           is NOT snapped: the env, the clairvoyant and the GA planner all handle an
           off-grid start exactly, so the markov twin shares the gamma twin's d_init.

Lifespan CV is the paper's alpha axis (decisions D18/D19): 0.5, 0.3, 0.2, 0.1, 0.05.
Instance `det_blend` stays 0 in every file — the true dynamics are set by the parameters.

Everything outside the degradation block is copied verbatim, so the ladders share the
base's cost model: since 2026-09-29 that includes the per-asset closure-anchored risk
base (`risk_base_per_asset` + `risk_rule`, RL-paper decision #15, written by
experiments/apply_risk_rule.py) and traffic_cost_factor 10 on the artery asset sets
(decision #16). The risk rule depends only on costs, lengths, renovation rates and the
network, never on degradation, so the copied values are exact for every rung — no
need to rerun apply_risk_rule.py on the ladder files.

Run:   python configs/gen_synthesis_instances.py [--sizes 20 40] [--check] [--base-dir DIR]
       Barcelona (D27): --sizes 20 --base-pattern 'instance_bcn{n}.json' --prefix bcn
Writes instances/synthesis/instance_syn_{ana|bcn}{N}_{gamma|markov}_cv{NN}.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from pathlib import Path

import numpy as np
from scipy.special import gammainc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from env.degradation import markov_hazard_table  # noqa: E402

CV_TARGETS = (0.5, 0.3, 0.2, 0.1, 0.05)
HAZARD_RATIO = 8.0            # p(1)/p(0): the legacy 4-state doubling ladder's end-to-end ratio
SIZES = (20, 40, 80, 150)
OUT_SUBDIR = 'synthesis'


# ---------------------------------------------------------------------------
# Gamma: discrete-time pristine lifespan statistics and joint calibration
# ---------------------------------------------------------------------------

def gamma_lifespan_stats(alpha0: float, beta: float, dt: float, e_fail_hint: float):
    """(mean_years, cv) of T = first epoch k >= 1 with d_k >= d_fail = 1,
    d_k ~ Gamma(alpha0*k*dt, rate beta), from a pristine asset without restriction.
    P(T > k) = P(d_k < 1) = gammainc(alpha0*k*dt, beta)."""
    # The mean lifespan is ~beta/alpha0; scan far enough for the tail to vanish
    # (the calibration brackets probe alpha0 far from the hint, so grow adaptively).
    kmax = int(np.ceil(8.0 * max(e_fail_hint, beta / alpha0) / dt)) + 50
    for _ in range(12):
        k = np.arange(kmax, dtype=float)
        surv = gammainc(np.maximum(alpha0 * k * dt, 1e-300), beta)
        surv[0] = 1.0
        if surv[-1] <= 1e-14:
            break
        kmax *= 2
    else:
        raise RuntimeError("lifespan tail not exhausted; enlarge kmax")
    m1 = float(np.sum(surv))                      # E[T] in epochs
    m2 = float(np.sum((2.0 * k + 1.0) * surv))    # E[T^2]
    var = max(m2 - m1 * m1, 0.0)
    return m1 * dt, float(np.sqrt(var) / m1)


def _bisect(f, lo, hi, tol=1e-12, iters=300):
    """Root of a monotone-decreasing f on [lo, hi] with f(lo) > 0 > f(hi)."""
    flo, fhi = f(lo), f(hi)
    if not (flo > 0 > fhi):
        raise ValueError(f"bracket does not straddle the root: f({lo})={flo}, f({hi})={fhi}")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * max(1.0, abs(hi)):
            break
    return 0.5 * (lo + hi)


def _bisect_widening(f, lo, hi, tol=1e-12, widen=10.0, tries=4):
    """_bisect with a geometric bracket widening when the initial guess misses."""
    for _ in range(tries):
        try:
            return _bisect(f, lo, hi, tol=tol)
        except ValueError:
            lo, hi = lo / widen, hi * widen
    raise ValueError("no bracket found")


def calibrate_gamma(target_cv: float, e_fail: float, dt: float):
    """(alpha0, beta) with discrete-time mean lifespan == e_fail and CV == target_cv.

    Brackets start from the continuous-time approximations alpha0 ~ beta/e_fail
    and CV ~ 1/sqrt(beta) and widen only if needed (keeps the lifespan scans short)."""
    def alpha_for_mean(beta):
        # mean decreases in alpha0
        return _bisect_widening(lambda a: gamma_lifespan_stats(a, beta, dt, e_fail)[0] - e_fail,
                                0.7 * beta / e_fail, 1.5 * beta / e_fail)

    def cv_gap(beta):
        # cv decreases in beta (more increments per lifetime)
        return gamma_lifespan_stats(alpha_for_mean(beta), beta, dt, e_fail)[1] - target_cv

    beta_guess = (0.94 / target_cv) ** 2
    beta = _bisect_widening(cv_gap, 0.3 * beta_guess, 3.0 * beta_guess, tol=1e-10, widen=5.0)
    alpha0 = alpha_for_mean(beta)
    mean, cv = gamma_lifespan_stats(alpha0, beta, dt, e_fail)
    return alpha0, beta, mean, cv


# ---------------------------------------------------------------------------
# Markov: state count from the target CV
# ---------------------------------------------------------------------------

def markov_lifespan_cv(K: int, e_fail: float, dt: float, ratio: float = HAZARD_RATIO) -> float:
    """CV of the pristine lifespan (sum of K geometric sojourns) for the geometric table."""
    p = markov_hazard_table(K, dt, e_fail, 'geometric', ratio)
    mean = float(np.sum(1.0 / p))
    var = float(np.sum((1.0 - p) / p ** 2))
    return float(np.sqrt(var) / mean)


def choose_markov_states(target_cv: float, e_fail: float, dt: float,
                         ratio: float = HAZARD_RATIO) -> tuple[int, float]:
    """Integer K in [2, e_fail/dt] whose lifespan CV is nearest the target."""
    k_max = int(np.floor(e_fail / dt + 1e-9))
    best = None
    for K in range(2, k_max + 1):
        cv = markov_lifespan_cv(K, e_fail, dt, ratio)
        if best is None or abs(cv - target_cv) < abs(best[1] - target_cv):
            best = (K, cv)
    return best


# ---------------------------------------------------------------------------
# Instance assembly
# ---------------------------------------------------------------------------

def _cv_tag(cv: float) -> str:
    return f"cv{int(round(cv * 100)):02d}"


def build_ladder(base: dict, base_name: str, targets=CV_TARGETS, ratio=HAZARD_RATIO,
                 base_sha256: str | None = None, prefix: str = 'ana'):
    """Return {file_stem: instance_dict} for the gamma and markov ladders of one base."""
    n = int(base['n_assets'])
    dt = float(base['dt'])
    e_fail = float(np.asarray(base['beta'])[0] / np.asarray(base['alpha0'])[0])
    out = {}
    for cv_t in targets:
        tag = _cv_tag(cv_t)
        common = {k: v for k, v in base.items()
                  if k not in ('alpha0', 'beta', 'dynamics', 'markov_hazard',
                               'markov_n_states', 'markov_hazard_ratio', 'det_blend',
                               'instance_id', 'comments')}
        base_comments = dict(base.get('comments', {}))
        provenance = {'base_instance': base_name, 'base_instance_id': base.get('instance_id'),
                      'base_sha256': base_sha256,
                      'cost_model': ('per-asset risk base (decision #15)'
                                     if base.get('risk_base_per_asset') is not None
                                     else 'scalar risk base')}

        a0, b, mean_g, cv_g = calibrate_gamma(cv_t, e_fail, dt)
        gamma_inst = dict(common)
        gamma_inst.update({
            'alpha0': [a0] * n, 'beta': [b] * n,
            'dynamics': 'gamma_wiener',
            'instance_id': str(uuid.uuid4()),
            'comments': {**base_comments, 'synthesis': {
                'suite': 'synthesis ladder (D18/D19): lifespan CV as the alpha axis',
                **provenance,
                'family': 'gamma', 'target_cv': cv_t,
                'achieved_cv': cv_g, 'achieved_mean_lifespan_years': mean_g,
                'e_fail_target_years': e_fail, 'beta_over_alpha0': b / a0,
                'calibration': 'discrete-time first passage on the epoch grid, '
                               'mean and CV solved jointly',
                'd_init_shared_with_twin': True,
            }},
        })
        out[f"instance_syn_{prefix}{n}_gamma_{tag}"] = gamma_inst

        K, cv_m = choose_markov_states(cv_t, e_fail, dt, ratio)
        tab = markov_hazard_table(K, dt, e_fail, 'geometric', ratio)
        markov_inst = dict(common)
        markov_inst.update({
            'alpha0': list(base['alpha0']), 'beta': list(base['beta']),   # encode e_fail only
            'dynamics': 'markov', 'markov_hazard': 'geometric',
            'markov_hazard_ratio': ratio, 'markov_n_states': K,
            'instance_id': str(uuid.uuid4()),
            'comments': {**base_comments, 'd_init_markov_snapped': False, 'synthesis': {
                'suite': 'synthesis ladder (D18/D19): lifespan CV as the alpha axis',
                **provenance,
                'family': 'markov', 'target_cv': cv_t,
                'achieved_cv': cv_m, 'achieved_mean_lifespan_years': e_fail,
                'e_fail_target_years': e_fail, 'n_states': K, 'hazard_ratio': ratio,
                'p0': float(tab[0]), 'p1': float(tab[-1]),
                'n_clamped_states': int(np.sum(tab >= 1.0)),
                'calibration': 'nearest integer K; table clamped + recalibrated to e_fail',
                'd_init_shared_with_twin': True,
            }},
        })
        out[f"instance_syn_{prefix}{n}_markov_{tag}"] = markov_inst
    return out


def generate(out_dir: Path, sizes=SIZES, targets=CV_TARGETS, ratio=HAZARD_RATIO,
             base_dir: Path | None = None, verbose: bool = True,
             base_pattern: str = 'instance_exp3_ana{n}.json', prefix: str = 'ana') -> list[Path]:
    base_dir = base_dir or (ROOT / 'instances')
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for n in sizes:
        base_name = base_pattern.format(n=n)
        raw = (base_dir / base_name).read_bytes()
        base = json.loads(raw.decode('utf8'))
        sha = hashlib.sha256(raw).hexdigest()
        for stem, inst in build_ladder(base, base_name, targets, ratio, base_sha256=sha, prefix=prefix).items():
            p = out_dir / f"{stem}.json"
            p.write_text(json.dumps(inst, indent=2) + '\n', encoding='utf8')
            written.append(p)
            if verbose:
                s = inst['comments']['synthesis']
                if s['family'] == 'gamma':
                    print(f"wrote {p.name}: alpha0={inst['alpha0'][0]:.4f} beta={inst['beta'][0]:.3f} "
                          f"mean {s['achieved_mean_lifespan_years']:.3f}y CV {s['achieved_cv']:.4f}")
                else:
                    print(f"wrote {p.name}: K={s['n_states']} p0={s['p0']:.3f} p1={s['p1']:.3f} "
                          f"clamped {s['n_clamped_states']} mean {s['achieved_mean_lifespan_years']:.1f}y "
                          f"CV {s['achieved_cv']:.4f} (target {s['target_cv']})")
    return written


def check_by_simulation(paths: list[Path], n_paths: int = 20_000, seed: int = 0) -> None:
    """Monte Carlo pristine lifespans through the env's own step functions."""
    from env.degradation import gamma_step, markov_degrade_step
    rng = np.random.default_rng(seed)
    print(f"\nMonte Carlo check ({n_paths} pristine assets per instance):")
    for p in paths:
        inst = json.loads(p.read_text(encoding='utf8'))
        dt = inst['dt']
        a0 = np.full(n_paths, inst['alpha0'][0]); b = np.full(n_paths, inst['beta'][0])
        ell = np.zeros(n_paths); d = np.zeros(n_paths)
        alive = np.zeros(n_paths); done = np.zeros(n_paths, dtype=bool)
        for _ in range(20_000):
            u = rng.random(n_paths)
            if inst.get('dynamics', 'gamma_wiener') == 'markov':
                d = markov_degrade_step(d, a0, b, ell, dt, u, inst['restrict_degrad_multiplier'],
                                        inst['markov_n_states'], inst['markov_hazard'],
                                        hazard_ratio=inst.get('markov_hazard_ratio', 1.0))
            else:
                d = gamma_step(d, a0, b, ell, dt, u, inst['restrict_degrad_multiplier'])
            alive += ~done
            done |= d >= 1.0
            if done.all():
                break
        life = alive * dt
        s = inst['comments']['synthesis']
        print(f"  {p.name:42s} mean {life.mean():6.2f}y  CV {life.std() / life.mean():.3f}"
              f"   (target CV {s['target_cv']}, analytic {s['achieved_cv']:.3f})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--sizes', type=int, nargs='*', default=list(SIZES))
    ap.add_argument('--out', type=Path, default=ROOT / 'instances' / OUT_SUBDIR)
    ap.add_argument('--base-dir', type=Path, default=ROOT / 'instances',
                    help='directory holding instance_exp3_ana{N}.json (default: instances/)')
    ap.add_argument('--base-pattern', default='instance_exp3_ana{n}.json',
                    help="base file name per size, e.g. 'instance_bcn{n}.json' (Barcelona, D27)")
    ap.add_argument('--prefix', default='ana', help="network tag in the output names, e.g. 'bcn'")
    ap.add_argument('--check', action='store_true', help='Monte Carlo lifespan check')
    ap.add_argument('--check-paths', type=int, default=20_000)
    args = ap.parse_args(argv)
    written = generate(args.out, sizes=tuple(args.sizes), base_dir=args.base_dir,
                       base_pattern=args.base_pattern, prefix=args.prefix)
    if args.check:
        check_by_simulation(written, n_paths=args.check_paths)


if __name__ == '__main__':
    main()
