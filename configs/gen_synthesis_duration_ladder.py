"""Synthesis-paper duration ladder — renovation-duration CV as the second uncertainty axis (D29).

For every lifespan-CV instance instances/synthesis/instance_syn_{prefix}{N}_{gamma|markov}_cv{NN}.json
(syn3's ladder, durations deterministic: sigma_h = 0) this writes one copy per duration-CV level,
identical except for the renovation-progress block:

  * progress is Wiener for BOTH families (`markov_renovation: 'wiener'`; the gamma family's
    progress already is), h <- h - mu_h*dt + sigma_h*sqrt(dt)*eps, complete at h <= 0;
  * mean-preserving: per asset, E[duration] = the env's realised sigma = 0 duration of the base
    (iterated float h - mu_h*dt, env/renovation.py::deterministic_duration), and CV[duration] =
    the level; (mu_h, sigma_h) solved jointly in discrete time (env/renovation.py::calibrate).
    The CV is the same for every asset (overruns scale with duration: Vazquez et al. 2024,
    Flyvbjerg et al. 2004);
  * levels = {0.5, 1, 2} x 20 %, the mean cost overrun of road projects (Flyvbjerg, Holm & Buhl
    2003) used as the ladder's anchor (Robbert, 2026-10-26): duration CV 0.10 / 0.20 / 0.40;
    level 0 is the base file itself;
  * `risk_base_per_asset` is copied unchanged: the mean duration is preserved (D23 recipe);
  * progress noise is project-indexed (`renovation_noise: 'project'`, D30): each renovation
    project draws its own stream, so a perfect-information planner knows each project's
    duration but cannot pick fast start windows (calendar-indexed noise let PI shorten
    durations by 23 % at CV 0.40 by shifting starts within a year).

The durations depend only on mu_h of the base, which every lifespan rung shares, so each
(asset, level) is calibrated once and written into all ten rungs.

Run:   python configs/gen_synthesis_duration_ladder.py [--prefix bcn] [--size 20] [--levels 10 20 40] [--check]
Writes instances/synthesis/instance_syn_{prefix}{N}_{gamma|markov}_cv{NN}_dur{LL}.json
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from env.renovation import (calibrate, deterministic_duration, duration_stats,  # noqa: E402
                            progress_pmf)

SYN = ROOT / 'instances' / 'synthesis'
LEVELS = (10, 20, 40)          # duration CV in % (= 0.5 / 1 / 2 x the 20 % road overrun anchor)


def base_files(prefix: str, size: int) -> list[Path]:
    out = sorted(p for p in SYN.glob(f'instance_syn_{prefix}{size}_*_cv??.json'))
    if len(out) != 10:
        raise SystemExit(f'expected 10 lifespan-ladder files for {prefix}{size}, found {len(out)}')
    return out


def calibrate_assets(mu_h: list[float], dt: float, cv: float):
    """Per-asset (mu_h, sigma_h) in per-year units, plus the realised targets and fit."""
    mus, sigs, rows = [], [], []
    for m in mu_h:
        D = deterministic_duration(m * dt)
        # pmf horizon: the default max(60, 12 D) truncates the inverse-Gaussian tail above CV ~0.45
        # (at CV 1.6 the fit lands on mean 6.0 / CV 2.2 for D = 5); 60 D cv^2 keeps the tail < 1e-12.
        # Unchanged for CV <= 0.4, so the dur10-dur40 files regenerate bit-identically.
        H = max(60, 12 * D, int(np.ceil(60 * D * cv * cv)))
        mu_dt, sig_sdt = calibrate(D, cv, H)
        mean, c, tail = duration_stats(progress_pmf(mu_dt, sig_sdt, 1.0, H))
        mus.append(mu_dt / dt)
        sigs.append(sig_sdt / np.sqrt(dt))
        rows.append((D, mean, c, tail))
    return mus, sigs, rows


def check_by_simulation(path: Path, n_paths: int = 50_000, seed: int = 0) -> float:
    """Monte Carlo of the env's own wiener_step; returns the worst |mean/D - 1| over assets."""
    from env.degradation import wiener_step
    inst = json.loads(path.read_text(encoding='utf8'))
    dt = inst['dt']
    rng = np.random.default_rng(seed)
    worst = 0.0
    for i, (m, s) in enumerate(zip(inst['mu_h'], inst['sigma_h'])):
        D = inst['duration_target_epochs'][i]
        h = np.ones(n_paths)
        T = np.zeros(n_paths)
        alive = np.ones(n_paths, bool)
        for k in range(1, 40 * D):
            h = wiener_step(h, m, s, dt, rng.standard_normal(n_paths))
            done = alive & (h <= 0)
            T[done] = k
            alive &= ~done
            h = np.where(h <= 0, 0.0, h)
            if not alive.any():
                break
        se = T.std() / np.sqrt(n_paths)
        rel = abs(T.mean() / D - 1.0)
        worst = max(worst, rel)
        if abs(T.mean() - D) > 4 * se:
            print(f'  WARN {path.name} asset {i}: MC mean {T.mean():.3f} vs {D} (SE {se:.3f})')
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--prefix', default='bcn')
    ap.add_argument('--size', type=int, default=20)
    ap.add_argument('--levels', type=int, nargs='*', default=list(LEVELS))
    ap.add_argument('--check', action='store_true', help='Monte Carlo duration check')
    a = ap.parse_args(argv)
    files = base_files(a.prefix, a.size)
    ref = json.loads(files[0].read_text(encoding='utf8'))
    mu_h, dt = ref['mu_h'], ref['dt']
    for p in files[1:]:
        if json.loads(p.read_text(encoding='utf8'))['mu_h'] != mu_h:
            raise SystemExit(f'{p.name}: mu_h differs from {files[0].name}')
    if any(s != 0.0 for s in ref['sigma_h']):
        raise SystemExit('base ladder must have sigma_h = 0')
    written = []
    for lvl in a.levels:
        cv = lvl / 100.0
        mus, sigs, rows = calibrate_assets(mu_h, dt, cv)
        print(f'duration CV {cv:.2f}: targets {sorted(set(r[0] for r in rows))} epochs, '
              f'fit mean err {max(abs(r[1] / r[0] - 1) for r in rows):.1e}, '
              f'cv err {max(abs(r[2] / cv - 1) for r in rows):.1e}, max tail {max(r[3] for r in rows):.1e}')
        for p in files:
            inst = json.loads(p.read_text(encoding='utf8'))
            inst['mu_h'] = mus
            inst['sigma_h'] = sigs
            inst['markov_renovation'] = 'wiener'
            inst['renovation_noise'] = 'project'
            inst['duration_cv'] = cv
            inst['duration_target_epochs'] = [int(r[0]) for r in rows]
            inst['instance_id'] = str(uuid.uuid5(uuid.NAMESPACE_URL, f'{p.stem}_dur{lvl:02d}'))
            if 'name' in inst:
                inst['name'] = f"{inst['name']}_dur{lvl:02d}"
            out = p.with_name(f'{p.stem}_dur{lvl:02d}.json')
            out.write_text(json.dumps(inst, indent=1) + '\n', encoding='utf8')
            written.append(out)
    print(f'{len(written)} instances -> {SYN.relative_to(ROOT)}')
    if a.check:
        for lvl in a.levels:
            p = next(w for w in written if w.stem.endswith(f'dur{lvl:02d}'))
            print(f'  MC check {p.name}: worst |mean/D - 1| = {check_by_simulation(p):.4f}')


if __name__ == '__main__':
    main()
