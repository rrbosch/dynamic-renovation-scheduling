"""Renovation-duration CV vs sigma_h for the Wiener progress model (Tier 0, 2026-12-08).

Duration D (epochs) = first k with h_k <= 0, h_0 = 1, h_{k+1} = h_k - mu dt + sigma sqrt(dt) eps
(env/degradation.wiener_step; renovation sets h = 1). Parameterisation sigma_i = c * sqrt(mu_i):
the continuous first-passage time is inverse Gaussian with CV = sigma / sqrt(mu * h0), so c is
the continuous CV for every asset. Simulated per asset (fixed seed) to get the discrete CV.
  python -P hpc/smoke/duration_cv.py instances/instance_bcnmixed20g.json
"""
import json
import sys

import numpy as np

inst = json.load(open(sys.argv[1]))
mu = np.asarray(inst['mu_h'], float)
dt = float(inst['dt'])
rng = np.random.default_rng(0)
M = 200_000


def durations(sig):
    h = np.ones((M, len(mu)))
    D = np.zeros((M, len(mu)), int)
    alive = h > 0
    k = 0
    while alive.any():
        k += 1
        h = np.where(alive, h - mu * dt + sig * np.sqrt(dt) * rng.standard_normal(h.shape), h)
        done = alive & (h <= 0)
        D[done] = k
        alive &= ~done
    return D


D0 = durations(np.zeros_like(mu))
print(f'deterministic D (epochs): {np.unique(D0[0])}, mean {D0[0].mean():.2f} epochs = {D0[0].mean() * dt:.2f} y')
for c in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
    D = durations(c * np.sqrt(mu))
    cv = D.std(0) / D.mean(0)
    bias = D.mean(0) / D0[0] - 1
    print(f'c = {c:4.2f}: discrete CV mean {cv.mean():.3f} [{cv.min():.3f}, {cv.max():.3f}]  '
          f'mean-duration shift {bias.mean() * 100:+.1f} %  P(D >= 2x det) {(D >= 2 * D0[0]).mean():.4f}  '
          f'sigma_h/mu_h mean {np.mean(c * np.sqrt(mu) / mu):.2f}')
