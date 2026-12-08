"""Shared t=0 solve for the GA planner (synthesis batch syn1, 2026-09-29).

In the belief (and SAA) modes the t=0 optimization problem is the same in every
evaluation episode: the root state is the instance's deterministic start, the
belief/scenario bank depends only on that root and the agent seed, and nothing of
the episode's noise has been observed yet. Solving it once per (instance, init
budget) and handing the result to every episode removes the duplicated work and the
GA's own run-to-run variance from the episode spread, without changing any arm's
per-episode budget: the snapshot is the state of ONE full-budget t=0 round, and the
re-optimization pool (budget.py) does not depend on the init pool's usage.

A snapshot carries everything the t=0 round leaves behind for later rounds: the plan,
the elite population (warm start), the pattern table + cost cache (exact solves), the
surrogate, the operator bandits, the seconds actually spent, and the round's metrics.
It is refused unless the search settings, the init budget and the instance match.
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

SNAPSHOT_VERSION = 1

# GAConfig fields that do NOT influence the t=0 round (re-opt policy + bookkeeping);
# every other field is part of the search fingerprint.
_NON_SEARCH = {'reopt_every', 'budget_alloc', 'min_round_budget_s', 'init_plan_path',
               'reopt_policy', 'reopt_event_threshold', 'reopt_event_band',
               'reopt_event_lead', 'reopt_event_prior_epochs', 'nervousness_window',
               'reopt_generations', 'report_bounds', 'total_budget_s', 'init_frac',
               'reopt_method', 'table_compact_rows',
               'reopt_gen_skip_frac', 'reopt_gen_ema_alpha', 'plan_log'}   # re-opt rounds only: not part of the t=0 round

_ENV_FIELDS = ('n_assets', 'dt', 'T', 'gamma', 'd_fail', 'd_init', 'alpha0', 'beta', 'mu_h',
               'sigma_h', 'c_ren', 'c_rep', 'asset_lengths_m', 'delta_repair', 'eta_ren',
               'eta_load', 'restrict_degrad_multiplier', 'vot', 'traffic_cost_factor',
               'dynamics', 'markov_n_states', 'markov_hazard', 'markov_hazard_ratio',
               'det_blend', 'allow_repair', 'allow_restrict')


def search_fingerprint(cfg, seed: int) -> dict:
    """Settings that determine the t=0 round, incl. its budget and the agent seed."""
    import dataclasses
    fp = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)
          if f.name not in _NON_SEARCH}
    # the cd_* knobs change the t=0 round only through the polish: without it, descent-only
    # re-opt arms share the GA arms' t=0 solve (2026-10-18)
    memetic_t0 = bool(getattr(cfg, 'memetic', False)) and getattr(cfg, 'memetic_scope', 'all') == 'all'
    if not (int(getattr(cfg, 'cd_sweeps', 0)) > 0 and bool(getattr(cfg, 'cd_polish', False))
            or getattr(cfg, 'init_method', 'ga') == 'cd' or memetic_t0):
        fp = {k: v for k, v in fp.items() if not k.startswith('cd_')}
    # memetic phases confined to re-opt rounds do not touch the t=0 round (syn3, 2026-10-20)
    if getattr(cfg, 'memetic_scope', 'all') == 'reopt' or not getattr(cfg, 'memetic', False):
        fp = {k: v for k, v in fp.items() if not k.startswith('memetic')}
    # a planning discount confined to re-opt rounds does not touch the t=0 round (2026-10-30)
    if getattr(cfg, 'plan_discount_scope', 'reopt') == 'reopt' or getattr(cfg, 'plan_discount', 1.0) == 1.0:
        fp = {k: v for k, v in fp.items() if not k.startswith('plan_discount')}
    fp['seed'] = int(seed)
    if cfg.budget_mode == 'generations':
        fp['init_budget'] = ('generations', int(cfg.init_generations))
    else:
        fp['init_budget'] = ('seconds', float(cfg.init_frac) * float(cfg.total_budget_s))
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in fp.items()}


def env_fingerprint(env) -> str:
    """sha256 over the instance-defining fields of the env config (+ risk rate)."""
    c = env.config
    h = hashlib.sha256()
    for name in _ENV_FIELDS:
        v = getattr(c, name, None)
        h.update(name.encode())
        h.update(np.asarray(v, dtype=float).tobytes() if isinstance(v, (np.ndarray, list))
                 else repr(v).encode())
    rr = c.risk_rate() if hasattr(c, 'risk_rate') else c.risk_base
    h.update(np.asarray(rr, dtype=float).tobytes())
    h.update(repr(getattr(c, 'asset_links', None)).encode())
    return h.hexdigest()


def _root(state) -> dict:
    return {k: np.asarray(getattr(state, k)).copy() for k in ('d', 'h', 'ell', 'r', 'n_fail')} | \
           {'t': int(state.t)}


def root_matches(snap_root: dict, state) -> bool:
    if int(state.t) != snap_root['t']:
        return False
    return all(np.allclose(np.asarray(getattr(state, k), float), np.asarray(snap_root[k], float),
                           rtol=0.0, atol=1e-12) for k in ('d', 'h', 'ell', 'r', 'n_fail'))


def export_snapshot(agent, root_state, path, meta: dict | None = None) -> dict:
    """Write the state left by the agent's t=0 round (call right after act(root))."""
    if agent._plan is None or agent._plan_t0 != 0:
        raise RuntimeError('export_snapshot: the agent has not completed its t=0 round')
    cache = agent._cache
    solver = cache.solver if cache is not None else None
    try:
        if cache is not None:
            cache.solver = None                       # env-bound; rebound per episode
        snap = {
            'version': SNAPSHOT_VERSION,
            'search_fp': search_fingerprint(agent.cfg, agent.seed),
            'env_fp': env_fingerprint(agent._env),
            'horizon': int(agent._horizon),
            'root': _root(root_state),
            'plan': np.asarray(agent._plan).copy(),
            'elites': [np.asarray(g).copy() for g in agent._elite_genomes],
            'table': agent._table,
            'cache': cache,
            'surrogate': agent._surrogate,
            'x_bandit': agent._x_bandit,
            'm_bandit': agent._m_bandit,
            'used_init_s': float(agent._sched.used_init),
            'step_metrics': dict(agent.step_metrics),
            'meta': dict(meta or {}),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump(snap, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)                             # atomic: readers never see a partial file
    finally:
        if cache is not None:
            cache.solver = solver
    return {'plan_cost': snap['step_metrics'].get('ga_best_fitness'),
            'used_init_s': snap['used_init_s'], 'patterns': len(cache) if cache else 0}


def load_snapshot(path, agent, env, horizon: int) -> dict:
    """Load and validate a snapshot for ``agent`` on ``env``; raises on any mismatch."""
    with open(path, 'rb') as f:
        snap = pickle.load(f)
    if snap.get('version') != SNAPSHOT_VERSION:
        raise ValueError(f'{path}: snapshot version {snap.get("version")} != {SNAPSHOT_VERSION}')
    want = search_fingerprint(agent.cfg, agent.seed)
    have = snap['search_fp']
    # Settings added after a snapshot was written (e.g. the cd_* knobs of 2026-10-14) are
    # accepted when this config keeps them at their defaults — the old solve is then the
    # same t=0 round. Keys the snapshot has but the config lacks are a mismatch.
    import dataclasses
    defaults = {f.name: (list(f.default) if isinstance(f.default, tuple) else f.default)
                for f in dataclasses.fields(agent.cfg)}
    diff = sorted(k for k in set(want) | set(have)
                  if (want.get(k) != have.get(k)) and not
                  (k not in have and k in want and want[k] == defaults.get(k, object())))
    if diff:
        raise ValueError(f'{path}: t=0 snapshot does not match this config ({diff})')
    if snap['env_fp'] != env_fingerprint(env):
        raise ValueError(f'{path}: t=0 snapshot was solved on a different instance')
    if int(snap['horizon']) != int(horizon):
        raise ValueError(f'{path}: snapshot horizon {snap["horizon"]} != episode horizon {horizon}')
    return snap
