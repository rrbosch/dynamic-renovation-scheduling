"""Second uncertainty axis of the synthesis paper (D29): random renovation durations via
Wiener progress for both families.

  * env: markov + markov_renovation='wiener' advances h by the env's wiener_step (and the
    default 'geometric' is unchanged); the PI solver's single-asset step matches the env;
  * env/renovation.py: progress_pmf against a Monte Carlo of the env's own wiener_step,
    from h0 = 1, 0.7 and 1.3; the sigma = 0 duration follows the env's float arithmetic;
    calibrate hits the target mean and CV.
"""
from __future__ import annotations

import numpy as np
import pytest

from env.degradation import wiener_step
from env.mdp import EnvConfig, InfraEnv
from env.network import load_sioux_falls
from env.renovation import calibrate, deterministic_duration, duration_stats, progress_pmf
from env.tap import make_tap
from agents.clairvoyant import _asset_params, _asset_step, replay_episode_noise


def _env(dynamics='markov', ren='wiener', sigma_h=0.25, n=2):
    network = load_sioux_falls(n_assets=n)
    n = network.n_assets
    kw = dict(markov_n_states=5, markov_hazard='geometric', markov_hazard_ratio=8.0) \
        if dynamics == 'markov' else {}
    cfg = EnvConfig(
        n_assets=n, gamma=0.985, mu_h=np.full(n, 0.6), sigma_h=np.full(n, sigma_h),
        delta_repair=0.1, alpha0=np.full(n, 1.0), beta=np.full(n, 4.0),
        c_ren=np.full(n, 1e7), c_rep=np.full(n, 4e6), asset_lengths_m=np.full(n, 200.0),
        risk_base=1e5, T=20, d_init=np.linspace(0.2, 0.6, n),
        restrict_degrad_multiplier=0.6, eta_load=0.5, dynamics=dynamics,
        markov_renovation=ren, **kw)
    return InfraEnv(network, make_tap(network, backend='null'), cfg, rng_seed=1)


@pytest.mark.parametrize('dynamics,ren', [('markov', 'wiener'), ('markov', 'geometric'),
                                          ('gamma_wiener', 'geometric')])
def test_env_progress_and_pi_step_match(dynamics, ren):
    env = _env(dynamics, ren)
    cfg = env.config
    H = 20
    plan = np.zeros((H, cfg.n_assets), dtype=int)
    plan[0, 0] = InfraEnv.ACTION_RENOVATE
    plan[9, 0] = InfraEnv.ACTION_RENOVATE
    env.begin_episode("evaluation", 0, 4)
    state = env.reset()
    u, eps, d0 = replay_episode_noise(env, "evaluation", 0, 4, H)
    p = _asset_params(cfg, 0)
    st = (float(d0[0]), 0.0, 0.0, 0.0, 0.0)
    hs = []
    for t in range(H):
        feas = env.feasible_actions(state)
        a = np.where(feas[np.arange(cfg.n_assets), plan[t]], plan[t], 0)
        h_post = 1.0 if a[0] == InfraEnv.ACTION_RENOVATE else state.h[0]
        ns, _, _ = env.step(state, a)
        a_exec, _, _, st = _asset_step(p, st, int(plan[t, 0]), u[t, 0], eps[t, 0])
        assert a_exec == int(a[0])
        assert np.allclose(st, (ns.d[0], ns.h[0], ns.ell[0], ns.r[0], ns.n_fail[0]), atol=1e-12)
        if dynamics == 'markov' and ren == 'wiener' and h_post > 0:
            expect = wiener_step(np.array([h_post]), cfg.mu_h[0], cfg.sigma_h[0], cfg.dt,
                                 np.array([eps[t, 0]]))[0]
            assert ns.h[0] == pytest.approx(max(expect, 0.0), abs=1e-12)
        hs.append(ns.h[0])
        state = ns
    hs = np.array(hs)
    if ren == 'wiener' or dynamics == 'gamma_wiener':
        # progress is observable: h takes values strictly between 0 and 1
        assert np.any((hs > 0.0) & (hs < 1.0))
    else:
        assert set(np.round(hs, 12)) <= {0.0, 1.0}      # geometric: no progress signal


def test_deterministic_duration_follows_env_float_arithmetic():
    assert deterministic_duration(0.1) == 11              # 1 - 10*0.1 = 1.4e-16 > 0
    f = progress_pmf(0.1, 0.0, 1.0, 30)
    assert f[11] == 1.0 and f.sum() == 1.0
    env = _env('gamma_wiener', sigma_h=0.0)
    mu_dt = float(env.config.mu_h[0] * env.config.dt)
    h, m = np.array([1.0]), 0
    while h[0] > 0:
        h = wiener_step(h, env.config.mu_h[0], 0.0, env.config.dt, np.zeros(1))
        m += 1
    assert deterministic_duration(mu_dt) == m


@pytest.mark.parametrize('h0', [1.0, 0.7, 1.3])
def test_progress_pmf_matches_env_monte_carlo(h0):
    mu_dt, sig_sdt, dt = 0.16, 0.18, 0.5
    H = 80
    f = progress_pmf(mu_dt, sig_sdt, h0, H)
    rng = np.random.default_rng(3)
    N = 200_000
    h = np.full(N, h0)
    T = np.zeros(N, dtype=int)
    alive = np.ones(N, bool)
    for m in range(1, H + 1):
        h = wiener_step(h, mu_dt / dt, sig_sdt / np.sqrt(dt), dt, rng.standard_normal(N))
        done = alive & (h <= 0)
        T[done] = m
        alive &= ~done
        h = np.where(h <= 0, 0.0, h)
    pm = np.bincount(T, minlength=H + 1)[:H + 1] / N
    se = np.sqrt(np.maximum(f * (1 - f), 1e-12) / N)
    assert np.all(np.abs(pm[1:] - f[1:]) < 4.5 * se[1:] + 2e-4)
    assert abs(T[T > 0].mean() - duration_stats(f)[0]) < 4.5 * T.std() / np.sqrt(N)


@pytest.mark.parametrize('D,cv', [(5, 0.1), (7, 0.2), (10, 0.4)])
def test_calibrate_hits_mean_and_cv(D, cv):
    mu_dt, sig_sdt = calibrate(D, cv)
    mean, c, tail = duration_stats(progress_pmf(mu_dt, sig_sdt, 1.0, 12 * D))
    assert mean == pytest.approx(D, rel=1e-8) and c == pytest.approx(cv, rel=1e-8)
    assert tail < 1e-10


# ---------------------------------------------------------------------------
# GA analytical evaluator under random durations (agents/ga/analytical_random.py)
# ---------------------------------------------------------------------------
import dataclasses

from env.noise import keyed_philox
from agents.ga.analytical import simulate_analytical
from agents.ga.analytical_random import _state_for, simulate_analytical_random
from agents.ga.patterns import PatternTable
from test_ga import _CT, _analytical_root, _make_env, _mc_reference_mr


def _genome_random(H=16):
    """Genes placed inside the duration spread: a renovate that may hit a still-running
    renovation (projected out), repair/restrict after the random completion, two cycles
    on one asset, and a root renovation in progress (asset 3, h0 = 0.7)."""
    g = np.zeros((H, 4), dtype=np.uint8)
    g[1, 0] = InfraEnv.ACTION_REPAIR
    g[7, 0] = InfraEnv.ACTION_RENOVATE
    g[10, 0] = InfraEnv.ACTION_RENOVATE        # inside the first renovation's spread
    g[13, 0] = InfraEnv.ACTION_RESTRICT
    g[3, 1] = InfraEnv.ACTION_RENOVATE
    g[8, 1] = InfraEnv.ACTION_REPAIR           # dropped when the renovation runs late
    g[9, 1] = InfraEnv.ACTION_RESTRICT
    g[0, 2] = InfraEnv.ACTION_RENOVATE
    g[6, 2] = InfraEnv.ACTION_REPAIR
    g[11, 2] = InfraEnv.ACTION_RENOVATE
    g[1, 3] = InfraEnv.ACTION_REPAIR           # projected while the root renovation runs
    g[3, 3] = InfraEnv.ACTION_RENOVATE         # executes only if the root renovation is done
    g[12, 3] = InfraEnv.ACTION_REPAIR
    return g


def _env_random(dynamics, ren='wiener', sigma_h=0.25, blend=0.0):
    env = _make_env(T=12, dynamics=dynamics, sigma_h=sigma_h, markov_renovation=ren)
    if blend:
        env = InfraEnv(env.network, env.tap_fn, dataclasses.replace(env.config, det_blend=blend))
    return env


def _mc_classes(env, root, genome, n_paths, seed=11):
    """Monte Carlo per-epoch class frequencies (H, N, 3) and discounted pattern weights."""
    H, N = genome.shape
    idx = np.arange(N)
    cls = np.zeros((H, N, 3))
    pw: dict = {}
    for s in range(n_paths):
        g = keyed_philox("belief-test", seed, s)
        u = g.random((H, N))
        eps = g.standard_normal((H, N))
        state = root.copy()
        disc = 1.0
        for k in range(H):
            a = genome[k].astype(int).copy()
            feas = env.feasible_actions(state)
            a = np.where(feas[idx, a], a, InfraEnv.ACTION_NONE)
            s_post = env.post_decision_state(state, a, check=False)
            kap = np.where(s_post.h > 0, 2, np.where(s_post.ell > 0, 1, 0)).astype(np.uint8)
            cls[k, idx, kap] += 1.0
            if kap.any():
                key = kap.tobytes()
                pw[key] = pw.get(key, 0.0) + disc
            state, _ = env.stochastic_transition(s_post, k + 1, (u[k], eps[k]))
            state.t = k + 1
            disc *= env.config.gamma
    return cls / n_paths, {k: v / n_paths for k, v in pw.items()}


@pytest.mark.parametrize('dynamics,ren,blend', [('gamma_wiener', 'wiener', 0.0),
                                                ('gamma_wiener', 'wiener', 0.5),
                                                ('markov', 'wiener', 0.0),
                                                ('markov', 'geometric', 0.0)])
def test_random_duration_expected_cost_matches_monte_carlo(dynamics, ren, blend):
    env = _env_random(dynamics, ren, blend=blend)
    root = _analytical_root(dynamics == 'markov')
    genome = _genome_random()
    res = simulate_analytical(genome[None], root, env.config, PatternTable(4), _CT)
    paths = _mc_reference_mr(env, root, genome, n_paths=3000)
    se = paths.std(ddof=1) / np.sqrt(len(paths))
    assert se < 0.03 * abs(paths.mean())
    assert abs(res.mr_sum[0] - paths.mean()) <= 4.0 * se + 1e-6 * abs(paths.mean())


@pytest.mark.parametrize('dynamics,ren', [('gamma_wiener', 'wiener'), ('markov', 'wiener'),
                                          ('markov', 'geometric')])
def test_random_duration_classes_and_patterns_match_monte_carlo(dynamics, ren):
    env = _env_random(dynamics, ren)
    root = _analytical_root(dynamics == 'markov')
    genome = _genome_random()
    H, N = genome.shape
    n = 4000
    cls_mc, pw_mc = _mc_classes(env, root, genome, n)
    rc = _state_for(env.config, root, H, 16)
    marg = np.stack([rc.column(i, np.ascontiguousarray(genome[:, i]))[1] for i in range(N)],
                    axis=1)                                              # (H, N, 3)
    se = np.sqrt(np.maximum(marg * (1 - marg), 1e-12) / n)
    assert np.all(np.abs(marg - cls_mc) <= 4.5 * se + 1e-9)
    table = PatternTable(N)
    res = simulate_analytical_random(genome[None], root, env.config, table, _CT,
                                     pattern_cap=10 ** 6, pattern_eps=0.0)
    an = {table.row(gid).astype(np.uint8).tobytes(): w for gid, w in res.pattern_w[0].items()}
    for key in set(an) | set(pw_mc):
        a, m = an.get(key, 0.0), pw_mc.get(key, 0.0)
        # weight = sum_k gamma^k P(pattern at k); bound the SE by the per-epoch binomial sum
        assert abs(a - m) <= 4.5 * np.sqrt(max(a, m, 1e-4) * H / n) + 1e-9, key


@pytest.mark.parametrize('dynamics', ['gamma_wiener', 'markov'])
def test_random_path_at_sigma_zero_equals_deterministic_evaluator(dynamics):
    """The branch decomposition run on deterministic durations reproduces the original
    evaluator: same construction + risk, attribution and pattern weights."""
    env = _make_env(T=12, dynamics=dynamics, sigma_h=0.0)
    root = _analytical_root(dynamics == 'markov')
    genomes = np.stack([_genome_random(), np.zeros((16, 4), np.uint8)])
    t1, t2 = PatternTable(4), PatternTable(4)
    old = simulate_analytical(genomes, root, env.config, t1, _CT, 16)
    new = simulate_analytical_random(genomes, root, env.config, t2, _CT, 16)
    np.testing.assert_allclose(new.mr_sum, old.mr_sum, rtol=1e-9)
    np.testing.assert_allclose(new.attr_sum, old.attr_sum, rtol=1e-9, atol=1e-9)
    for b in range(2):
        o = {t1.row(g).astype(np.uint8).tobytes(): w for g, w in old.pattern_w[b].items()}
        n_ = {t2.row(g).astype(np.uint8).tobytes(): w for g, w in new.pattern_w[b].items()}
        assert o.keys() == n_.keys()
        for k in o:
            assert n_[k] == pytest.approx(o[k], rel=1e-9)


def test_random_proposer_prices_spaced_columns_exactly():
    """The random-duration DP's objective of a renovate-only column equals the evaluator's
    construction + risk + class-2 travel when the genes are spaced beyond the duration
    support; the DP's own column is optimal for its objective among such columns."""
    from agents.ga.analytical_dp import AnalyticalProposer
    env = _env_random('gamma_wiener', sigma_h=0.15)
    root = _analytical_root(False)
    H, N = 40, 4
    prop = AnalyticalProposer(env.config, root, H)
    assert prop.random
    ct_ren = np.asarray(_CT[0])
    rng = np.random.default_rng(2)
    for i in (1, 2):                                           # free roots
        lut = np.zeros((3, H)); lut[2] = ct_ren[i]
        support = int(np.flatnonzero(prop.f[i] > 1e-13).max())
        best = None
        for trial in range(6):
            col = np.zeros(H, np.uint8)
            t = int(rng.integers(0, 6))
            while t < H:
                col[t] = InfraEnv.ACTION_RENOVATE
                t += support + int(rng.integers(1, 8))
            g = np.zeros((H, N), np.uint8); g[:, i] = col
            res = simulate_analytical(g[None], root, env.config, PatternTable(N),
                                      (np.zeros(N), np.zeros(N)))
            rc = _state_for(env.config, root, H, 16)
            mr, marg = rc.column(i, np.ascontiguousarray(col))
            exact = mr + float((prop.gpow[:H] * marg[:, 2] * ct_ren[i]).sum())
            dp_cost = prop.column_cost_random(i, col, lut)
            assert dp_cost == pytest.approx(exact, rel=1e-7)
            best = dp_cost if best is None else min(best, dp_cost)
        col_dp, v_dp = prop._column_random(i, lut, return_value=True)
        assert v_dp == pytest.approx(prop.column_cost_random(i, col_dp, lut), rel=1e-9)
        assert v_dp <= best + 1e-6 * abs(best)


@pytest.mark.parametrize('dynamics,method', [('gamma_wiener', 'ga'), ('markov', 'cd'),
                                             ('gamma_wiener', 'cd')])
def test_agent_runs_under_random_durations(dynamics, method):
    """Analytical GA / CD re-optimisation end to end under random durations (roots
    mid-renovation included), bit-reproducible."""
    from test_ga import _fast_cfg, _run_episode
    from agents.ga.agent import GAPlannerAgent
    mk = lambda: _make_env(T=8, dynamics=dynamics, sigma_h=0.25, markov_renovation='wiener')
    extra = dict(reopt_method='cd', cd_sweeps=1) if method == 'cd' else {}
    cfg = _fast_cfg(mode='analytical', reopt_every=1, **extra)
    a1 = GAPlannerAgent(cfg, seed=3)
    acts1, cost1 = _run_episode(a1, mk(), 0, 10)
    a2 = GAPlannerAgent(cfg, seed=3)
    acts2, cost2 = _run_episode(a2, mk(), 0, 10)
    for p, q in zip(acts1, acts2):
        np.testing.assert_array_equal(p, q)
    assert cost1 == pytest.approx(cost2)


# ---------------------------------------------------------------------------
# Information-relaxation penalty under random durations (agents/ga/info_relax.py)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dynamics', ['gamma_wiener', 'markov'])
def test_renovation_penalty_zero_mean_under_env_progress(dynamics):
    from agents.ga.info_relax import build_penalties
    env = _env(dynamics, 'wiener', sigma_h=0.3)
    cfg = env.config
    H = 30
    pen = build_penalties(env, H, 'netfree', lam=1.0, n_grid=32)[0]
    assert pen.ker is not None
    rng = np.random.default_rng(5)
    for h_post in (1.0, 0.6, 1.4, 0.05):
        z = []
        for _ in range(20):
            eps = rng.standard_normal(5000)
            h_new = wiener_step(np.full(5000, h_post), cfg.mu_h[0], cfg.sigma_h[0], cfg.dt, eps)
            z.extend(pen.ren(6, h_post, hn if hn > 0 else 0.0) for hn in h_new)
        z = np.asarray(z)
        se = z.std() / np.sqrt(z.size) + 1e-12 * abs(pen.W[7]).max()
        assert abs(z.mean()) < 4.5 * se, h_post


@pytest.mark.parametrize('dynamics', ['gamma_wiener', 'markov'])
def test_penalised_pi_random_durations(dynamics):
    """lambda = 0 reproduces PI-DP exactly; lambda = 1 runs, its reported inner value is
    the plan's exact cost plus the penalty, and the plan replays through the env."""
    from agents.ga.info_relax import build_penalties
    from agents.clairvoyant import simulate_intended, solve_clairvoyant
    env = _env(dynamics, 'wiener', sigma_h=0.3, n=3)
    H = 24
    u, eps, d0 = replay_episode_noise(env, "evaluation", 0, 42, H)
    ub, ex, _ = solve_clairvoyant(env, u, eps, d0, H)
    ub0, ex0, b0 = solve_clairvoyant(env, u, eps, d0, H,
                                     penalties=build_penalties(env, H, 'netfree', 0.0, 32))
    assert ub0 == ub and np.array_equal(ex0, ex) and b0['ir_penalty'] == 0.0
    ub1, ex1, b1 = solve_clairvoyant(env, u, eps, d0, H,
                                     penalties=build_penalties(env, H, 'travel', 1.0, 32))
    assert simulate_intended(env, u, eps, d0, ex1, H)[0] == pytest.approx(ub1)
    assert b1['ir_inner'] == pytest.approx(ub1 + b1['ir_penalty'])


def test_pattern_cap_keeps_epoch_weight():
    env = _env_random('gamma_wiener', sigma_h=0.4)
    root = _analytical_root(False)
    genome = _genome_random()
    t_full, t_cap = PatternTable(4), PatternTable(4)
    full = simulate_analytical_random(genome[None], root, env.config, t_full, _CT,
                                      pattern_cap=10 ** 6, pattern_eps=0.0)
    cap = simulate_analytical_random(genome[None], root, env.config, t_cap, _CT,
                                     pattern_cap=2, pattern_eps=0.0)
    assert len(cap.pattern_w[0]) <= len(full.pattern_w[0])
    disc_sum = sum(env.config.gamma ** k for k in range(genome.shape[0]))
    assert sum(cap.pattern_w[0].values()) <= disc_sum + 1e-9
    assert cap.mr_sum[0] == pytest.approx(full.mr_sum[0])      # the cap only touches travel
