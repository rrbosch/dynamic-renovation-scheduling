"""Tests for env/travel_model.py — the multi-fidelity TravelCostModel (step 1).

Covers: closure_config semantics, F3 equivalence with the env's exact path
(bit-identical), F1 equivalence with the legacy additive mode, the surrogate's
truth short-circuits / fallback / deterministic fit / batch path, the
demand-driven labeling rules (top-y, promote-z), env integration (delegation +
phase-filtered label harvesting), checkpoint roundtrip, and the ranking metric.
"""
import numpy as np
import pytest

from env.mdp import InfraEnv, EnvConfig, State, compute_additive_travel_lut
from env.network import load_sioux_falls
from env.travel_model import (
    AdditiveTravel,
    ExactTravel,
    SurrogateTravel,
    capacities_from_config,
    closure_config,
    make_label_sink,
    pairwise_ranking_accuracy,
)

N = 6


class FakeTAP:
    """Deterministic, capacity-sensitive stand-in for a TAP solver (fast, no
    numba). Flows drop sub-linearly with capacity, so closures congest the
    remaining flow (f/c rises) and produce nonzero, config-dependent extra
    vehicle-hours — enough structure for the surrogate to learn."""

    def __init__(self, network):
        self.nominal = network.nominal_capacities

    def solve(self, capacities):
        return 0.6 * self.nominal * np.sqrt(capacities / self.nominal) + 100.0


@pytest.fixture(scope='module')
def network():
    return load_sioux_falls(n_assets=N)


@pytest.fixture()
def env(network):
    cfg = EnvConfig(
        n_assets=N,
        gamma=0.97,
        mu_h=0.5,
        sigma_h=0.1,
        delta_repair=0.3,
        alpha0=np.full(N, 0.8),
        beta=np.full(N, 0.8 * 30.0),
        c_ren=np.full(N, 1e7),
        c_rep=np.full(N, 5e6),
        asset_lengths_m=np.full(N, 200.0),
        T=10,
        dt=0.5,
    )
    return InfraEnv(network, FakeTAP(network), cfg, rng_seed=0)


def _random_states(n_states, rng):
    """Random plausible post-decision states (h/ell patterns drive κ)."""
    states = []
    for _ in range(n_states):
        h = np.where(rng.random(N) < 0.3, rng.uniform(0.1, 1.0, N), 0.0)
        ell = np.where((rng.random(N) < 0.3) & (h == 0), 1.0, 0.0)
        # ell may coexist with h>0 (restriction started before renovation)
        ell = np.where((rng.random(N) < 0.1) & (h > 0), 1.0, ell)
        s = State(rng.uniform(0, 1, N), h, ell, np.zeros(N), np.zeros(N))
        states.append(s)
    return states


def _random_kappas(n, rng):
    return rng.integers(0, 3, size=(n, N)).astype(np.uint8)


def _exact(env):
    return ExactTravel.from_env(env)


# ---------------------------------------------------------------------------
# closure_config / capacities_from_config
# ---------------------------------------------------------------------------

def test_closure_config_renovation_precedence():
    h = np.array([0.5, 0.0, 0.0, 0.7, 0.0, 0.0])
    ell = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    s = State(np.zeros(N), h, ell, np.zeros(N), np.zeros(N))
    kappa = closure_config(s)
    assert kappa.dtype == np.uint8
    np.testing.assert_array_equal(kappa, [2, 1, 0, 2, 0, 1])


def test_capacities_match_env(env):
    rng = np.random.default_rng(0)
    for s in _random_states(20, rng):
        expected = env._effective_capacities(s)
        got = capacities_from_config(env.network, closure_config(s),
                                     env.config.eta_ren, env.config.eta_load)
        np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------------
# F3 ExactTravel — bit-identical to the env's exact path
# ---------------------------------------------------------------------------

def test_exact_travel_matches_env(env):
    model = _exact(env)
    rng = np.random.default_rng(1)
    for s in _random_states(20, rng):
        assert model.travel_cost(s) == env.travel_cost(s)


def test_exact_travel_nominal_is_zero(env):
    model = _exact(env)
    assert model.cost_from_config(np.zeros(N, dtype=np.uint8)) == pytest.approx(0.0)


def test_exact_travel_batch_matches_loop(env):
    model = _exact(env)
    rng = np.random.default_rng(2)
    kappas = _random_kappas(10, rng)
    batch = model.cost_from_config_batch(kappas)
    loop = np.array([model.cost_from_config(k) for k in kappas])
    np.testing.assert_array_equal(batch, loop)


# ---------------------------------------------------------------------------
# F1 AdditiveTravel — equivalent to the legacy env additive mode
# ---------------------------------------------------------------------------

def test_additive_travel_matches_legacy_mode(env):
    lut = compute_additive_travel_lut(env)
    model = AdditiveTravel(*lut)
    env._additive_travel = lut
    rng = np.random.default_rng(3)
    for s in _random_states(20, rng):
        assert model.travel_cost(s) == env._additive_c_travel(s)


def test_additive_travel_batch(env):
    lut = compute_additive_travel_lut(env)
    model = AdditiveTravel(*lut)
    rng = np.random.default_rng(4)
    kappas = _random_kappas(15, rng)
    batch = model.cost_from_config_batch(kappas)
    loop = np.array([model.cost_from_config(k) for k in kappas])
    np.testing.assert_allclose(batch, loop, rtol=1e-12)


# ---------------------------------------------------------------------------
# F2 SurrogateTravel
# ---------------------------------------------------------------------------

def _surrogate(env, **kwargs):
    cfg = env.config
    defaults = dict(min_labels=10, refit_every=10, seed=0)
    defaults.update(kwargs)
    return SurrogateTravel(N, cfg.vot, cfg.traffic_cost_factor, cfg.dt, **defaults)


def _fill_labels(surr, exact, n, seed):
    rng = np.random.default_rng(seed)
    for k in _random_kappas(n, rng):
        surr.add_label(k, exact.evh_from_config(k))


def test_surrogate_truth_short_circuits(env):
    exact = _exact(env)
    surr = _surrogate(env)
    kappa = np.array([2, 0, 1, 0, 0, 0], dtype=np.uint8)
    surr.add_label(kappa, exact.evh_from_config(kappa))
    # Labeled config returns the exact value even without a fitted model.
    assert surr.cost_from_config(kappa) == pytest.approx(exact.cost_from_config(kappa))
    # All-nominal config is exact 0 by construction.
    assert surr.cost_from_config(np.zeros(N, dtype=np.uint8)) == 0.0


def test_surrogate_unfitted_uses_fallback_or_raises(env):
    exact = _exact(env)
    kappa = np.array([0, 2, 0, 0, 1, 0], dtype=np.uint8)
    surr = _surrogate(env)
    with pytest.raises(RuntimeError):
        surr.cost_from_config(kappa)
    surr_fb = _surrogate(env, fallback=exact)
    assert surr_fb.cost_from_config(kappa) == pytest.approx(exact.cost_from_config(kappa))


def test_surrogate_fit_deterministic_and_ranks_well(env):
    exact = _exact(env)
    surr_a = _surrogate(env)
    surr_b = _surrogate(env)
    _fill_labels(surr_a, exact, 120, seed=5)
    _fill_labels(surr_b, exact, 120, seed=5)
    assert surr_a.maybe_refit() and surr_b.maybe_refit()

    rng = np.random.default_rng(6)
    test_k = np.unique(_random_kappas(60, rng), axis=0)
    pred_a = surr_a.cost_from_config_batch(test_k)
    pred_b = surr_b.cost_from_config_batch(test_k)
    np.testing.assert_array_equal(pred_a, pred_b)     # same labels+seed → identical

    y_true = exact.cost_from_config_batch(test_k)
    acc = pairwise_ranking_accuracy(y_true, pred_a)
    assert acc > 0.8, f"surrogate ranking accuracy too low: {acc:.3f}"


def test_surrogate_maybe_refit_gating(env):
    exact = _exact(env)
    surr = _surrogate(env, min_labels=20, refit_every=15)
    _fill_labels(surr, exact, 10, seed=7)
    assert not surr.maybe_refit()          # below min_labels
    _fill_labels(surr, exact, 15, seed=8)  # some may dedupe; ensure >= 20
    assert surr.n_labels >= 20
    assert surr.maybe_refit()              # first fit at threshold
    assert not surr.maybe_refit()          # no growth since fit
    _fill_labels(surr, exact, 25, seed=9)
    assert surr.maybe_refit()              # grew by >= refit_every


def test_refit_growth_gating(env):
    """Late in a run, refits require max(refit_every, refit_growth·n_at_fit)
    new labels — log-spaced refits instead of quadratic total refit cost."""
    exact = _exact(env)
    surr = _surrogate(env, min_labels=10, refit_every=15, refit_growth=0.1)
    _fill_labels(surr, exact, 60, seed=30)
    assert surr.maybe_refit()                  # first fit at min_labels
    n = surr.n_labels
    # Simulate: 20 new labels since the last fit (passes the absolute gate of 15)...
    surr._n_fit_labels = n - 20
    surr.refit_growth = 10.0                   # ...but the growth gate demands 10x n_fit
    assert not surr.maybe_refit()
    surr.refit_growth = 0.0                    # growth term disabled → absolute gate only
    assert surr.maybe_refit()


def test_surrogate_batch_matches_scalar(env):
    exact = _exact(env)
    surr = _surrogate(env)
    _fill_labels(surr, exact, 60, seed=10)
    surr.fit()
    rng = np.random.default_rng(11)
    kappas = np.vstack([_random_kappas(8, rng), np.zeros((1, N), dtype=np.uint8)])
    batch = surr.cost_from_config_batch(kappas)
    # Fresh instance with identical labels/seed for the scalar path (request
    # counters differ, but with promote_after=0 they do not affect values).
    surr2 = _surrogate(env)
    _fill_labels(surr2, exact, 60, seed=10)
    surr2.fit()
    loop = np.array([surr2.cost_from_config(k) for k in kappas])
    np.testing.assert_array_equal(batch, loop)


def test_demand_tracking_top_requested(env):
    exact = _exact(env)
    surr = _surrogate(env, exact=exact, fallback=exact)
    k1 = np.array([2, 0, 0, 0, 0, 0], dtype=np.uint8)
    k2 = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    k3 = np.array([0, 0, 2, 1, 0, 0], dtype=np.uint8)
    for _ in range(5):
        surr.cost_from_config(k1)
    for _ in range(3):
        surr.cost_from_config(k2)
    surr.cost_from_config(k3)

    top = surr.most_requested_unlabeled(2)
    np.testing.assert_array_equal(top[0], k1)
    np.testing.assert_array_equal(top[1], k2)

    added = surr.label_top_requested(2)     # the x/y rule
    assert added == 2 and surr.n_labels == 2
    assert surr.cost_from_config(k1) == pytest.approx(exact.cost_from_config(k1))
    # Labeled configs leave the tracker (demand only picks what to label next);
    # k3 is the sole remaining tracked (unlabeled) config.
    n_req, n_unlab = surr.request_stats()
    assert n_req == 1 and n_unlab == 1
    assert surr.request_count(k1) == 0 and surr.request_count(k3) == 1


def test_promote_after_z_requests(env):
    exact = _exact(env)
    surr = _surrogate(env, exact=exact, fallback=AdditiveTravel(np.zeros(N), np.zeros(N)),
                      promote_after=3)
    kappa = np.array([2, 2, 0, 0, 0, 0], dtype=np.uint8)
    # First two requests: unlabeled, unfitted → fallback (zero-LUT ⇒ 0.0).
    assert surr.cost_from_config(kappa) == 0.0
    assert surr.cost_from_config(kappa) == 0.0
    assert surr.n_labels == 0
    # Third request hits z=3 → exact solve, labeled, exact value returned.
    assert surr.cost_from_config(kappa) == pytest.approx(exact.cost_from_config(kappa))
    assert surr.n_labels == 1


def test_labeled_configs_are_not_counted(env):
    """Labeled configs short-circuit before demand counting and never re-enter
    the tracker — demand only exists to pick what to label next."""
    exact = _exact(env)
    surr = _surrogate(env)
    kappa = np.array([2, 1, 0, 0, 0, 0], dtype=np.uint8)
    surr.add_label(kappa, exact.evh_from_config(kappa))
    for _ in range(5):
        surr.cost_from_config(kappa)
    assert surr.request_count(kappa) == 0
    assert surr.request_stats() == (0, 0)


def test_demand_tracker_cap_and_deterministic_prune(env):
    """The tracker never exceeds max_tracked_requests; pruning keeps the head
    by (count desc, order asc) and is a pure function of the request sequence."""
    def run():
        s = _surrogate(env, fallback=AdditiveTravel(np.zeros(N), np.zeros(N)),
                       max_tracked_requests=100)
        rng = np.random.default_rng(0)
        hot = rng.integers(0, 3, size=(10, N)).astype(np.uint8)   # requested often
        for i in range(400):
            for k in hot:
                s.cost_from_config(k)                              # head demand
            s.cost_from_config(rng.integers(0, 3, size=N).astype(np.uint8))  # tail
        return s, hot

    s1, hot = run()
    s2, _ = run()
    assert len(s1._requests) <= 100
    # Hot configs survive every prune (highest counts).
    top = {k.tobytes() for k in s1.most_requested_unlabeled(10)}
    assert top == {k.tobytes() for k in hot}
    # Determinism: identical request sequences → identical tracker state.
    assert s1._requests == s2._requests
    assert s1._req_next_order == s2._req_next_order


def test_load_legacy_three_dict_format(env, tmp_path):
    """Checkpoints from the exp0_surr era (three-dict tracker) convert to the
    packed layout on load, dropping labeled keys and enforcing the cap."""
    import pickle
    exact = _exact(env)
    k_lab = np.array([2, 0, 0, 0, 0, 0], dtype=np.uint8)
    k_dem = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    payload = {
        'model': None,
        'label_kappas': [k_lab],
        'label_evh': [exact.evh_from_config(k_lab)],
        'req_count': {k_lab.tobytes(): 7, k_dem.tobytes(): 3},
        'req_order': {k_lab.tobytes(): 0, k_dem.tobytes(): 1},
        'req_kappa': {k_lab.tobytes(): k_lab, k_dem.tobytes(): k_dem},
        'n_fit_labels': 0,
        'feature_set': 'engineered',
        'target_transform': 'symlog',
        'seed': 0,
    }
    path = str(tmp_path / 'legacy.pkl')
    with open(path, 'wb') as f:
        pickle.dump(payload, f)

    surr = _surrogate(env)
    surr.load(path)
    assert surr.n_labels == 1
    assert surr.request_count(k_lab) == 0      # labeled key dropped on convert
    assert surr.request_count(k_dem) == 3
    assert surr._req_next_order == 2


def test_surrogate_save_load_roundtrip(env, tmp_path):
    exact = _exact(env)
    surr = _surrogate(env)
    _fill_labels(surr, exact, 40, seed=12)
    surr.fit()
    kappa = np.array([0, 0, 1, 2, 0, 1], dtype=np.uint8)
    before = surr.cost_from_config(kappa)

    path = str(tmp_path / 'surrogate.pkl')
    surr.save(path)
    surr2 = _surrogate(env)
    surr2.load(path)
    assert surr2.n_labels == surr.n_labels
    assert surr2.cost_from_config(kappa) == before


# ---------------------------------------------------------------------------
# Env integration: delegation + phase-filtered label harvesting
# ---------------------------------------------------------------------------

def test_env_delegates_to_travel_model(env):
    lut = compute_additive_travel_lut(env)
    model = AdditiveTravel(*lut)
    rng = np.random.default_rng(13)
    states = _random_states(10, rng)
    exact_costs = [env.travel_cost(s) for s in states]

    env.set_travel_model(model)
    model_costs = [env.travel_cost(s) for s in states]
    for c_exact, c_model, s in zip(exact_costs, model_costs, states):
        assert c_model == model.travel_cost(s)
    env.set_travel_model(None)
    restored = [env.travel_cost(s) for s in states]
    assert restored == exact_costs


def test_env_step_uses_travel_model(env):
    """step() cost must reflect the plugged model; do-nothing on a pristine
    state ⇒ cost is pure c_travel, which a constant-offset model exposes."""
    class ConstantTravel(AdditiveTravel):
        def cost_from_config(self, kappa):
            return 1234.5
    env.begin_episode("training", 0)
    s = env.reset()
    s.d[:] = 0.2                          # no failures → c_risk = 0
    a = np.zeros(N, dtype=int)            # do nothing → c_maint = 0

    env.set_travel_model(ConstantTravel(np.zeros(N), np.zeros(N)))
    _, cost, _ = env.step(s, a)
    assert cost == pytest.approx(1234.5)
    env.set_travel_model(None)


def test_label_sink_harvests_training_not_evaluation(env):
    surr = _surrogate(env)
    env.set_travel_label_sink(make_label_sink(surr))

    a = np.zeros(N, dtype=int)
    a[0] = InfraEnv.ACTION_RENOVATE       # non-nominal κ → harvestable label

    env.begin_episode("training", 0)
    s = env.reset()
    s.d[:] = 0.5
    env.step(s, a)
    assert surr.n_labels == 1             # training solve harvested

    env.begin_episode("evaluation", 0)
    s = env.reset()
    s.d[:] = 0.5
    a2 = np.zeros(N, dtype=int)
    a2[1] = InfraEnv.ACTION_RENOVATE      # a config not yet labeled
    env.step(s, a2)
    assert surr.n_labels == 1             # evaluation solve NOT harvested

    env.begin_episode("training", 1)
    s = env.reset()
    s.d[:] = 0.5
    env.step(s, a2)
    assert surr.n_labels == 2             # same config in training IS harvested
    env.set_travel_label_sink(None)


def test_travel_cost_helper_also_harvests(env):
    surr = _surrogate(env)
    env.set_travel_label_sink(make_label_sink(surr))
    env.begin_episode("training", 0)
    env.reset()
    s = State(np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N))
    s.h[2] = 0.8                          # asset 2 under renovation
    env.travel_cost(s)                    # action-generator style call
    assert surr.n_labels == 1
    env.set_travel_label_sink(None)


# ---------------------------------------------------------------------------
# Ranking metric
# ---------------------------------------------------------------------------

def test_pairwise_ranking_accuracy():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert pairwise_ranking_accuracy(y, y) == 1.0
    assert pairwise_ranking_accuracy(y, -y) == 0.0
    # Predicted ties on strictly-ordered true pairs count as wrong.
    assert pairwise_ranking_accuracy(y, np.zeros(4)) == 0.0
    # One inversion in four elements: 5/6 pairs correct.
    assert pairwise_ranking_accuracy(y, np.array([2.0, 1.0, 3.0, 4.0])) == pytest.approx(5 / 6)
    with pytest.raises(ValueError):
        pairwise_ranking_accuracy(np.ones(3), np.ones(3))
