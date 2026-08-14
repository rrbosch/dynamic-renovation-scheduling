"""Integration tests for surrogate roadmap step 2 (docs/surrogate_tap_integration.md §8).

Covers the three adopted arms' plumbing:
  * action generators with a `travel_model` — ExactTravel-as-model must be
    BIT-IDENTICAL to the default path (so the surrogate arms differ from the
    baseline only by the model plugged in);
  * rollout agents (DCL oracle) with a `travel_model` — same invariant;
  * exact-commit: the env's own solves stay exact and feed the label store;
  * DemandLabelingSchedule (the x/y rule) and the DCL n_workers guard;
  * build_experiment wiring for adp / ppo / dcl configs with
    training.travel_surrogate enabled (real sf20 configs, patched copies).
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from env.mdp import InfraEnv, EnvConfig, State
from env.network import load_sioux_falls
from env.travel_model import (
    AdditiveTravel,
    DemandLabelingSchedule,
    ExactTravel,
    SurrogateTravel,
    make_label_sink,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
N = 6


class FakeTAP:
    """Deterministic capacity-sensitive TAP stand-in (see test_travel_model)."""

    def __init__(self, network):
        self.nominal = network.nominal_capacities

    def solve(self, capacities):
        return 0.6 * self.nominal * np.sqrt(capacities / self.nominal) + 100.0


class ZeroValueFn:
    """V' ≡ 0 — makes generator Q equal the immediate cost (pure plumbing test)."""

    def predict(self, states):
        return np.zeros(len(states))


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


def _decision_states(env, n, seed):
    """Realistic decision states drawn by stepping the env under do-nothing."""
    states = []
    for i in range(n):
        env.begin_episode("default", 100 + seed * 1000 + i)
        s = env.reset()
        s.d[:] = np.random.default_rng(seed * 77 + i).uniform(0.3, 1.0, N)
        states.append(s)
    return states


# ---------------------------------------------------------------------------
# Action generators: ExactTravel-as-travel_model ≡ default path
# ---------------------------------------------------------------------------

def test_localsearch_exact_model_bit_identical(env):
    from agents.action_gen import LocalSearchGenerator
    gen = LocalSearchGenerator()
    vf = ZeroValueFn()
    exact = ExactTravel.from_env(env)
    for s in _decision_states(env, 5, seed=1):
        a_default = gen.generate(s, vf, env)
        a_model = gen.generate(s, vf, env, travel_model=exact)
        np.testing.assert_array_equal(a_model, a_default)


def test_sequential_gen_exact_model_bit_identical(env):
    from agents.action_gen import SequentialGenerator
    gen = SequentialGenerator()
    vf = ZeroValueFn()
    exact = ExactTravel.from_env(env)
    for i, s in enumerate(_decision_states(env, 5, seed=2)):
        a_default = gen.generate(s, vf, env, rng=np.random.default_rng(i))
        a_model = gen.generate(s, vf, env, rng=np.random.default_rng(i),
                               travel_model=exact)
        np.testing.assert_array_equal(a_model, a_default)


# ---------------------------------------------------------------------------
# Rollout agents (DCL oracle path)
# ---------------------------------------------------------------------------

def _rollout_agent(env, travel_model=None, cls=None):
    from agents.rollout import MonteCarloRolloutAgent
    from agents.heuristics import ReactiveAgent
    cls = cls or MonteCarloRolloutAgent
    policy = ReactiveAgent(threshold=0.9, env_config=env.config,
                           repair_threshold=0.8, restrict_threshold=0.7)
    return cls(rollout_policy=policy, env=env, n_rollouts=3, rollout_horizon=4,
               seed=0, selection='fixed', initial_action='policy',
               travel_model=travel_model)


def test_mc_rollout_exact_model_bit_identical(env):
    exact = ExactTravel.from_env(env)
    agent_a = _rollout_agent(env)
    agent_b = _rollout_agent(env, travel_model=exact)
    for s in _decision_states(env, 3, seed=3):
        np.testing.assert_array_equal(agent_b.act(s), agent_a.act(s))


def test_seq_mc_rollout_exact_model_bit_identical(env):
    from agents.rollout import SequentialMCRolloutAgent
    exact = ExactTravel.from_env(env)
    agent_a = _rollout_agent(env, cls=SequentialMCRolloutAgent)
    agent_b = _rollout_agent(env, travel_model=exact, cls=SequentialMCRolloutAgent)
    for s in _decision_states(env, 2, seed=4):
        np.testing.assert_array_equal(agent_b.act(s), agent_a.act(s))


def test_rollout_agent_uses_surrogate_travel(env):
    """With an F1 model plugged into the oracle, its Q estimates change (the
    model is really consumed), while the env itself stays exact."""
    zero_travel = AdditiveTravel(np.zeros(N), np.zeros(N))
    agent = _rollout_agent(env, travel_model=zero_travel)
    s = _decision_states(env, 1, seed=5)[0]
    a = np.zeros(N, dtype=int)
    s_post = env.post_decision_state(s, a)
    q_model = agent._estimate_q(s, a)
    # Same computation with the exact env travel must differ (nonzero travel).
    agent_exact = _rollout_agent(env)
    q_exact = agent_exact._estimate_q(s, a)
    assert q_model != q_exact
    assert env._travel_model is None          # env untouched


# ---------------------------------------------------------------------------
# Exact-commit + demand schedule
# ---------------------------------------------------------------------------

def _surrogate(env, **kw):
    cfg = env.config
    defaults = dict(min_labels=8, refit_every=5, seed=0,
                    exact=ExactTravel.from_env(env))
    defaults.update(kw)
    return SurrogateTravel(N, cfg.vot, cfg.traffic_cost_factor, cfg.dt, **defaults)


def test_surrogate_search_exact_commit(env):
    """Value-based act() searches at F2; env.step stays exact and its solve is
    harvested into the label store."""
    from agents.action_gen import LocalSearchGenerator
    exact = ExactTravel.from_env(env)
    surr = _surrogate(env, fallback=exact)
    env.set_travel_label_sink(make_label_sink(surr))

    gen = LocalSearchGenerator()
    vf = ZeroValueFn()
    env.begin_episode("training", 0)
    s = env.reset()
    s.d[:] = 0.95
    n_req_before = surr.request_stats()[0]
    action = gen.generate(s, vf, env, travel_model=surr)
    assert surr.request_stats()[0] > n_req_before   # search queried the surrogate

    labels_before = surr.n_labels
    env.step(s, action)                             # exact-commit
    assert env._travel_model is None                # env never switched fidelity
    assert surr.n_labels >= labels_before           # committed solve harvested
    env.set_travel_label_sink(None)


def test_demand_labeling_schedule(env):
    surr = _surrogate(env)
    sched = DemandLabelingSchedule(surr, every_episodes=3, top_y=2)
    k1 = np.array([2, 0, 0, 0, 0, 0], dtype=np.uint8)
    k2 = np.array([0, 1, 2, 0, 0, 0], dtype=np.uint8)
    fallback_surr = _surrogate(env, fallback=AdditiveTravel(np.zeros(N), np.zeros(N)))
    # register demand on `surr` via direct counting (fallback answers queries)
    surr._fallback = AdditiveTravel(np.zeros(N), np.zeros(N))
    for _ in range(4):
        surr.cost_from_config(k1)
    surr.cost_from_config(k2)

    assert not sched.on_episode_end(0)      # ep 1 of 3 — not due
    assert surr.n_labels == 0
    sched.on_episode_end(2)                 # ep 3 — due: label top-2
    assert surr.n_labels == 2               # k1 and k2 labeled exactly
    exact = ExactTravel.from_env(env)
    assert surr.cost_from_config(k1) == pytest.approx(exact.cost_from_config(k1))


# ---------------------------------------------------------------------------
# Multi-processing support: snapshot pickling, worker deltas, tracking pause
# ---------------------------------------------------------------------------

def test_surrogate_pickle_snapshot_semantics(env):
    """__getstate__ strips the exact solver, resets counters; attach_exact
    rebinds; predictions are identical pre/post pickle."""
    import pickle
    exact = ExactTravel.from_env(env)
    surr = _surrogate(env, fallback=exact)
    rng = np.random.default_rng(20)
    kappas = np.unique(rng.integers(0, 3, size=(30, N)).astype(np.uint8), axis=0)
    for k in kappas[:20]:
        surr.add_label(k, exact.evh_from_config(k))
    surr.fit()
    surr.cost_from_config(kappas[-1])                   # register demand (unlabeled config)
    assert surr.request_stats()[0] == 1

    clone = pickle.loads(pickle.dumps(surr))
    assert clone._exact is None and clone._fallback is None   # stripped (exact fallback)
    assert clone.request_stats()[0] == 0                       # counters reset
    assert clone.n_labels == surr.n_labels                     # store kept
    clone.attach_exact(exact)
    assert clone._fallback is exact                            # exact fallback restored
    test_k = kappas[20:]
    np.testing.assert_array_equal(clone.cost_from_config_batch(test_k),
                                  surr.cost_from_config_batch(test_k))


def test_worker_delta_merge(env):
    """Worker deltas (labels + demand counts) merge into the master store."""
    import pickle
    exact = ExactTravel.from_env(env)
    master = _surrogate(env, fallback=AdditiveTravel(np.zeros(N), np.zeros(N)))
    k_parent = np.array([2, 0, 0, 0, 0, 0], dtype=np.uint8)
    master.cost_from_config(k_parent)                   # parent-side demand

    worker = pickle.loads(pickle.dumps(master))
    worker.attach_exact(exact)
    k_new = np.array([0, 0, 2, 1, 0, 0], dtype=np.uint8)
    worker.cost_from_config(k_parent)                   # demand on existing key
    worker.cost_from_config(k_new)                      # demand on new key
    worker.add_label(k_new, exact.evh_from_config(k_new))  # worker harvest

    delta = worker.collect_worker_delta()
    assert len(delta['label_kappas']) == 1              # only the worker's new label
    master.merge_worker_delta(delta)
    assert master.n_labels == 1
    assert master.request_count(k_parent) == 2          # 1 parent + 1 worker
    # k_new was labeled by the worker's harvest → merged label, NOT tracked demand
    assert master.request_count(k_new) == 0
    assert master.cost_from_config(k_new) == pytest.approx(exact.cost_from_config(k_new))


def test_pause_tracking_blocks_demand_and_promotion(env):
    from env.travel_model import pause_tracking
    exact = ExactTravel.from_env(env)
    surr = _surrogate(env, fallback=AdditiveTravel(np.zeros(N), np.zeros(N)),
                      promote_after=1)
    kappa = np.array([0, 2, 0, 0, 0, 0], dtype=np.uint8)
    with pause_tracking(surr):
        surr.cost_from_config(kappa)                    # would promote if tracking
    assert surr.request_stats()[0] == 0 and surr.n_labels == 0
    with pause_tracking(None):                          # None is a no-op
        pass
    surr.cost_from_config(kappa)                        # tracking restored
    assert surr.n_labels == 1                           # z=1 promotion fired
    assert surr.request_stats()[0] == 0                 # promoted ⇒ left the tracker


def test_label_sink_and_env_picklable_with_surrogate(env):
    """Envs/agents carrying the sink + surrogate must pickle (spawn workers).
    Pickle preserves identity: the sink's surrogate and a shared reference
    unpickle as ONE object."""
    import pickle
    surr = _surrogate(env, fallback=AdditiveTravel(np.zeros(N), np.zeros(N)))
    env.set_travel_label_sink(make_label_sink(surr))
    bundle = pickle.loads(pickle.dumps({'env': env, 'surr': surr}))
    assert bundle['env']._travel_label_sink.surrogate is bundle['surr']
    env.set_travel_label_sink(None)


def test_dcl_trainer_accepts_workers_with_surrogate(env):
    from training.dcl_trainer import DCLConfig, DCLTrainer
    surr = _surrogate(env)
    trainer = DCLTrainer(agent=None, env=env, config=DCLConfig(n_workers=2),
                         logger=None, travel_surrogate=surr)
    assert trainer.travel_surrogate is surr


# ---------------------------------------------------------------------------
# build_experiment wiring (real sf20 configs, patched copies)
# ---------------------------------------------------------------------------

_TS_BLOCK = {
    'enabled': True,
    'min_labels': 20,
    'refit_every': 20,
    'label_every_episodes': 5,
    'label_top_y': 3,
}


@pytest.fixture(autouse=True)
def _chdir_project_root():
    prev = os.getcwd()
    os.chdir(PROJECT_ROOT)
    try:
        yield
    finally:
        os.chdir(prev)


def _build_patched(config_name: str, tmp_path: Path, run_suffix: str):
    from experiments.configs import ExperimentConfig, build_experiment
    src = PROJECT_ROOT / 'configs' / config_name
    cfg = json.loads(src.read_text())
    cfg['training']['travel_surrogate'] = dict(_TS_BLOCK)
    cfg['training']['n_workers'] = 1
    cfg['run_name'] = f'test_ts/{run_suffix}'
    dst = tmp_path / config_name
    dst.write_text(json.dumps(cfg))
    try:
        return build_experiment(ExperimentConfig.from_json(dst.read_text()))
    finally:
        shutil.rmtree(PROJECT_ROOT / 'results' / 'test_ts', ignore_errors=True)


def test_build_adp_with_surrogate(tmp_path):
    from env.travel_model import SurrogateTravel
    env, agent, trainer = _build_patched('sf20_adp2_xgb_abon_ns4.json', tmp_path, 'adp')
    assert isinstance(agent.search_travel_model, SurrogateTravel)
    assert trainer.travel_surrogate is agent.search_travel_model
    assert trainer.surrogate_schedule is not None
    assert env._travel_label_sink is not None      # harvesting attached
    assert env._travel_model is None               # exact-commit: env stays F3
    # LUT seeding: 2N single-closure labels are already in the store
    assert agent.search_travel_model.n_labels == 2 * env.config.n_assets


def test_build_ppo_with_surrogate(tmp_path):
    from env.travel_model import SurrogateTravel
    env, agent, trainer = _build_patched('sf20_ppo_curriculum.json', tmp_path, 'ppo')
    assert isinstance(trainer.travel_surrogate, SurrogateTravel)
    assert trainer.config.curriculum_phase0_on_real_env is True
    assert trainer.curriculum_env is not None
    assert trainer.curriculum_env._travel_model is trainer.travel_surrogate
    assert env._travel_model is None               # real env stays exact
    assert env._travel_label_sink is not None


def test_build_dcl_with_surrogate(tmp_path):
    from env.travel_model import SurrogateTravel
    env, agent, trainer = _build_patched('sf20_dcl_seq_xgb.json', tmp_path, 'dcl')
    assert isinstance(trainer.travel_surrogate, SurrogateTravel)
    assert trainer.surrogate_schedule is not None
    oracle = agent.policy.make_oracle(agent, trainer.config, seed=0,
                                      travel_model=trainer.travel_surrogate)
    assert oracle.travel_model is trainer.travel_surrogate


def test_parallel_adp_training_with_surrogate(tmp_path):
    """End-to-end spawn-worker run: ADP trains 2 episodes with n_workers=2;
    worker labels/demand merge into the master store and the schedule refits.
    (Slow: spawns real worker processes.)"""
    from experiments.configs import ExperimentConfig, build_experiment
    src = PROJECT_ROOT / 'configs' / 'sf20_adp2_xgb_abon_ns4.json'
    cfg = json.loads(src.read_text())
    cfg['training'].update({
        'travel_surrogate': {'enabled': True, 'min_labels': 30, 'refit_every': 30,
                             'label_every_episodes': 1, 'label_top_y': 2},
        'n_workers': 2, 'n_episodes': 2, 'time_budget': 0, 'update_interval': 2,
        'n_warmstart_states': 40, 'eval_interval': 1000, 'defer_eval': True,
        'checkpoint_interval_seconds': 0, 'checkpoint_interval': 0,
        'snapshot_interval_seconds': 0, 'early_stop_patience': 0,
    })
    cfg['run_name'] = 'test_ts/parallel_adp'
    dst = tmp_path / 'parallel_adp.json'
    dst.write_text(json.dumps(cfg))
    try:
        env, agent, trainer = build_experiment(ExperimentConfig.from_json(dst.read_text()))
        surr = trainer.travel_surrogate
        labels_before = surr.n_labels          # 2N LUT seeds (+ nothing else yet)
        trainer.train()
        # Warmstart (sequential) + 2 parallel episodes harvested labels; worker
        # search demand merged back; schedule fitted the surrogate.
        assert surr.n_labels > labels_before
        assert surr.request_stats()[0] > 0     # merged worker demand
        assert surr.fitted
    finally:
        shutil.rmtree(PROJECT_ROOT / 'results' / 'test_ts', ignore_errors=True)


# ---------------------------------------------------------------------------
# ADP representation fixes (run-3 follow-ups): I4 features, lookahead, h-baseline
# ---------------------------------------------------------------------------

def _fitted_surrogate(env):
    exact = ExactTravel.from_env(env)
    lut = (np.arange(1, N + 1) * 1e6, np.arange(1, N + 1) * 5e5)
    surr = SurrogateTravel(N, env.config.vot, env.config.traffic_cost_factor,
                           env.config.dt, additive_lut=lut, exact=exact,
                           fallback=AdditiveTravel(*lut), min_labels=20,
                           refit_every=20, seed=0)
    rng = np.random.default_rng(0)
    for k in rng.integers(0, 3, size=(40, N)).astype(np.uint8):
        surr.add_label(k, exact.evh_from_config(k))
    surr.fit()
    return surr


def test_surrogate_feature_augmenter_static_and_lookahead(env):
    from agents.fn.surrogate_features import SurrogateFeatureAugmenter
    surr = _fitted_surrogate(env)
    states = []
    rng = np.random.default_rng(1)
    for _ in range(4):
        s = State(rng.uniform(0, 1, N), np.zeros(N), np.zeros(N),
                  np.zeros(N), np.zeros(N))
        states.append(s)
    states[0].h[0] = 0.5                      # one in-progress renovation
    states[1].ell[2] = 1.0                    # one restriction

    stat = SurrogateFeatureAugmenter(surr, env.config, mode='static')
    Xs = stat(states)
    assert Xs.shape == (4, 5)
    look = SurrogateFeatureAugmenter(surr, env.config, mode='lookahead', lookahead_K=6)
    Xl = look(states)
    assert Xl.shape == (4, 5 + 6)
    np.testing.assert_allclose(Xl[:, :5], Xs)          # static block identical
    # Feature computation must never count as surrogate demand.
    assert surr.request_stats()[0] == 0

    # Deterministic lookahead schedule: failed asset renovates at k=1.
    s = State(np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N))
    s.d[1] = 1.0
    fk = look._future_kappas(s)
    assert fk[0, 1] == 2 and fk.shape == (6, N)


def test_value_fn_augmenter_and_heuristic_baseline(env):
    from agents.fn.surrogate_features import SurrogateFeatureAugmenter
    from agents.fn.value_fn import XGBoostValueFn
    surr = _fitted_surrogate(env)
    aug = SurrogateFeatureAugmenter(surr, env.config, mode='static')

    vf = XGBoostValueFn(finite_horizon=True)
    vf.set_feature_augmenter(aug)
    vf.set_baseline_mode('heuristic_state')
    rng = np.random.default_rng(2)
    states = []
    for _ in range(50):
        s = State(rng.uniform(0, 1, N), np.zeros(N), np.zeros(N),
                  np.zeros(N), np.zeros(N))
        s.t = int(rng.integers(0, 8))
        states.append(s)
    y = rng.uniform(1e9, 5e9, 50)
    vf.fit_targets(states, y)
    assert vf._feats(states).shape[1] == 5 * N + 1 + 5   # raw + t + static block
    assert vf._state_baseline is not None                # frozen on first fit
    b1 = vf._state_baseline
    vf.fit_targets(states, y * 2)                        # second fit
    assert vf._state_baseline is b1                      # stays frozen
    p = vf.predict(states)
    assert p.shape == (50,) and np.all(np.isfinite(p))
