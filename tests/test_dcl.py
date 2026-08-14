"""Faithful DCL (agents/dcl.py, training/dcl_trainer.py).

Dependency-free tests (numpy/scipy + NullTAP + heuristic base policy):
  * Sequential Halving picks the best arm and is reproducible;
  * rollout CRN is deterministic and rollout-index-independent;
  * a partial joint action yields a valid post-decision State and the sequential
    decomposition builds one row per asset with the label as target;
  * the labelling oracle returns feasible, deterministic joint actions for every
    (action_search x rollout_selection) combination;
  * an unfitted DCLAgent falls back to its base heuristic.

xgboost-gated end-to-end test (skipped when xgboost is unavailable): one DCL
round trains the classifier and produces a finite, reproducible evaluation.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from env.mdp import InfraEnv, EnvConfig, State
from env.network import load_sioux_falls
from env.tap import make_tap
from agents.heuristics import ReactiveAgent
from agents.rollout import rollout_noise, sequential_halving
from agents.dcl import DCLAgent, build_decomposition
from training.dcl_trainer import DCLConfig


# ---------------------------------------------------------------------------
# Fixtures (mirror tests/test_adaptive_rollout.py)
# ---------------------------------------------------------------------------

def _make_env(seed: int = 7, T: int = 8) -> InfraEnv:
    network = load_sioux_falls(n_assets=6)      # small ⇒ fast oracle in tests
    n = network.n_assets
    cfg = EnvConfig(
        n_assets=n, gamma=0.97, mu_h=np.full(n, 1.5), sigma_h=np.full(n, 0.3),
        delta_repair=0.1, alpha0=np.full(n, 0.05), beta=np.full(n, 6.0),
        c_ren=np.full(n, 500.0), c_rep=np.full(n, 100.0),
        asset_lengths_m=np.full(n, 200.0), T=T, d_init=None,
    )
    return InfraEnv(network, make_tap(network, backend='null'), cfg, rng_seed=seed)


def _heuristic(env):
    return ReactiveAgent(threshold=0.6, env_config=env.config,
                         repair_threshold=0.8, restrict_threshold=0.5)


def _decision_state(env, seed: int = 0):
    env.begin_episode("evaluation", seed)
    state = env.reset()
    rng = np.random.default_rng(123)
    state.d = rng.uniform(0.55, 0.95, size=env.config.n_assets)
    state.t = 2
    return state


def _dcl_cfg(**kw):
    base = dict(n_rollouts=4, rollout_horizon=4, rollout_selection='fixed',
                action_threshold=0.5, initial_action='policy', sh_budget_per_arm=4)
    base.update(kw)
    return DCLConfig(**base)


# ---------------------------------------------------------------------------
# Sequential Halving
# ---------------------------------------------------------------------------

def test_sequential_halving_picks_best():
    true_means = [10.0, 7.0, 5.0, 2.0, 8.0, 6.0, 9.0]      # arm 3 is best
    rng = np.random.default_rng(0)
    banks = {i: true_means[i] + rng.standard_normal(2000) for i in range(len(true_means))}
    qfn = lambda arm, n: banks[arm][:n]
    winner = sequential_halving(list(range(len(true_means))), qfn,
                                total_budget=30 * len(true_means))
    assert winner == 3


def test_sequential_halving_reproducible_and_single_arm():
    banks = {i: float(i) + np.random.default_rng(i).standard_normal(500)
             for i in range(5)}
    qfn = lambda arm, n: banks[arm][:n]
    w1 = sequential_halving([0, 1, 2, 3, 4], qfn, 100)
    w2 = sequential_halving([0, 1, 2, 3, 4], qfn, 100)
    assert w1 == w2 == 0
    assert sequential_halving(['only'], qfn, 100) == 'only'   # k == 1 short-circuit


# ---------------------------------------------------------------------------
# CRN
# ---------------------------------------------------------------------------

def test_rollout_noise_crn():
    s = State(np.array([0.3, 0.5]), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2))
    s.t = 4
    u1, e1 = rollout_noise(7, s, s.t, 2, 6, 2)
    u2, e2 = rollout_noise(7, s, s.t, 2, 6, 2)
    assert np.array_equal(u1, u2) and np.array_equal(e1, e2)
    u3, _ = rollout_noise(7, s, s.t, 3, 6, 2)            # different rollout index
    assert not np.array_equal(u1, u3)


# ---------------------------------------------------------------------------
# Partial post-decision states / dataset construction
# ---------------------------------------------------------------------------

def test_partial_post_decision_and_sequential_rows():
    env = _make_env()
    n = env.config.n_assets
    state = _decision_state(env)
    label = np.zeros(n, dtype=int)
    label[0] = InfraEnv.ACTION_RENOVATE
    if n > 1:
        label[1] = InfraEnv.ACTION_RESTRICT

    # A partial joint action is a valid post-decision State.
    s_post = env.post_decision_state(state, label, check=False)
    assert s_post.h[0] > 0 and s_post.d.shape == (n,)
    assert np.all(np.isfinite(s_post.d))

    dec = build_decomposition('sequential', env, estimator_kind='xgboost')
    rows = list(dec.build_rows(state, label))
    assert len(rows) == n
    assert [t for _, t in rows] == list(label)            # targets == label
    assert all(np.asarray(f).ndim == 1 for f, _ in rows)


# ---------------------------------------------------------------------------
# Oracle labelling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("search", ["sequential", "independent", "local_search"])
@pytest.mark.parametrize("selection", ["fixed", "wilcoxon", "sequential_halving"])
def test_oracle_label_feasible_and_deterministic(search, selection):
    env = _make_env()
    n = env.config.n_assets
    state = _decision_state(env)
    cfg = _dcl_cfg(rollout_selection=selection)

    def label_once():
        dec = build_decomposition(search, env, estimator_kind='xgboost')
        agent = DCLAgent(dec, _heuristic(env), env, action_search=search)
        oracle = dec.make_oracle(agent, cfg, seed=0, value_fn=None)
        return oracle.act(state.copy())

    a1 = label_once()
    a2 = label_once()
    feas = env.feasible_actions(state)
    assert a1.shape == (n,)
    assert all(feas[i, a1[i]] for i in range(n))          # feasible
    assert np.array_equal(a1, a2)                          # deterministic


def test_unfitted_agent_falls_back_to_heuristic():
    env = _make_env()
    state = _decision_state(env)
    dec = build_decomposition('sequential', env, estimator_kind='xgboost')
    heur = _heuristic(env)
    agent = DCLAgent(dec, heur, env, action_search='sequential')
    assert not dec._fitted
    assert np.array_equal(agent.act(state.copy()), heur.act(state.copy()))


# ---------------------------------------------------------------------------
# End-to-end round (needs xgboost; nn cases also need torch)
# ---------------------------------------------------------------------------

def _trainer(env, search, policy, tmp_path, **cfg_kw):
    from utils.logging import RunLogger
    from training.dcl_trainer import DCLTrainer
    dec = build_decomposition(search, env, estimator_kind=policy,
                              epochs=5, batch_size=64)
    agent = DCLAgent(dec, _heuristic(env), env, action_search=search)
    cfg = dict(n_rounds=1, samples_per_round=24, collect_steps=4,
               rollout_horizon=3, n_rollouts=3, rollout_selection='fixed',
               n_eval_episodes=2, time_budget=0, T_tail=1.0, seed=0, config_hash='h')
    cfg.update(cfg_kw)
    logger = RunLogger(str(tmp_path / "dcl_test"))
    return DCLTrainer(agent, env, DCLConfig(**cfg), logger), dec


@pytest.mark.parametrize("search", ["sequential", "independent", "local_search"])
@pytest.mark.parametrize("policy", ["xgboost", "nn"])
def test_one_round_trains_classifier(search, policy, tmp_path):
    pytest.importorskip("xgboost")
    if policy == "nn":
        pytest.importorskip("torch")
    env = _make_env(T=6)
    trainer, dec = _trainer(env, search, policy, tmp_path)
    trainer.train()
    assert dec._fitted                                     # classifier trained
    assert np.isfinite(trainer.evaluate(n_episodes=2)['mean_cost'])


def test_vfa_built_when_horizon_set_and_fits(tmp_path):
    pytest.importorskip("xgboost")
    env = _make_env(T=6)
    trainer, dec = _trainer(env, "sequential", "xgboost", tmp_path,
                            rollout_horizon=2, value_fn_kind="xgboost")
    assert trainer.value_fn is not None                    # VFA built (opt-in)
    trainer.train()
    assert dec._fitted and trainer.value_fn._fitted        # both fit


def test_no_vfa_when_horizon_none(tmp_path):
    env = _make_env(T=6)
    trainer, _ = _trainer(env, "independent", "xgboost", tmp_path,
                          rollout_horizon=None)
    assert trainer.value_fn is None                        # faithful: no VFA


def test_collection_is_parallelism_invariant(tmp_path):
    """n_workers=1 and n_workers=2 must yield the IDENTICAL round-0 dataset (pure
    function of seed/round). Round 0 uses the heuristic base → xgboost-free, so this
    exercises the spawn-pool path cheaply."""
    from training.dcl_trainer import DCLTrainer
    from utils.logging import RunLogger

    def collect(nw):
        env = _make_env(T=6)
        dec = build_decomposition('sequential', env, estimator_kind='xgboost')
        agent = DCLAgent(dec, _heuristic(env), env, action_search='sequential')
        cfg = DCLConfig(n_rounds=1, samples_per_round=12,
                        collect_steps=3, rollout_horizon=None, n_rollouts=3,
                        rollout_selection='fixed', n_workers=nw, tap_backend='null',
                        T_tail=1.0, seed=0)
        tr = DCLTrainer(agent, env, cfg, RunLogger(str(tmp_path / f"nw{nw}")))
        oracle = dec.make_oracle(agent, cfg, seed=tr.seed, value_fn=None)
        return tr._collect_dataset(oracle, 0)

    s1, l1, _, _ = collect(1)
    s2, l2, _, _ = collect(2)
    assert len(s1) == len(s2) > 0
    assert np.array_equal(np.stack(l1), np.stack(l2))                  # identical labels
    assert all(np.array_equal(a.features(), b.features())             # identical states
               for a, b in zip(s1, s2))


def test_checkpoint_resume(tmp_path):
    pytest.importorskip("xgboost")
    import os
    env = _make_env(T=6)
    trainer, dec = _trainer(env, "sequential", "xgboost", tmp_path, n_rounds=2)
    trainer.train()
    assert dec._fitted
    ckpt = os.path.join(str(trainer.logger.run_dir), "checkpoints", "ep_1")
    assert os.path.isdir(ckpt)

    # Fresh trainer resumes from the checkpoint.
    trainer2, dec2 = _trainer(env, "sequential", "xgboost", tmp_path / "b", n_rounds=2)
    assert not dec2._fitted
    start = trainer2.load_checkpoint(ckpt)
    assert start == 2 and dec2._fitted                     # restored classifier


# ---------------------------------------------------------------------------
# Inverse-frequency label weighting (opt-in class_weight)
# ---------------------------------------------------------------------------

def test_class_weights_helper_schemes():
    """Pure math: 'balanced' ∝ 1/count; 'balanced_sqrt' damps that by a square root."""
    from agents.dcl import _class_weights
    counts = np.array([100.0, 4.0])                        # 25:1 imbalance
    w_bal = _class_weights(counts, "balanced")
    w_sqrt = _class_weights(counts, "balanced_sqrt")
    assert np.allclose(w_bal, 1.0 / counts)               # pure inverse frequency
    assert np.isclose(w_bal[1] / w_bal[0], 25.0)          # minority:majority weight ratio
    assert np.isclose(w_sqrt[1] / w_sqrt[0], 5.0)         # sqrt-damped ⇒ sqrt(25)


@pytest.mark.parametrize("policy", ["xgboost", "nn"])
def test_class_weight_recovers_starved_minority(policy):
    """On a heavily imbalanced, overlapping 2-class problem the unweighted fit
    starves the rare class; sqrt-damped weighting recovers its recall. For the NN
    we seed torch so the two fits share an identical init and only the loss
    weighting differs."""
    pytest.importorskip("xgboost")
    if policy == "nn":
        pytest.importorskip("torch")
    from agents.dcl import _make_estimator

    rng = np.random.default_rng(0)
    X_maj = rng.normal(0.0, 1.0, size=(700, 2))
    X_min = rng.normal(1.8, 1.0, size=(18, 2))            # rare, overlapping class
    X = np.vstack([X_maj, X_min])
    y = np.concatenate([np.zeros(700, int), np.ones(18, int)])
    X_test_min = rng.normal(1.8, 1.0, size=(300, 2))      # held-out minority cluster
    clf_kw = ({"n_estimators": 60, "max_depth": 3, "subsample": 1.0,
               "random_state": 0, "learning_rate": 0.3}
              if policy == "xgboost" else None)

    def minority_recall(cw):
        if policy == "nn":
            import torch
            torch.manual_seed(0)                          # identical init ⇒ isolate weighting
        est = _make_estimator(policy, in_dim=2, n_classes=2, hidden_dims=[32, 32],
                              epochs=120, batch_size=64, clf_kwargs=clf_kw,
                              class_weight=cw)
        est.fit(X, y)
        return float((est.predict(X_test_min) == 1).mean())

    rec_none = minority_recall(None)
    rec_wt = minority_recall("balanced_sqrt")
    assert rec_none < 0.9                                  # unweighted starves the rare class
    assert rec_wt > rec_none                               # sqrt-damped weights recover it


# ---------------------------------------------------------------------------
# Classifier fast path + accuracy diagnostics (2026-07-17)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not pytest.importorskip("xgboost"), reason="xgboost required")
def test_xgb_estimator_inplace_predict_matches_sklearn():
    """The Booster.inplace_predict fast path must reproduce sklearn's predict
    exactly (argmax over the same probabilities, dense-class mapping intact)."""
    from agents.dcl import _XGBEstimator
    rng = np.random.default_rng(0)
    X = rng.random((800, 12)).astype(np.float32)
    y = rng.integers(0, 4, 800)
    y[y == 1] = 3                       # sparse label set → exercises _classes map
    est = _XGBEstimator(n_classes=4, params={'n_estimators': 30, 'max_depth': 4})
    est.fit(X, y)
    Xt = rng.random((300, 12)).astype(np.float32)
    fast = est.predict(Xt)
    slow = est._classes[est._clf.predict(Xt).astype(int)].astype(int)
    np.testing.assert_array_equal(fast, slow)
    assert set(np.unique(fast)).issubset({0, 2, 3})


def test_decomposition_fit_logs_accuracy_metrics():
    """fit() records in-sample accuracy each round and, from the second round
    on, out-of-sample accuracy of the previous classifier on the fresh data."""
    env = _make_env(T=6)
    decomp = build_decomposition('sequential', env, estimator_kind='xgboost')
    rng = np.random.default_rng(3)
    n = env.config.n_assets

    def dataset(seed):
        r = np.random.default_rng(seed)
        states = []
        labels = []
        for _ in range(30):
            s = State(r.uniform(0, 1, n), np.zeros(n), np.zeros(n),
                      np.zeros(n), np.zeros(n))
            states.append(s)
            labels.append(r.integers(0, 3, n))
        return states, np.stack(labels)

    s0, l0 = dataset(1)
    decomp.fit(s0, l0)
    m0 = decomp.last_fit_metrics
    assert {'clf_train_acc', 'clf_train_balanced_acc', 'clf_rows',
            'clf_frac_nonzero_label'} <= set(m0)
    assert 'clf_oos_acc' not in m0          # round 0: no previous classifier

    s1, l1 = dataset(2)
    decomp.fit(s1, l1)
    m1 = decomp.last_fit_metrics
    assert 'clf_oos_acc' in m1 and 'clf_oos_balanced_acc' in m1
    assert 0.0 <= m1['clf_oos_acc'] <= 1.0
    assert 0.0 <= m1['clf_train_acc'] <= 1.0


def test_decomposition_score_without_fitting():
    """score() evaluates the current classifier without touching it — {} before
    the first fit, fresh-data metrics after (the mini-batch-round OOS path)."""
    env = _make_env(T=6)
    decomp = build_decomposition('sequential', env, estimator_kind='xgboost')
    n = env.config.n_assets
    r = np.random.default_rng(5)
    states = [State(r.uniform(0, 1, n), np.zeros(n), np.zeros(n),
                    np.zeros(n), np.zeros(n)) for _ in range(20)]
    labels = np.stack([r.integers(0, 3, n) for _ in range(20)])
    assert decomp.score(states, labels) == {}          # never fitted
    decomp.fit(states, labels)
    m = decomp.score(states, labels)
    assert {'clf_oos_acc', 'clf_oos_balanced_acc'} == set(m)
    assert 0.0 <= m['clf_oos_acc'] <= 1.0
    # score() must not alter the estimator or its fit metrics
    before = dict(decomp.last_fit_metrics)
    decomp.score(states, labels)
    assert decomp.last_fit_metrics == before


# ---------------------------------------------------------------------------
# Round-3 features: CPI blending, weighted fitting, buffer retention policies
# ---------------------------------------------------------------------------

def _labelled_states(env, n=25, seed=5):
    """n reset-like states with varied conditions (h=0 so renovate is feasible)."""
    N = env.config.n_assets
    r = np.random.default_rng(seed)
    states = []
    for k in range(n):
        s = State(r.uniform(0.1, 0.9, N), np.zeros(N), np.zeros(N),
                  np.zeros(N), np.zeros(N))
        s.t = int(k % env.config.T)
        states.append(s)
    return states


def test_cpi_mixture_deterministic_and_blends():
    pytest.importorskip("xgboost")
    env = _make_env(T=6)
    dec = build_decomposition('independent', env, estimator_kind='xgboost')
    states = _labelled_states(env, n=30)
    N = env.config.n_assets

    # prev policy: mostly-none labels (asset 0 repairs, keeping 2 classes so the
    # classifier fit is well-posed); new policy: all-renovate labels
    lab_prev = np.zeros((len(states), N), dtype=int)
    lab_prev[:, 0] = 1
    dec.fit(states, lab_prev)
    dec.snapshot_prev()
    dec.fit(states, np.full((len(states), N), 2, dtype=int))
    a_new = dec.act(states[0])
    a_prev = dec.act(states[0], use_prev=True)
    assert np.any(a_new != a_prev), "prev/new policies should differ for this test"

    agent = DCLAgent(dec, None, env, 'independent', cpi_alpha=0.5, cpi_seed=3)
    # deterministic: same (seed, state) -> same coin -> same action
    for s in states[:6]:
        assert np.array_equal(agent.act(s), agent.act(s))
    # alpha=1: always the NEW classifier; alpha~0+: (coin >= alpha) -> always prev
    hi = DCLAgent(dec, None, env, 'independent', cpi_alpha=1.0, cpi_seed=3)
    lo = DCLAgent(dec, None, env, 'independent', cpi_alpha=1e-12, cpi_seed=3)
    assert np.array_equal(hi.act(states[0]), a_new)
    assert np.array_equal(lo.act(states[0]), a_prev)
    # alpha=0.5: both policies appear across states (mixture actually mixes)
    used_new = used_prev = 0
    for s in states:
        a = agent.act(s)
        if np.array_equal(a, dec.act(s)):
            used_new += 1
        elif np.array_equal(a, dec.act(s, use_prev=True)):
            used_prev += 1
    assert used_new > 0 and used_prev > 0

    # without a snapshot, the prev side of the coin falls back to the heuristic
    dec2 = build_decomposition('independent', env, estimator_kind='xgboost')
    dec2.fit(states, np.full((len(states), N), 2, dtype=int))
    heur = _heuristic(env)
    ag2 = DCLAgent(dec2, heur, env, 'independent', cpi_alpha=1e-12, cpi_seed=3)
    assert np.array_equal(ag2.act(states[0]), heur.act(states[0]))


def test_weighted_fit_downweights_stale_labels():
    """Duplicate states with CONFLICTING labels: near-zero weight on one copy
    must make the classifier follow the other (the recency-decay mechanism)."""
    pytest.importorskip("xgboost")
    env = _make_env(T=6)
    N = env.config.n_assets
    states = _labelled_states(env, n=20)
    lab_none = np.zeros((len(states), N), dtype=int)
    lab_ren = np.full((len(states), N), 2, dtype=int)
    both_states = states + states
    both_labels = np.concatenate([lab_none, lab_ren])

    dec = build_decomposition('independent', env, estimator_kind='xgboost')
    w = np.concatenate([np.full(len(states), 1e-6), np.ones(len(states))])
    dec.fit(both_states, both_labels, state_weights=w)
    a = dec.act(states[0])
    assert np.count_nonzero(a == 2) > N // 2       # follows the heavy (renovate) copy

    dec.fit(both_states, both_labels, state_weights=w[::-1].copy())
    a = dec.act(states[0])
    assert np.count_nonzero(a == 0) > N // 2       # reversed weights -> none


def test_label_buffer_retention_policies(tmp_path):
    """_buffer_insert: fifo keeps the newest, balanced protects acting states,
    reservoir is a deterministic uniform sample of the whole stream."""
    pytest.importorskip("xgboost")
    env = _make_env(T=6)

    def fresh(policy, cap):
        trainer, _ = _trainer(env, 'sequential', 'xgboost', tmp_path,
                              label_buffer_capacity=cap,
                              label_buffer_policy=policy)
        return trainer

    lab = lambda k: np.full(3, k, dtype=int)       # non-none count: 3*(k != 0)

    t = fresh('fifo', 4)
    t._buffer_insert(list(range(3)), [lab(0)] * 3, 0, t.config)
    t._buffer_insert(list(range(3, 6)), [lab(2)] * 3, 1, t.config)
    assert t._label_buf_states == [2, 3, 4, 5]     # oldest evicted
    assert t._label_buf_rounds == [0, 1, 1, 1]

    t = fresh('balanced', 4)
    # rounds 0-1: two acting states among six; eviction must keep both
    t._buffer_insert([0, 1, 2], [lab(2), lab(0), lab(0)], 0, t.config)
    t._buffer_insert([3, 4, 5], [lab(0), lab(2), lab(0)], 1, t.config)
    kept = t._label_buf_states
    assert 0 in kept and 4 in kept                 # acting states survive
    assert len(kept) == 4

    t1, t2 = fresh('reservoir', 4), fresh('reservoir', 4)
    for t in (t1, t2):
        t._buffer_insert(list(range(6)), [lab(0)] * 6, 0, t.config)
        t._buffer_insert(list(range(6, 12)), [lab(2)] * 6, 1, t.config)
    assert len(t1._label_buf_states) == 4 and t1._label_buf_seen == 12
    assert t1._label_buf_states == t2._label_buf_states     # keyed_philox: deterministic
    assert t1._label_buf_rounds == t2._label_buf_rounds


def test_minibatch_round_with_decay_and_cpi(tmp_path):
    """End-to-end: 2 mini-batch rounds with the label buffer, recency decay and
    CPI enabled — buffered fit runs, fresh-OOS metrics logged, prev snapshot
    taken once the round-0 classifier exists."""
    pytest.importorskip("xgboost")
    env = _make_env(T=6)
    trainer, dec = _trainer(env, 'sequential', 'xgboost', tmp_path,
                            n_rounds=2, label_buffer_capacity=100,
                            buffer_recency_decay=0.5)
    trainer.agent.cpi_alpha = 0.5                  # read via getattr in train()
    trainer.train()
    assert dec._fitted
    assert 'clf_buffer_states' in dec.last_fit_metrics
    assert 'clf_oos_acc' in dec.last_fit_metrics   # fresh-only OOS (round 1)
    assert getattr(dec, 'prev_est', None) is not None   # CPI snapshot before round-1 fit
