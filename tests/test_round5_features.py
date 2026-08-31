"""Round-5 machinery (campaign report §9f):

- monotone-constrained XGBoost VFA (extra.monotone_vf): constraint layout +
  monotone predictions in d
- warm-start boosting with tree forgetting (vf_warm_refit): bounded model
  size across refits, sane predictions
- SeparableValueFn: additive per-asset ridge fit recovers an additive target,
  save/load round trip
- GNNValueFn: link-graph construction, feature tensor, tiny fit + predict,
  save/load round trip (torch-gated)
- gated VFA promotion (training.gated_updates): candidate promoted iff it
  beats the incumbent's cached gate score; incumbent restored on rejection
- _run_eval_episode: 7-tuple args still default to the "evaluation" phase
"""
from __future__ import annotations

import numpy as np
import pytest

from env.mdp import InfraEnv, EnvConfig, State
from env.network import load_sioux_falls
from env.tap import make_tap

pytest.importorskip("xgboost")

from agents.fn.value_fn import XGBoostValueFn, SeparableValueFn

_XGB_SMALL = {'n_estimators': 40, 'early_stopping_rounds': 5}


def _make_env(seed: int = 7, T: int = 8) -> InfraEnv:
    network = load_sioux_falls(n_assets=6)
    n = network.n_assets
    cfg = EnvConfig(
        n_assets=n, gamma=0.97, mu_h=np.full(n, 1.5), sigma_h=np.full(n, 0.3),
        delta_repair=0.1, alpha0=np.full(n, 0.05), beta=np.full(n, 6.0),
        c_ren=np.full(n, 500.0), c_rep=np.full(n, 100.0),
        asset_lengths_m=np.full(n, 200.0), T=T, d_init=None,
    )
    return InfraEnv(network, make_tap(network, backend='null'), cfg, rng_seed=seed)


def _mk_state(rng, N, t=0):
    s = State(rng.uniform(0, 1, N), np.zeros(N), np.zeros(N), np.zeros(N),
              np.zeros(N))
    s.t = t
    return s


def _training_set(N=6, n=400, seed=0):
    """States + an additive-in-d target with a n_fail penalty (monotone in both)."""
    rng = np.random.default_rng(seed)
    states, ys = [], []
    for _ in range(n):
        s = _mk_state(rng, N, t=int(rng.integers(0, 8)))
        s.n_fail = rng.integers(0, 4, N).astype(float)
        states.append(s)
        ys.append(1e9 * s.d.sum() + 3e8 * s.n_fail.sum() + rng.normal(0, 1e7))
    return states, np.array(ys)


# ---------------------------------------------------------------------------
# Monotone-constrained XGBoost
# ---------------------------------------------------------------------------

def test_monotone_constraint_layout():
    vf = XGBoostValueFn(_XGB_SMALL, finite_horizon=True, monotone=True)
    vf._n_assets = 6
    c = vf._monotone_constraints(5 * 6 + 1)
    assert c[0:6] == (1,) * 6                      # d block
    assert c[24:30] == (1,) * 6                    # n_fail block
    assert all(v == 0 for v in c[6:24]) and c[30] == 0


def test_monotone_predictions_nondecreasing_in_d():
    states, y = _training_set()
    vf = XGBoostValueFn(_XGB_SMALL, finite_horizon=True, monotone=True)
    vf.fit_targets(states, y)
    rng = np.random.default_rng(1)
    base = _mk_state(rng, 6, t=2)
    probes = []
    for dv in np.linspace(0.0, 1.0, 11):
        s = base.copy()
        s.d = base.d.copy()
        s.d[2] = dv
        probes.append(s)
    preds = vf.predict(probes)
    assert np.all(np.diff(preds) >= -1e-6), preds


def test_monotone_requires_fit_targets():
    vf = XGBoostValueFn(_XGB_SMALL, monotone=True)
    with pytest.raises(RuntimeError, match="fit_targets"):
        vf.fit(np.random.rand(50, 31), np.random.rand(50))


# ---------------------------------------------------------------------------
# Warm-start boosting with tree forgetting
# ---------------------------------------------------------------------------

def test_warm_refit_bounds_model_size():
    states, y = _training_set()
    vf = XGBoostValueFn(finite_horizon=True, refit_mode='warm',
                        trees_per_refit=20, max_trees=50)
    for k in range(4):                              # 4 refits x 20 trees > 50 cap
        vf.fit_targets(states, y + k * 1e6)
        assert vf._model.get_booster().num_boosted_rounds() <= 50
    preds = vf.predict(states[:10])
    assert np.all(np.isfinite(preds))
    # still fits the (additive) target reasonably after slicing
    assert vf.last_fit_metrics['rank_error'] < 0.2


def test_warm_refit_first_fit_is_plain():
    states, y = _training_set()
    vf = XGBoostValueFn(finite_horizon=True, refit_mode='warm',
                        trees_per_refit=25, max_trees=100)
    vf.fit_targets(states, y)
    assert vf._model.get_booster().num_boosted_rounds() == 25


def test_scratch_mode_unchanged_by_default():
    vf = XGBoostValueFn(_XGB_SMALL)
    assert vf._refit_mode == 'scratch'
    assert vf._params.get('early_stopping_rounds') == 5


# ---------------------------------------------------------------------------
# SeparableValueFn
# ---------------------------------------------------------------------------

def test_separable_fits_additive_target(tmp_path):
    states, y = _training_set(n=800)
    vf = SeparableValueFn(finite_horizon=True)
    vf.fit_targets(states, y)
    assert vf.last_fit_metrics['rank_error'] < 0.1  # additive target => easy
    preds = vf.predict(states[:20])
    assert preds.shape == (20,) and np.all(np.isfinite(preds))

    p = str(tmp_path / 'sep.pkl')
    vf.save(p)
    vf2 = SeparableValueFn(finite_horizon=True)
    vf2.load(p)
    np.testing.assert_allclose(vf2.predict(states[:20]), preds, rtol=1e-12)


def test_separable_unfitted_predicts_zero():
    states, _ = _training_set(n=5)
    vf = SeparableValueFn()
    assert np.all(vf.predict(states) == 0.0)


# ---------------------------------------------------------------------------
# GNNValueFn (torch-gated)
# ---------------------------------------------------------------------------

def test_gnn_value_fn_fit_predict_roundtrip(tmp_path):
    pytest.importorskip("torch")
    from agents.fn.gnn_value_fn import GNNValueFn, build_link_graph

    network = load_sioux_falls(n_assets=6)
    adj, static, asset_link = build_link_graph(network)
    L = len(network.link_edges)
    assert adj.shape == (L, L) and adj.diagonal().all() and (adj == adj.T).all()
    assert static.shape == (L, 3)
    assert len(asset_link) == 6 and static[asset_link, 2].all()

    states, y = _training_set(n=120)
    vf = GNNValueFn(network, finite_horizon=True, hidden_dim=16, n_heads=2,
                    n_layers=1, epochs=3, batch_size=64)
    X = vf._feats(states[:4])
    assert X.shape == (4, L, 9)
    vf.fit_targets(states, y[:120])
    preds = vf.predict(states[:10])
    assert preds.shape == (10,) and np.all(np.isfinite(preds))

    p = str(tmp_path / 'gnn.pt')
    vf.save(p)
    vf2 = GNNValueFn(network, finite_horizon=True, hidden_dim=16, n_heads=2,
                     n_layers=1)
    vf2.load(p)
    np.testing.assert_allclose(vf2.predict(states[:10]), preds, rtol=1e-5)


def test_gnn_rejects_flat_augmenter_and_hstate_baseline():
    pytest.importorskip("torch")
    from agents.fn.gnn_value_fn import GNNValueFn
    network = load_sioux_falls(n_assets=6)
    vf = GNNValueFn(network)
    with pytest.raises(ValueError):
        vf.set_feature_augmenter(lambda s: np.zeros((len(s), 2)))
    with pytest.raises(ValueError):
        vf.set_baseline_mode('heuristic_state')


def test_gnn_value_fn_survives_deepcopy_and_pickle():
    """Regression for the round-5 dqn_gnn crash (job 25199216_76): the GAT
    classes were local to _build(), so DQNAgent._save_checkpoint's
    pickle.dump(theta_prev) failed at the FIRST checkpoint ("Can't pickle local
    object 'GNNValueFn._build.<locals>.Net'") and killed the run ~57 min in.
    Module-level classes must survive the exact deepcopy -> pickle path."""
    pytest.importorskip("torch")
    import copy
    import pickle
    from agents.fn.gnn_value_fn import GNNValueFn

    network = load_sioux_falls(n_assets=6)
    states, y = _training_set(n=80)
    vf = GNNValueFn(network, finite_horizon=True, hidden_dim=16, n_heads=2,
                    n_layers=1, epochs=2, batch_size=64)
    vf.fit_targets(states, y[:80])
    preds = vf.predict(states[:8])

    theta_prev = copy.deepcopy(vf)          # what DQNAgent.update() snapshots
    blob = pickle.dumps(theta_prev)         # what _save_checkpoint() pickles
    vf2 = pickle.loads(blob)
    np.testing.assert_allclose(vf2.predict(states[:8]), preds, rtol=1e-5)


# ---------------------------------------------------------------------------
# Gated VFA promotion
# ---------------------------------------------------------------------------

def _make_gated_trainer(monkeypatch, gate_scores):
    """Trainer with ADPAgent on the tiny env; _gate_eval returns scripted values."""
    from agents.dqn import ADPAgent
    from agents.action_gen import LocalSearchGenerator
    from training.trainer import Trainer, TrainingConfig
    from utils.logging import RunLogger
    import tempfile

    env = _make_env()
    vf = XGBoostValueFn(_XGB_SMALL, finite_horizon=True)
    agent = ADPAgent(vf, LocalSearchGenerator(), env, TrainingConfig())
    cfg = TrainingConfig(gated_updates=True, gate_episodes=2, T_tail=1.0)
    trainer = Trainer(agent, env, cfg, RunLogger(tempfile.mkdtemp()), seed=0)
    it = iter(gate_scores)
    monkeypatch.setattr(trainer, '_gate_eval', lambda n: next(it))
    return trainer, agent


def _gate_batch(env, n=60):
    """A tiny buffer batch with mc_return set (what ADPAgent.update needs)."""
    rng = np.random.default_rng(5)
    from training.buffer import Transition
    trs = []
    for _ in range(n):
        s = _mk_state(rng, env.config.n_assets, t=int(rng.integers(0, 8)))
        tr = Transition(state=s, action=np.zeros(env.config.n_assets, dtype=int),
                        cost=float(rng.uniform(1, 2)), next_state=s,
                        post_state=s, done=False)
        tr.mc_return = float(rng.uniform(10, 20))
        trs.append(tr)
    return trs


def test_gate_promotes_better_candidate(monkeypatch):
    # scripted: incumbent scores 10, candidate scores 5 => promote
    trainer, agent = _make_gated_trainer(monkeypatch, [10.0, 5.0])
    batch = _gate_batch(trainer.env)
    trainer._gated_update(batch)
    assert trainer._gate_incumbent_score == 5.0
    assert trainer._gate_last['gate_promoted'] == 1
    assert agent.value_fn._fitted            # the candidate stayed


def test_gate_rejects_worse_candidate_and_restores_incumbent(monkeypatch):
    trainer, agent = _make_gated_trainer(monkeypatch, [10.0, 15.0])
    incumbent_vf = agent.value_fn
    batch = _gate_batch(trainer.env)
    trainer._gated_update(batch)
    assert trainer._gate_incumbent_score == 10.0
    assert trainer._gate_last['gate_promoted'] == 0
    # rejected candidate discarded: acting VF is a restored copy of the
    # pre-update (unfitted) incumbent, not the fitted candidate
    assert not agent.value_fn._fitted
    assert agent.value_fn is not incumbent_vf


def test_gate_incumbent_cached_across_updates(monkeypatch):
    # inc 10 | cand1 8 (promote) | cand2 9 (reject vs cached 8) — only 3 evals
    trainer, agent = _make_gated_trainer(monkeypatch, [10.0, 8.0, 9.0])
    batch = _gate_batch(trainer.env)
    trainer._gated_update(batch)
    trainer._gated_update(batch)
    assert trainer._gate_incumbent_score == 8.0
    assert trainer._gate_n_checks == 2 and trainer._gate_n_promoted == 1


def test_eval_episode_seven_tuple_defaults_to_evaluation_phase():
    from training.trainer import _run_eval_episode
    from agents.heuristics import DoNothingAgent
    env = _make_env()
    args = (DoNothingAgent(env.config), env.config, env.network, 'null', 0, 0, 4)
    ep_idx, cost, ep_data = _run_eval_episode(args)
    assert ep_idx == 0 and np.isfinite(cost) and len(ep_data) == 4


# ---------------------------------------------------------------------------
# Lasso-thinned VFA (lasso_thinning-gated)
# ---------------------------------------------------------------------------

def test_transition_episode_provenance():
    from training.trainer import _run_train_episode
    from agents.heuristics import DoNothingAgent
    env = _make_env()
    args = (DoNothingAgent(env.config), env.config, env.network, 'null',
            0, 7, 4, 'none', 0.97)
    trs, _delta = _run_train_episode(args)
    assert len(trs) == 4 and all(t.episode == 7 for t in trs)


def _grouped_training_set(n_groups=20, per_group=25, seed=0):
    states, y = _training_set(n=n_groups * per_group, seed=seed)
    groups = np.repeat(np.arange(n_groups), per_group)
    return states, y, groups


def test_thinning_serves_pruned_model_and_roundtrips(tmp_path):
    pytest.importorskip("lasso_thinning")
    states, y, groups = _grouped_training_set()
    vf = XGBoostValueFn({'n_estimators': 80, 'early_stopping_rounds': 5},
                        finite_horizon=True,
                        thinning={'grouped': True, 'val_split': 'cv'})
    vf.set_fit_groups(groups)
    vf.fit_targets(states, y)
    m = vf.last_fit_metrics
    assert 'thin_kept' in m and m['thin_kept'] <= m['thin_pool']
    assert m['thin_grouped'] == 1
    if m['thin_constraint_met']:
        assert vf._thinned_model is not None
        assert m['thin_deployed_trees'] == m['thin_kept'] < m['thin_pool']
    else:                                       # on_failure='full'
        assert vf._thinned_model is None
    preds = vf.predict(states[:20])
    assert np.all(np.isfinite(preds))

    p = str(tmp_path / 'thin.pkl')
    vf.save(p)
    vf2 = XGBoostValueFn(thinning={'grouped': True})
    vf2.load(p)
    np.testing.assert_allclose(vf2.predict(states[:20]), preds, rtol=1e-6)


def test_thinning_ungrouped_fallback_on_legacy_rows():
    pytest.importorskip("lasso_thinning")
    states, y = _training_set(n=300)
    vf = XGBoostValueFn({'n_estimators': 60, 'early_stopping_rounds': 5},
                        thinning={'grouped': True})
    vf.set_fit_groups(np.full(len(states), -1))   # old pickled buffers: all -1
    vf.fit_targets(states, y)
    assert vf.last_fit_metrics['thin_grouped'] == 0   # fell back to ungrouped cv


def test_thinning_composes_with_warm_refit():
    pytest.importorskip("lasso_thinning")
    states, y, groups = _grouped_training_set()
    vf = XGBoostValueFn(finite_horizon=True, refit_mode='warm',
                        trees_per_refit=30, max_trees=90,
                        thinning={'grouped': True})
    for k in range(3):
        vf.set_fit_groups(groups)
        vf.fit_targets(states, y + k * 1e6)
    pool = vf._model.get_booster().num_boosted_rounds()
    assert pool <= 90                                 # pool bounded by forgetting
    assert vf.last_fit_metrics['thin_pool'] == pool   # certificate vs the POOL
    assert np.all(np.isfinite(vf.predict(states[:10])))


def test_thinning_preserves_monotonicity():
    pytest.importorskip("lasso_thinning")
    states, y, groups = _grouped_training_set()
    vf = XGBoostValueFn({'n_estimators': 80, 'early_stopping_rounds': 5},
                        finite_horizon=True, monotone=True,
                        thinning={'grouped': True})
    vf.set_fit_groups(groups)
    vf.fit_targets(states, y)
    rng = np.random.default_rng(1)
    base = _mk_state(rng, 6, t=2)
    probes = []
    for dv in np.linspace(0.0, 1.0, 11):
        s = base.copy()
        s.d = base.d.copy()
        s.d[2] = dv
        probes.append(s)
    preds = vf.predict(probes)                        # conic combo of monotone trees
    assert np.all(np.diff(preds) >= -1e-6), preds


# ---------------------------------------------------------------------------
# ExIt trainer (torch-gated end-to-end smoke)
# ---------------------------------------------------------------------------

def test_exit_one_iteration_end_to_end(tmp_path):
    pytest.importorskip("torch")
    from agents.ppo import PPOAgent
    from training.exit_trainer import ExItConfig, ExItTrainer
    from utils.logging import RunLogger

    env = _make_env(T=6)
    N = env.config.n_assets
    agent = PPOAgent(env=env, input_dim=5 * N + 1, n_assets=N,
                     hidden_dims=[16], finite_horizon=True)
    cfg = ExItConfig(n_iterations=1, n_label_episodes=1, rollout_horizon=2,
                     n_rollouts=2, rollout_selection='fixed', rollout_batch=2,
                     bc_epochs=2, gate_episodes=1, n_eval_episodes=2,
                     T_tail=1.0, seed=0, n_workers=1, defer_eval=True,
                     tap_backend='null', snapshot_interval_seconds=0)
    trainer = ExItTrainer(agent, env, cfg, RunLogger(str(tmp_path / 'run')))
    trainer.train()

    # labels collected for the full T + tail horizon, aggregate populated
    assert len(trainer._dagger_states) == 6 + 2         # T=6 + tail 2 epochs
    assert trainer._gate_incumbent_score is not None
    # checkpoint + per-iteration snapshot written, resume restores the aggregate
    import os
    ck = str(tmp_path / 'run' / 'checkpoints' / 'ep_0')
    assert os.path.exists(os.path.join(ck, 'dagger.pkl'))
    assert os.path.isdir(str(tmp_path / 'run' / 'snapshots'))
    t2 = ExItTrainer(PPOAgent(env=env, input_dim=5 * N + 1, n_assets=N,
                              hidden_dims=[16]), env, cfg,
                     RunLogger(str(tmp_path / 'run2')))
    assert t2.load_checkpoint(ck) == 1
    assert len(t2._dagger_states) == len(trainer._dagger_states)

    # deployed policy still produces feasible actions after BC
    env.begin_episode("evaluation", 0)
    s = env.reset()
    env.assert_feasible(s, agent.act(s))
