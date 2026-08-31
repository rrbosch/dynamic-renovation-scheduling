"""eval_seed (Exp-1 protocol): evaluation scenarios must be shareable across runs
with different TRAINING seeds, and the config plumbing must resolve correctly.

Locks in two guarantees added 2026-08-14:
  * `training.eval_seed` decouples the "evaluation" CRN stream from the run's own
    seed: two envs built with different construction seeds produce IDENTICAL
    evaluation episodes when begin_episode is given the same explicit base seed
    (and different ones under the legacy default).
  * TrainingConfig/DCLConfig/ExItConfig/PPOConfig carry the field and the
    trainers resolve it (explicit value wins; None falls back to the run seed).
"""
from __future__ import annotations

import numpy as np

from env.mdp import InfraEnv, EnvConfig
from env.network import load_sioux_falls
from env.tap import make_tap


def _make_env(seed: int, T: int = 6) -> InfraEnv:
    network = load_sioux_falls()
    n = network.n_assets
    cfg = EnvConfig(
        n_assets=n,
        gamma=0.97,
        mu_h=np.full(n, 1.5),
        sigma_h=np.full(n, 0.3),
        delta_repair=0.1,
        alpha0=np.full(n, 0.05),
        beta=np.full(n, 6.0),
        c_ren=np.full(n, 500.0),
        c_rep=np.full(n, 100.0),
        asset_lengths_m=np.full(n, 200.0),
        T=T,
        d_init=None,   # reset() samples d — exercises the episode reset stream
    )
    return InfraEnv(network, make_tap(network, backend='null'), cfg, rng_seed=seed)


def _run_eval_episode(env: InfraEnv, episode_idx: int, base_seed=None, steps: int = 4):
    env.begin_episode("evaluation", episode_idx, base_seed)
    state = env.reset()
    trace = [state.d.copy()]
    a = np.zeros(env.config.n_assets, dtype=int)
    for _ in range(steps):
        state, _, _ = env.step(state, a)
        trace.append(state.d.copy())
    return np.stack(trace)


def test_explicit_eval_seed_shares_scenarios_across_training_seeds():
    env_a = _make_env(seed=43)
    env_b = _make_env(seed=44)
    for ep in (0, 3):
        ta = _run_eval_episode(env_a, ep, base_seed=42)
        tb = _run_eval_episode(env_b, ep, base_seed=42)
        np.testing.assert_array_equal(ta, tb)


def test_legacy_default_ties_scenarios_to_the_run_seed():
    env_a = _make_env(seed=43)
    env_b = _make_env(seed=44)
    ta = _run_eval_episode(env_a, 0)     # base_seed=None → env construction seed
    tb = _run_eval_episode(env_b, 0)
    assert not np.array_equal(ta, tb), (
        "different construction seeds must give different legacy eval scenarios "
        "(this is exactly why Exp-1 sets eval_seed explicitly)")
    # and the explicit seed reproduces the legacy stream of the matching env
    np.testing.assert_array_equal(ta, _run_eval_episode(env_a, 0, base_seed=43))


def test_config_plumbing_resolves_eval_seed():
    from training.trainer import TrainingConfig
    from training.dcl_trainer import DCLConfig
    from training.exit_trainer import ExItConfig
    from training.ppo_trainer import PPOConfig

    for cls in (TrainingConfig, DCLConfig, ExItConfig, PPOConfig):
        assert cls().eval_seed is None, f"{cls.__name__}: legacy default must be None"

    # Trainer-level resolution: explicit wins, None falls back to the run seed.
    from training.trainer import Trainer

    class _StubLogger:
        run_dir = "."
    class _StubAgent:
        def act(self, state):  # pragma: no cover - never called here
            raise NotImplementedError
        def update(self, *a, **k):  # pragma: no cover - never called here
            raise NotImplementedError

    env = _make_env(seed=43)
    tr = Trainer(_StubAgent(), env, TrainingConfig(eval_seed=42), _StubLogger(), seed=43,
                 tap_backend='null')
    assert tr.eval_seed == 42 and tr.seed == 43
    tr_legacy = Trainer(_StubAgent(), env, TrainingConfig(), _StubLogger(), seed=43,
                        tap_backend='null')
    assert tr_legacy.eval_seed == 43
