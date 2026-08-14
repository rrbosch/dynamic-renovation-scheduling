"""PortfolioGenerator (agents/action_gen.py): learned selection over heuristics.

Dependency-free tests (numpy + NullTAP + heuristic policies):
  * every returned action is feasible and drawn from the candidate set;
  * infeasible per-asset proposals are sanitized to do-nothing, not rejected;
  * with a zero value function the argmin is the cheapest immediate-cost
    candidate (do-nothing on a no-risk state);
  * a value function that rewards started renovations flips the choice to an
    acting candidate — the selection responds to V';
  * generation is deterministic (same state -> same action, same metrics);
  * config wiring: _build_agent builds an ADPAgent with a PortfolioGenerator
    from an 'adp' AgentConfig with action_gen='portfolio', and rejects an
    empty portfolio.
"""
from __future__ import annotations

import numpy as np
import pytest

from env.mdp import InfraEnv, EnvConfig, State
from env.network import load_sioux_falls
from env.tap import make_tap
from agents.action_gen import PortfolioGenerator
from agents.heuristics import ReactiveAgent, WorstFirstAgent, DoNothingAgent


# ---------------------------------------------------------------------------
# Fixtures (mirror tests/test_dcl.py)
# ---------------------------------------------------------------------------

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


def _decision_state(env, seed: int = 0):
    env.begin_episode("evaluation", seed)
    state = env.reset()
    rng = np.random.default_rng(123)
    state.d = rng.uniform(0.55, 0.95, size=env.config.n_assets)
    state.t = 2
    return state


def _portfolio(env):
    return [
        ReactiveAgent(threshold=0.6, env_config=env.config,
                      repair_threshold=0.8, restrict_threshold=0.5),
        WorstFirstAgent(env_config=env.config, max_concurrent=2, threshold=0.5),
        DoNothingAgent(env.config),
    ]


class _ZeroVF:
    """V' = 0 for every post-state: argmin Q reduces to immediate cost."""
    def predict(self, states):
        return np.zeros(len(states))


class _PreferRenovatingVF:
    """Large negative value for post-states with started renovations (h > 0):
    the more assets under renovation, the lower (better) the cost-to-go."""
    def predict(self, states):
        return np.array([-1e12 * float(np.count_nonzero(s.h > 0)) for s in states])


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def test_action_is_feasible_and_from_candidate_set():
    env = _make_env()
    state = _decision_state(env)
    policies = _portfolio(env)
    gen = PortfolioGenerator(policies)
    action = gen.generate(state, _ZeroVF(), env)
    env.assert_feasible(state, action)                      # strict check passes
    proposals = [p.act(state) for p in policies]
    proposals.append(np.zeros(env.config.n_assets, dtype=int))
    assert any(np.array_equal(action, a) for a in proposals)
    assert gen.last_metrics['n_candidates'] >= 1
    assert 0 <= gen.last_metrics['portfolio_choice'] <= len(policies)


def test_infeasible_proposals_are_sanitized():
    env = _make_env()
    state = _decision_state(env)
    # Put half the assets under active renovation: renovate/repair/restrict on
    # them is infeasible, and the reactive policy (which sees d unchanged) will
    # still propose acting on them.
    state.h = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    gen = PortfolioGenerator(_portfolio(env))
    action = gen.generate(state, _PreferRenovatingVF(), env)
    env.assert_feasible(state, action)
    assert np.all(action[:3] == 0)                          # sanitized to do-nothing


def test_zero_vf_picks_cheapest_immediate_candidate():
    env = _make_env()
    state = _decision_state(env)                            # d < 1 => no risk cost
    gen = PortfolioGenerator(_portfolio(env))
    action = gen.generate(state, _ZeroVF(), env)
    # NullTAP travel = 0 and no failures: do-nothing costs 0, acting costs > 0.
    assert np.all(action == 0)
    assert gen.last_metrics['portfolio_choice'] == 2        # the DoNothingAgent member


def test_value_fn_drives_selection():
    env = _make_env()
    state = _decision_state(env)
    gen = PortfolioGenerator(_portfolio(env))
    action = gen.generate(state, _PreferRenovatingVF(), env)
    assert np.any(action == 2)                              # an acting candidate won
    assert gen.last_metrics['portfolio_choice'] < 2         # not a do-nothing source


def test_init_action_is_a_candidate():
    env = _make_env()
    state = _decision_state(env)
    # Portfolio of only do-nothing; the init seed is the sole acting candidate.
    gen = PortfolioGenerator([DoNothingAgent(env.config)])
    seed_action = np.zeros(env.config.n_assets, dtype=int)
    seed_action[4] = 2
    action = gen.generate(state, _PreferRenovatingVF(), env, init_action=seed_action)
    assert np.array_equal(action, seed_action)
    assert gen.last_metrics['portfolio_choice'] == 2        # K=1 members, K+1 = init


def test_generation_is_deterministic():
    env = _make_env()
    gen = PortfolioGenerator(_portfolio(env))
    a1 = gen.generate(_decision_state(env), _ZeroVF(), env)
    m1 = dict(gen.last_metrics)
    a2 = gen.generate(_decision_state(env), _ZeroVF(), env)
    assert np.array_equal(a1, a2)
    assert m1 == gen.last_metrics


def test_empty_portfolio_rejected():
    with pytest.raises(ValueError):
        PortfolioGenerator([])


# ---------------------------------------------------------------------------
# Config wiring
# ---------------------------------------------------------------------------

def test_build_agent_wires_portfolio_generator():
    pytest.importorskip("xgboost")
    from experiments.configs import AgentConfig, _build_agent
    from agents.dqn import ADPAgent

    env = _make_env()
    cfg = AgentConfig(
        agent_type='adp', value_fn='xgboost', action_gen='portfolio',
        extra={'portfolio': [
            {'agent_type': 'reactive', 'extra': {'threshold': 0.6}},
            {'agent_type': 'worstfirst', 'extra': {'max_concurrent': 2}},
        ]},
    )
    agent = _build_agent(cfg, env, seed=0)
    assert isinstance(agent, ADPAgent)
    assert isinstance(agent.action_gen, PortfolioGenerator)
    assert agent.action_gen.names == ['reactive', 'worstfirst']
    # Unfitted XGBoostValueFn predicts a constant, so act() must still return
    # a feasible action from the candidate set.
    state = _decision_state(env)
    action = agent.act(state)
    env.assert_feasible(state, action)


def test_build_agent_rejects_empty_portfolio():
    from experiments.configs import AgentConfig, _build_agent
    env = _make_env()
    cfg = AgentConfig(agent_type='adp', action_gen='portfolio', extra={})
    with pytest.raises(ValueError, match="portfolio"):
        _build_agent(cfg, env, seed=0)
