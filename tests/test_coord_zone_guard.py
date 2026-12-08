"""Zone guard for the coordination actor (actor_arch='per_asset_coord', 2026-12-08, Robbert: guard on every
policy except R5's root search). The proposal stage draws under the guard's masked factorisation
(PPOAgent._guard_resolve); deferring at the gate only removes closures. Checked on SF38g (TNTP, all 38 roads as
assets, null TAP): assets 0 and 1 are node 1's only roads.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _agent(guard: bool):
    from experiments.configs import ExperimentConfig, build_experiment
    cfg = json.loads((ROOT / 'configs' / 'sfg_sf38g_PADC_CO_T_s42.json').read_text())
    cfg['tap_backend'] = 'null'
    cfg['run_name'] = f'_pytest_coord_guard/{guard}'
    cfg['training'].update(posthoc_eval=False, n_workers=1)
    cfg['agent']['extra'].setdefault('ppo_kwargs', {})['zone_guard'] = guard
    env, agent, _t = build_experiment(ExperimentConfig.from_json(json.dumps(cfg)))
    return env, agent


def _all_renovate(agent):
    """Proposer that wants to renovate everything; gate that always keeps."""
    N = agent.n_assets
    big = torch.zeros(1, N, 4)
    big[..., 2] = 50.0
    agent.actor.proposer.forward = lambda x: big.expand(x.shape[0], N, 4).clone()
    keep = torch.zeros(1, N, 2)
    keep[..., 1] = 50.0
    agent.actor.gate_logits = lambda x, a0: keep.expand(x.shape[0], N, 2).clone()


def _state(env):
    env.begin_episode('evaluation', 0, 42)
    s = env.reset()
    s.d = np.full(env.config.n_assets, 0.95)
    return s


def test_unguarded_coord_actor_cuts_node_1():
    env, agent = _agent(False)
    _all_renovate(agent)
    a = agent.act(_state(env))
    assert a[0] == 2 and a[1] == 2                        # both roads of node 1 closed


@pytest.mark.parametrize('greedy', [True, False])
def test_guarded_coord_actor_never_cuts(greedy):
    from agents.heuristics import ZoneCutGuard
    env, agent = _agent(True)
    _all_renovate(agent)
    g = ZoneCutGuard(env.network)
    s = _state(env)
    for _ in range(3):
        if greedy:
            a = agent.act(s)
        else:
            code, lp, _v, mask = agent.act_with_info(s)
            a = agent.executed_action(code)
            # the stored mask (with the guard's rows) re-scores the draw exactly
            x = agent._state_to_tensor(s)
            lp2, _e = agent._asset_log_probs(x, torch.as_tensor(code).long().unsqueeze(0),
                                             torch.as_tensor(mask).unsqueeze(0))
            assert float(lp2.sum()) == pytest.approx(lp, abs=1e-4)
        starts = np.flatnonzero(a == 2)
        assert len(starts) > 0 and not g.splits(starts.tolist())
        assert not (a[0] == 2 and a[1] == 2)
