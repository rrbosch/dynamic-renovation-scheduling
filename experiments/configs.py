"""Experiment configuration dataclasses with JSON serialization."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import warnings
import numpy as np
from dataclasses import dataclass, field

from env.mdp import EnvConfig, InfraEnv
from env.network import load_sioux_falls, load_amsterdam, NetworkData
from env.tap import make_tap
from training.trainer import TrainingConfig
from agents.base import Agent


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentConfig:
    agent_type: str                      # 'reactive', 'paced', 'adp', 'dqn', 'actor_critic', 'marl'
    value_fn: str = 'xgboost'           # 'xgboost', 'neural', 'ranking'
    action_gen: str = 'local_search'    # 'local_search', 'sequential', 'bdq'
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {'agent_type': self.agent_type, 'value_fn': self.value_fn,
                'action_gen': self.action_gen, 'extra': self.extra}

    @classmethod
    def from_dict(cls, d: dict) -> 'AgentConfig':
        return cls(
            agent_type=d['agent_type'],
            value_fn=d.get('value_fn', 'xgboost'),
            action_gen=d.get('action_gen', 'local_search'),
            extra=d.get('extra', {}),
        )


@dataclass(frozen=True)
class ExperimentConfig:
    network: str          # 'sioux_falls' or 'amsterdam'
    tap_backend: str      # 'fast' (default), 'null', 'surrogate'
    seed: int
    run_name: str
    instance: str         # path to instance JSON, relative to project root
    training: dict        # TrainingConfig fields as dict
    agent: AgentConfig

    def to_json(self) -> str:
        d = {
            'network': self.network,
            'tap_backend': self.tap_backend,
            'seed': self.seed,
            'run_name': self.run_name,
            'instance': self.instance,
            'training': self.training,
            'agent': self.agent.to_dict(),
        }
        return json.dumps(d, indent=2)

    @classmethod
    def from_json(cls, s: str) -> 'ExperimentConfig':
        d = json.loads(s)
        return cls(
            network=d['network'],
            tap_backend=d['tap_backend'],
            seed=d['seed'],
            run_name=d['run_name'],
            instance=d['instance'],
            training=d['training'],
            agent=AgentConfig.from_dict(d['agent']),
        )

    @classmethod
    def from_file(cls, path: str) -> 'ExperimentConfig':
        with open(path) as f:
            return cls.from_json(f.read())


# ---------------------------------------------------------------------------
# Algorithm grouping metadata
# ---------------------------------------------------------------------------

# Pure metadata helpers live in a dependency-free module so lightweight
# consumers (e.g. vis/comparison_dashboard.py) can import them without pulling
# in env/agent modules. Re-exported here for existing callers.
from experiments.algorithm_meta import (  # noqa: E402,F401
    compute_algorithm_class,
    compute_algorithm_id,
    compute_algorithm_label,
)


def compute_output_path(config_dict: dict, experiment_name: str, seed: int) -> str:
    """Build nested output path: results/{experiment}/{class}/{label}/seed_{seed}/"""
    alg_class = config_dict.get('algorithm_class', 'unknown')
    alg_label = config_dict.get('algorithm_label', 'default')
    return os.path.join('results', experiment_name, alg_class, alg_label, f'seed_{seed}')


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_experiment(config: ExperimentConfig):
    """
    Construct (InfraEnv, Agent, Trainer) from ExperimentConfig.
    This is the single wiring point; run.py only calls this function.
    All environment parameters are read from the instance file.
    For agent_type='ppo' returns a PPOTrainer instead of Trainer.
    """
    from training.trainer import Trainer
    from utils.logging import RunLogger

    def _arr(v, n):
        """Convert scalar or list to numpy array of length n."""
        if isinstance(v, (int, float)):
            return np.full(n, float(v))
        return np.array(v, dtype=float)

    # 1. Load instance first so n_assets can drive network construction
    with open(config.instance) as f:
        inst = json.load(f)

    # Evaluation tail length (years) is instance-level. Old instances lacking the field
    # fall back to 1x mean expected lifespan = mean(beta/alpha0).
    if 'T_tail' in inst:
        _T_tail = float(inst['T_tail'])
    else:
        _beta = np.asarray(inst['beta'], dtype=float)
        _alpha0 = np.asarray(inst['alpha0'], dtype=float)
        _T_tail = float(np.mean(_beta / _alpha0))

    # 2. Network — pass n_assets (and optional explicit high-synergy link
    #    selection) from instance. Each asset is one bidirectional link.
    if config.network == 'sioux_falls':
        network = load_sioux_falls(
            n_assets=inst['n_assets'], asset_links=inst.get('asset_links'))
    elif config.network in ('anaheim', 'barcelona', 'sioux_falls_tntp'):
        from env.network import load_network
        network = load_network(
            config.network, n_assets=inst['n_assets'], asset_links=inst.get('asset_links'))
    elif config.network == 'amsterdam':
        network = load_amsterdam()
    else:
        raise ValueError(f"Unknown network: {config.network!r}")

    n_assets = network.n_assets
    # Zone-cut safeguard for rule-based heuristics (2026-11-11): instance-level, so every
    # heuristic built for this instance -- Optuna tuning, test / validation passes, PPO
    # imitation targets, warm starts -- carries it (agents.heuristics.zone_guard_for).
    from agents.heuristics import SAFEGUARD_KEY, SAFEGUARD_MODES
    _safeguard = str(inst.get(SAFEGUARD_KEY, 'none') or 'none')
    if _safeguard not in SAFEGUARD_MODES:
        raise ValueError(f"instance {SAFEGUARD_KEY} must be one of {SAFEGUARD_MODES}, got {_safeguard!r}")
    setattr(network, SAFEGUARD_KEY, _safeguard)
    if _safeguard != 'none':
        print(f"[heuristics] safeguard '{_safeguard}': no renovation start may cut a zone off")

    if inst.get('network') and inst['network'] != config.network:
        warnings.warn(
            f"Instance network={inst['network']!r} != config network={config.network!r}"
        )

    # 3. EnvConfig — all parameters from instance
    d_init = np.array(inst['d_init'], dtype=float) if inst.get('d_init') is not None else None

    def _instance_det_blend(inst_) -> float:
        b = float(inst_.get('det_blend', 0.0))
        if not (0.0 <= b <= 1.0):
            raise ValueError(f"instance det_blend must be in [0, 1], got {b}")
        return b

    env_config = EnvConfig(
        n_assets=n_assets,
        dt=inst['dt'],
        T=round(inst['years'] / inst['dt']),
        gamma=inst['gamma'] ** inst['dt'],
        d_fail=inst['d_fail'],
        eta_ren=inst['eta_ren'],
        eta_load=inst['eta_load'],
        restrict_degrad_multiplier=float(inst.get('restrict_degrad_multiplier', 0.5)),
        # Instance-level transition dynamics: 'gamma_wiener' (default) | 'markov'.
        dynamics=str(inst.get('dynamics', 'gamma_wiener')),
        markov_n_states=int(inst.get('markov_n_states', 10)),
        markov_hazard=str(inst.get('markov_hazard', 'uniform')),
        markov_hazard_ratio=float(inst.get('markov_hazard_ratio', 1.0)),
        # Markov renovation progress when sigma_h > 0: 'geometric' (default) | 'wiener'.
        markov_renovation=str(inst.get('markov_renovation', 'geometric')),
        # Renovation progress noise: 'calendar' (default) | 'project' (D30).
        renovation_noise=str(inst.get('renovation_noise', 'calendar')),
        # TRUE-dynamics blend of the instance (synthesis paper, 2026-09-20):
        # increment = det_blend*E[increment] + (1-det_blend)*sampled. 0 (default)
        # = fully stochastic. The PPO curriculum ladder overrides it TRANSIENTLY
        # around collection with values >= it and returns to it (composition
        # rule, PPOTrainer); every evaluation runs at exactly this value.
        det_blend=_instance_det_blend(inst),
        mu_h=_arr(inst['mu_h'], n_assets),
        sigma_h=_arr(inst['sigma_h'], n_assets),
        delta_repair=inst['delta_repair'],
        alpha0=_arr(inst['alpha0'], n_assets),
        beta=_arr(inst['beta'], n_assets),
        c_ren=_arr(inst['c_ren'], n_assets),
        c_rep=_arr(inst['c_rep'], n_assets),
        asset_lengths_m=_arr(inst['asset_lengths_m'], n_assets),
        vot=float(inst.get('vot', 10.76)),
        traffic_cost_factor=float(inst.get('traffic_cost_factor', 1.0)),
        risk_base=float(inst.get('risk_base', 10_000.0)),
        # decision #15: per-asset closure-anchored escalation base (None = scalar)
        risk_base_per_asset=(_arr(inst['risk_base_per_asset'], n_assets)
                             if inst.get('risk_base_per_asset') is not None else None),
        d_init=d_init,
        allow_repair=bool(inst.get('allow_repair', True)),
        allow_restrict=bool(inst.get('allow_restrict', True)),
        single_closure_cost=(
            _arr(inst['risk_rule']['single_closure_cost_per_epoch'], n_assets)
            if (inst.get('risk_rule') or {}).get('single_closure_cost_per_epoch') is not None
            else None),
    )

    # 4. TAP
    if config.tap_backend == 'surrogate':
        from env.surrogate import SurrogateTAP
        tap = SurrogateTAP(network)
    else:
        tap = make_tap(network, backend=config.tap_backend,
                       rel_gap_tol=config.training.get('tap_rel_gap'),
                       cache_size=config.training.get('tap_cache_size'))

    # 5. Environment
    env = InfraEnv(network, tap, env_config, rng_seed=config.seed)
    env._tap_backend_name = config.tap_backend  # stored for parallel worker reconstruction

    # 6. Training config dict (needed by agent builder for n_workers)
    tc_dict = config.training

    # 7. Agent
    _n_workers = int(tc_dict.get('n_workers', 1))
    agent = _build_agent(config.agent, env, config.seed, n_workers=_n_workers)
    # ADP 'policy' action-search init: seed the local search from the same heuristic
    # used to warmstart the buffer (training.warmstart). Built here because _build_agent
    # only sees the `agent` block, not training.warmstart.
    from agents.dqn import ValueBasedAgent, QMCAgent
    if (isinstance(agent, (ValueBasedAgent, QMCAgent))
            and agent.init_action_mode == 'policy'):
        _ws_cfg = tc_dict.get('warmstart')
        if _ws_cfg is None:
            raise ValueError(
                "agent.extra.init_action='policy' requires a training.warmstart "
                "heuristic config (the search seed reuses the warmstart heuristic)."
            )
        agent.warmstart_policy = _build_agent(AgentConfig.from_dict(_ws_cfg), env, config.seed)

    # 7b. On-policy travel surrogate (surrogate roadmap step 2;
    # docs/surrogate_tap_integration.md §4.0/§8). Builds the shared
    # SurrogateTravel + ExactTravel + label sink + demand schedule; the
    # per-algorithm consumption is wired in the trainer branches below:
    #   adp/dqn — surrogate-in-search + exact-commit (agent.search_travel_model)
    #   ppo     — F2 curriculum env (Phase 1) + Phase-0 label harvest on the real env
    #   dcl     — surrogate-rollout oracle with round-boundary refits
    travel_surrogate = None
    surrogate_schedule = None
    _ts_cfg = tc_dict.get('travel_surrogate') or {}
    if _ts_cfg.get('enabled', False):
        _TS_KEYS = {'enabled', 'feature_set', 'target_transform', 'min_labels',
                    'refit_every', 'refit_growth', 'promote_after',
                    'label_every_episodes', 'label_top_y', 'fallback',
                    'use_in_search', 'xgb_params', 'max_tracked_requests',
                    'promote_initial', 'promote_decay', 'promote_min'}
        _unknown = set(_ts_cfg) - _TS_KEYS
        if _unknown:
            raise ValueError(
                f"Unknown key(s) in training.travel_surrogate: {sorted(_unknown)}. "
                f"Valid keys: {sorted(_TS_KEYS)}")
        if config.agent.agent_type not in ('adp', 'dqn', 'ppo', 'dcl'):
            raise ValueError(
                "training.travel_surrogate supports agent_type adp/dqn/ppo/dcl "
                f"(step-2 arms), got {config.agent.agent_type!r}.")
        # n_workers > 1 is supported: spawn workers receive a frozen surrogate
        # snapshot (SurrogateTravel.__getstate__) and return harvested labels +
        # demand counts, merged in episode order by the trainers.

        from env.mdp import compute_additive_travel_lut
        from env.travel_model import (AdditiveTravel, DemandLabelingSchedule,
                                      ExactTravel, SurrogateTravel,
                                      make_label_sink)
        _exact_travel = ExactTravel.from_env(env)
        # Additive LUT: engineered feature G1 + the default pre-fit fallback.
        # Computed on the exact env (2N TAP solves, cached) — and those 2N
        # single-closure configs double as the store's first labels.
        _lut = compute_additive_travel_lut(env)
        travel_surrogate = SurrogateTravel(
            env_config.n_assets, env_config.vot, env_config.traffic_cost_factor,
            env_config.dt,
            additive_lut=_lut,
            exact=_exact_travel,
            fallback={'exact': _exact_travel, 'additive': AdditiveTravel(*_lut),
                      'none': None}[_ts_cfg.get('fallback', 'additive')],
            feature_set=_ts_cfg.get('feature_set', 'engineered'),
            target_transform=_ts_cfg.get('target_transform', 'symlog'),
            min_labels=int(_ts_cfg.get('min_labels', 100)),
            refit_every=int(_ts_cfg.get('refit_every', 100)),
            refit_growth=float(_ts_cfg.get('refit_growth', 0.1)),
            promote_after=int(_ts_cfg.get('promote_after', 0)),
            max_tracked_requests=int(_ts_cfg.get('max_tracked_requests', 200_000)),
            seed=config.seed,
            xgb_params=_ts_cfg.get('xgb_params'),
        )
        # Fidelity annealing (DCL rounds; 2026-08-24): when promote_initial is
        # set, DCLTrainer decays the exact-promotion threshold per round,
        # z_round = max(promote_min, promote_initial * promote_decay**round) —
        # round 0 ~ pure F2 oracle, late rounds exact on every recurring
        # closure config. Inert for non-DCL trainers and when unset.
        travel_surrogate.promote_initial = (int(_ts_cfg['promote_initial'])
                                            if _ts_cfg.get('promote_initial') is not None else None)
        travel_surrogate.promote_decay = float(_ts_cfg.get('promote_decay', 0.5))
        travel_surrogate.promote_min = int(_ts_cfg.get('promote_min', 1))
        _eye = np.eye(env_config.n_assets, dtype=np.uint8)
        for _i in range(env_config.n_assets):
            travel_surrogate.add_label(2 * _eye[_i], _exact_travel.evh_from_config(2 * _eye[_i]))
            travel_surrogate.add_label(1 * _eye[_i], _exact_travel.evh_from_config(1 * _eye[_i]))
        # Harvest every training-phase exact solve into the label store
        # (evaluation is post-mortem: its solves are excluded — §4 rule 1).
        env.set_travel_label_sink(make_label_sink(travel_surrogate))
        surrogate_schedule = DemandLabelingSchedule(
            travel_surrogate,
            every_episodes=int(_ts_cfg.get('label_every_episodes', 10)),
            top_y=int(_ts_cfg.get('label_top_y', 5)),
        )
        # Surrogate-in-search for the value-based agents (exact-commit: env.step
        # stays exact and keeps labeling the committed configs).
        from agents.dqn import ValueBasedAgent
        if isinstance(agent, ValueBasedAgent) and _ts_cfg.get('use_in_search', True):
            agent.search_travel_model = travel_surrogate

    # 7c. Surrogate congestion features into the VFA (I4, report §2.5):
    # agent.extra.surrogate_features = 'static' | 'lookahead' (+ lookahead_K).
    _sf_mode = (config.agent.extra or {}).get('surrogate_features')
    if _sf_mode:
        from agents.dqn import ValueBasedAgent
        if travel_surrogate is None:
            raise ValueError("agent.extra.surrogate_features requires "
                             "training.travel_surrogate to be enabled.")
        if not isinstance(agent, ValueBasedAgent):
            raise ValueError("surrogate_features is for value-based agents (adp/dqn).")
        from agents.fn.surrogate_features import SurrogateFeatureAugmenter
        agent.value_fn.set_feature_augmenter(SurrogateFeatureAugmenter(
            travel_surrogate, env_config, mode=_sf_mode,
            lookahead_K=int((config.agent.extra or {}).get('lookahead_K', 8))))

    # Stable config hash (excludes 'seed' so reseeded runs don't auto-resume mismatched checkpoints)
    _cfg_dict_no_seed = {k: v for k, v in json.loads(config.to_json()).items() if k != 'seed'}
    _config_hash = hashlib.sha256(
        json.dumps(_cfg_dict_no_seed, sort_keys=True).encode()
    ).hexdigest()[:16]
    # Handle legacy 'bootstrap_truncation' key -> new 'truncation_mode'
    if 'truncation_mode' in tc_dict:
        _trunc_mode = tc_dict['truncation_mode']
        # Normalize legacy value
        if _trunc_mode == 'bootstrapped':
            _trunc_mode = 'bootstrap'
    elif 'bootstrap_truncation' in tc_dict:
        _trunc_mode = 'bootstrap' if tc_dict['bootstrap_truncation'] else 'none'
    else:
        _trunc_mode = 'bootstrap'

    training_config = TrainingConfig(
        time_budget=float(tc_dict.get('time_budget', 3600.0)),
        n_episodes=int(tc_dict.get('n_episodes', 10_000_000)),
        eval_interval=tc_dict.get('eval_interval', 50),
        eval_interval_seconds=float(tc_dict.get('eval_interval_seconds', 0.0)),
        update_interval=tc_dict.get('update_interval', 10),
        truncation_mode=_trunc_mode,
        T_tail=_T_tail,
        buffer_capacity=tc_dict.get('buffer_capacity', 200_000),
        buffer_strategy=tc_dict.get('buffer_strategy', 'fifo'),
        n_eval_episodes=tc_dict.get('n_eval_episodes', 10),
        n_warmstart_states=int(tc_dict.get('n_warmstart_states', 0)),
        warmstart_agent_config=tc_dict.get('warmstart', None),
        checkpoint_interval=int(tc_dict.get('checkpoint_interval', 0)),
        checkpoint_interval_seconds=float(tc_dict.get('checkpoint_interval_seconds', 1800.0)),
        config_hash=_config_hash,
        n_workers=int(tc_dict.get('n_workers', 1)),
        snapshot_interval_seconds=float(tc_dict.get('snapshot_interval_seconds', 0.0)),
        defer_eval=bool(tc_dict.get('defer_eval', False)),
        early_stop_patience=int(tc_dict.get('early_stop_patience', 0)),
        early_stop_tol=float(tc_dict.get('early_stop_tol', 0.005)),
        early_stop_min_seconds=float(tc_dict.get('early_stop_min_seconds', 0.0)),
        early_stop_episodes=int(tc_dict.get('early_stop_episodes', 0)),
        early_stop_interval_seconds=float(tc_dict.get('early_stop_interval_seconds', 0.0)),
        hbase_episodes=int(tc_dict.get('hbase_episodes', 20)),
        gated_updates=bool(tc_dict.get('gated_updates', False)),
        gate_episodes=int(tc_dict.get('gate_episodes', 16)),
        eval_seed=(int(tc_dict['eval_seed']) if tc_dict.get('eval_seed') is not None else None),
    )

    # 8. Logger
    cfg_dict = json.loads(config.to_json())
    cfg_dict['instance_id'] = inst.get('instance_id')   # None for old instances without ID
    cfg_dict['algorithm_class'] = compute_algorithm_class(cfg_dict)
    cfg_dict['algorithm_id'] = compute_algorithm_id(cfg_dict)
    cfg_dict['algorithm_label'] = compute_algorithm_label(cfg_dict)
    run_dir = os.path.join('results', config.run_name)
    logger = RunLogger(run_dir)
    logger.write_config(cfg_dict)

    # 9. Trainer — special cases first, then general Trainer
    if config.agent.agent_type == 'optuna_heuristic':
        from agents.heuristics import ReactiveAgent, PacedAgent
        from experiments.optuna_heuristic_search import OptunaHeuristicTrainer
        extra = config.agent.extra or {}
        heuristic_type = extra.get('heuristic_type', 'reactive')
        param_space = extra.get('param_space', {})

        _REACTIVE_DEFAULT_SPACE = {
            'threshold':          {'type': 'float', 'low': 0.3,  'high': 1.0},
            'repair_threshold':   {'type': 'float', 'low': 0.1,  'high': 0.95},
            'restrict_threshold': {'type': 'float', 'low': 0.1,  'high': 0.95},
        }
        _PACED_DEFAULT_SPACE = {
            'threshold':      {'type': 'float', 'low': 0.3, 'high': 1.0},
            'pace_threshold': {'type': 'float', 'low': 0.0, 'high': 1.0},
        }

        if heuristic_type == 'reactive':
            if not param_space:
                param_space = _REACTIVE_DEFAULT_SPACE
            agent = ReactiveAgent(threshold=1.0, env_config=env.config)
            def agent_factory(params, _cfg=env.config):
                return ReactiveAgent(
                    threshold=params['threshold'],
                    env_config=_cfg,
                    repair_threshold=params.get('repair_threshold'),
                    restrict_threshold=params.get('restrict_threshold'),
                )
        elif heuristic_type == 'paced':
            if not param_space:
                param_space = _PACED_DEFAULT_SPACE
            agent = PacedAgent(threshold=1.0, env_config=env.config)
            def agent_factory(params, _cfg=env.config):
                return PacedAgent(
                    threshold=params['threshold'],
                    env_config=_cfg,
                    pace_threshold=params.get('pace_threshold', 0.5),
                )
        elif heuristic_type == 'reactiveperasset':
            from agents.heuristics import PerAssetReactiveAgent
            n = env.config.n_assets
            if not param_space:
                for i in range(n):
                    param_space[f'repair_threshold_{i}']   = {'type': 'float', 'low': 0.0, 'high': 1.1}
                    param_space[f'restrict_threshold_{i}'] = {'type': 'float', 'low': 0.0, 'high': 1.1}
                    param_space[f'renovate_threshold_{i}'] = {'type': 'float', 'low': 0.0, 'high': 1.0}
            agent = PerAssetReactiveAgent(
                thresholds=np.ones((n, 3), dtype=float),
                env_config=env.config,
            )
            def agent_factory(params, _cfg=env.config, _n=n):
                thr = _perasset_thresholds_from_extra(params, _n)  # (N, 3)
                return PerAssetReactiveAgent(thresholds=thr, env_config=_cfg)
        elif heuristic_type == 'leadtime':
            from agents.heuristics import LeadTimeAgent
            _T = env.config.T
            if not param_space:
                param_space = {
                    'lead_epochs':   {'type': 'float', 'low': 0.0, 'high': 0.25 * _T},
                    'repair_lead':   {'type': 'float', 'low': 0.0, 'high': 0.25 * _T},
                    'restrict_lead': {'type': 'float', 'low': 0.0, 'high': 0.25 * _T},
                }
            agent = LeadTimeAgent(lead_epochs=0.0, env_config=env.config)
            def agent_factory(params, _cfg=env.config):
                return LeadTimeAgent(
                    lead_epochs=params['lead_epochs'],
                    env_config=_cfg,
                    repair_lead=params.get('repair_lead'),
                    restrict_lead=params.get('restrict_lead'),
                )
        elif heuristic_type == 'netconcurrency':
            from agents.heuristics import NetConcurrencyAgent
            _flow = _asset_flow_proxy(env)
            if not param_space:
                param_space = {
                    'threshold':      {'type': 'float', 'low': 0.3, 'high': 1.0},
                    'max_concurrent': {'type': 'int',   'low': 1,   'high': env.config.n_assets},
                    'spread_penalty': {'type': 'float', 'low': 0.0, 'high': 1.0},
                }
            agent = NetConcurrencyAgent(threshold=1.0, env_config=env.config, asset_flow=_flow)
            def agent_factory(params, _cfg=env.config, _flow=_flow):
                return NetConcurrencyAgent(
                    threshold=params['threshold'],
                    env_config=_cfg,
                    max_concurrent=params.get('max_concurrent', 3),
                    spread_penalty=params.get('spread_penalty', 0.0),
                    asset_flow=_flow,
                )
        elif heuristic_type == 'holding':
            from agents.heuristics import HoldingAgent
            _flow = _asset_flow_proxy(env)
            _T = env.config.T
            if not param_space:
                param_space = {
                    'threshold':              {'type': 'float', 'low': 0.3, 'high': 1.0},
                    'max_concurrent':         {'type': 'int',   'low': 1,   'high': env.config.n_assets},
                    'defer_window':           {'type': 'float', 'low': 0.0, 'high': 0.25 * _T},
                    'restrict_flow_quantile': {'type': 'float', 'low': 0.0, 'high': 1.0},
                }
            agent = HoldingAgent(threshold=1.0, env_config=env.config, asset_flow=_flow)
            def agent_factory(params, _cfg=env.config, _flow=_flow):
                return HoldingAgent(
                    threshold=params['threshold'],
                    env_config=_cfg,
                    max_concurrent=params.get('max_concurrent', 3),
                    defer_window=params.get('defer_window', 4.0),
                    restrict_flow_quantile=params.get('restrict_flow_quantile', 0.5),
                    asset_flow=_flow,
                )
        elif heuristic_type == 'valuedensity':
            from agents.heuristics import ValueDensityAgent
            if not param_space:
                param_space = {
                    'max_concurrent': {'type': 'int',   'low': 1,   'high': env.config.n_assets},
                    'risk_weight':    {'type': 'float', 'low': 0.0, 'high': 2.0},
                    'degrad_weight':  {'type': 'float', 'low': 0.0, 'high': 2.0},
                    'threshold':      {'type': 'float', 'low': 0.0, 'high': 1.0},
                }
            agent = ValueDensityAgent(env_config=env.config)
            def agent_factory(params, _cfg=env.config):
                return ValueDensityAgent(
                    env_config=_cfg,
                    max_concurrent=params.get('max_concurrent', 3),
                    risk_weight=params.get('risk_weight', 1.0),
                    degrad_weight=params.get('degrad_weight', 1.0),
                    threshold=params.get('threshold', 0.0),
                )
        elif heuristic_type == 'worstfirst':
            from agents.heuristics import WorstFirstAgent
            if not param_space:
                param_space = {
                    'max_concurrent': {'type': 'int',         'low': 1, 'high': env.config.n_assets},
                    'threshold':      {'type': 'float',       'low': 0.3, 'high': 1.0},
                    'use_length':     {'type': 'categorical', 'choices': [True, False]},
                }
            agent = WorstFirstAgent(env_config=env.config)
            def agent_factory(params, _cfg=env.config):
                return WorstFirstAgent(
                    env_config=_cfg,
                    max_concurrent=params.get('max_concurrent', 3),
                    threshold=params.get('threshold', 0.5),
                    use_length=params.get('use_length', True),
                )
        else:
            raise ValueError(f"Unknown heuristic_type: {heuristic_type!r}")

        from agents.heuristics import attach_zone_guard, zone_guard_for
        if zone_guard_for(env.network) is not None:          # safeguarded trials AND final agent
            attach_zone_guard(agent, env.network)
            _unguarded_factory = agent_factory

            def agent_factory(params, _f=_unguarded_factory, _net=env.network):
                return attach_zone_guard(_f(params), _net)

        trainer = OptunaHeuristicTrainer(
            env=env, agent=agent, logger=logger,
            base_seed=config.seed,
            time_budget=int(tc_dict.get('time_budget', 86400)),
            n_tuning_episodes=int(extra.get('n_tuning_episodes', 30)),
            early_stopping_seconds=int(tc_dict.get('early_stopping_seconds', 3600)),
            param_space=param_space,
            agent_factory=agent_factory,
            checkpoint_interval_seconds=float(tc_dict.get('checkpoint_interval_seconds', 1800.0)),
            config_hash=_config_hash,
            T_tail=_T_tail,
        )
        return env, agent, trainer

    if config.agent.agent_type == 'ppo':
        from training.ppo_trainer import PPOConfig, PPOTrainer
        from env.tap import NullTAP
        import dataclasses

        ppo_config = PPOConfig(
            n_episodes=int(tc_dict.get('n_episodes', 1000)),
            eval_interval=int(tc_dict.get('eval_interval', 50)),
            n_eval_episodes=int(tc_dict.get('n_eval_episodes', 10)),
            time_budget=float(tc_dict.get('time_budget', 3600.0)),
            T_tail=_T_tail,
            curriculum_phase0_episodes=int(tc_dict.get('curriculum_phase0_episodes', 0)),
            curriculum_phase0_mode=str(tc_dict.get('curriculum_phase0_mode', 'bc')),
            curriculum_phase1_plateau_window=int(tc_dict.get('curriculum_phase1_plateau_window', 5)),
            curriculum_phase1_plateau_tol=float(tc_dict.get('curriculum_phase1_plateau_tol', 0.01)),
            curriculum_reset_critic=bool(tc_dict.get('curriculum_reset_critic', False)),
            continue_from=(str(tc_dict['continue_from']) if tc_dict.get('continue_from') else None),
            curriculum_phase_budget_frac=float(tc_dict.get('curriculum_phase_budget_frac', 0.5)),
            curriculum_phase1_max_episodes=int(tc_dict.get('curriculum_phase1_max_episodes', 0)),
            phase_loss_plateau_seconds=float(tc_dict.get('phase_loss_plateau_seconds', 0.0)),
            det_blend_rungs=int(tc_dict.get('det_blend_rungs', 0)),
            det_blend_plateau_seconds=float(tc_dict.get('det_blend_plateau_seconds', 3600.0)),
            det_blend_phase=str(tc_dict.get('det_blend_phase', 'T')),
            det_blend_advance_ev=float(tc_dict.get('det_blend_advance_ev', 0.0)),
            det_blend_t_reserve_frac=float(tc_dict.get('det_blend_t_reserve_frac', 0.2)),
            eval_interval_seconds=float(tc_dict.get('eval_interval_seconds', 0.0)),
            train_tap_rel_gap=(float(tc_dict['train_tap_rel_gap'])
                               if tc_dict.get('train_tap_rel_gap') else None),
            phase_probes=bool(tc_dict.get('phase_probes', False)),
            snapshot_interval_seconds=float(tc_dict.get('snapshot_interval_seconds', 0.0)),
            snapshot_dense_interval_seconds=float(tc_dict.get('snapshot_dense_interval_seconds', 0.0)),
            snapshot_dense_until_seconds=float(tc_dict.get('snapshot_dense_until_seconds', 0.0)),
            defer_eval=bool(tc_dict.get('defer_eval', False)),
            curriculum_ts_warmup_episodes=int(tc_dict.get('curriculum_ts_warmup_episodes', 16)),
            harvest_labels_phase2=bool(tc_dict.get('harvest_labels_phase2', False)),
            reward_transform=str(tc_dict.get('reward_transform', 'none')),
            reward_cost_scale=(float(tc_dict['reward_cost_scale'])
                               if tc_dict.get('reward_cost_scale') is not None else None),
            goexplore=bool(tc_dict.get('goexplore', False)),
            goexplore_restart_prob=float(tc_dict.get('goexplore_restart_prob', 0.2)),
            goexplore_capacity=int(tc_dict.get('goexplore_capacity', 512)),
            goexplore_store_scale=float(tc_dict.get('goexplore_store_scale', 1.0)),
            goexplore_alpha=float(tc_dict.get('goexplore_alpha', 1.0)),
            goexplore_staleness=float(tc_dict.get('goexplore_staleness', 0.1)),
            anchor=bool(tc_dict.get('anchor', False)),
            anchor_select=str(tc_dict.get('anchor_select', 'validation')),
            anchor_val_episodes=int(tc_dict.get('anchor_val_episodes', 10)),
            anchor_refresh_min_gain=float(tc_dict.get('anchor_refresh_min_gain', 0.01)),
            anchor_kl_target=float(tc_dict.get('anchor_kl_target', 0.02)),
            anchor_beta_init=float(tc_dict.get('anchor_beta_init', 0.5)),
            # Surrogate curriculum (report §3.3): Phase 0 collects on the REAL
            # env by default so its exact solves seed the label store.
            # 2026-09-07: F1 retired — PT collects on the exact env by default
            # (same stage in every arm, surrogate or not).
            curriculum_phase0_on_real_env=bool(tc_dict.get(
                'curriculum_phase0_on_real_env', True)),
            # Batched collection (Phases 1+2): episodes per PPO update; also the
            # parallel batch when n_workers > 1.
            update_interval=int(tc_dict.get('update_interval', 1)),
            n_workers=_n_workers,
            eval_seed=(int(tc_dict['eval_seed']) if tc_dict.get('eval_seed') is not None else None),
        )

        # exp4-collapse SYMLOG arm: training reward = -symlog(cost / scale), scale =
        # the instance's mean renovation cost unless given. Only the PPO rollout
        # rewards are transformed (agents/ppo.py shape_reward); evaluation stays in euros.
        if ppo_config.reward_transform != 'none':
            _scale = ppo_config.reward_cost_scale or float(np.mean(env.config.c_ren))
            agent.set_reward_transform(ppo_config.reward_transform, _scale)
            print(f"[reward] {ppo_config.reward_transform} transform of the training cost, "
                  f"cost_scale={_scale:,.0f} EUR")
        # exp5 bcn80 RISKX arm (2026-10-27): training-only risk shaping. Every epoch an
        # asset is failed and not under renovation adds its renovation cost incl.
        # single-closure travel over the renovation (the #15 risk rule's R_i, stored in
        # the instance) to the TRAINING cost, so leaving it alone is never cheaper,
        # not even myopically. Evaluation and selection stay in true euros.
        _risk_shaping = tc_dict.get('risk_shaping')
        if _risk_shaping:
            if _risk_shaping != 'renovation_incl_closure':
                raise ValueError(f"training.risk_shaping must be 'renovation_incl_closure', "
                                 f"got {_risk_shaping!r}")
            _R = (inst.get('risk_rule') or {}).get('renovation_cost_incl_closure')
            if _R is None:
                raise ValueError("risk_shaping needs risk_rule.renovation_cost_incl_closure "
                                 "in the instance (decision #15 rule)")
            # RISKX10 (2026-11-03): risk_shaping_scale multiplies R_i (default 1)
            _scale_R = float(tc_dict.get('risk_shaping_scale', 1.0))
            if _scale_R <= 0:
                raise ValueError(f"training.risk_shaping_scale must be > 0, got {_scale_R}")
            _R = [r * _scale_R for r in _R]
            agent.set_risk_shaping(np.asarray(_R, dtype=float))
            print(f"[reward] risk shaping: +{_scale_R:g} x R_i per failed epoch (training only), "
                  f"{min(_R) / 1e6:.1f}-{max(_R) / 1e6:.1f} M EUR")
        if getattr(agent, 'ar_order_info', None) is not None:
            with open(os.path.join(run_dir, 'ar_order.json'), 'w') as _f:
                json.dump(agent.ar_order_info, _f, indent=1)
        if ppo_config.anchor:
            if ppo_config.anchor_select not in ('validation', 'train_ema'):
                raise ValueError(f"anchor_select must be 'validation' or 'train_ema', "
                                 f"got {ppo_config.anchor_select!r}")
            agent.anchor_kl_target = float(ppo_config.anchor_kl_target)
            agent.anchor_beta = float(ppo_config.anchor_beta_init)
            print(f"[anchor] KL anchor on: select={ppo_config.anchor_select}, "
                  f"target {ppo_config.anchor_kl_target} nats/asset, beta0 {ppo_config.anchor_beta_init}")

        # Naive-additive curriculum travel (item 4): default on. The curriculum env keeps
        # maintenance + risk and gains a cheap, non-zero, per-project travel signal (sum of
        # per-asset marginal single-closure costs; no synergy — Phase 2 on the real env adds
        # that). Set training.curriculum_additive_travel=false to recover the old 0-travel env.
        _additive_curriculum = bool(tc_dict.get('curriculum_additive_travel', True))

        curriculum_env = None
        heuristic_agent = None
        # curriculum_ts_only (W8 TS_T arm): build the surrogate curriculum env
        # even with Phase 0 disabled — Phase 1 (TS) then runs without any BC
        # warmstart; the surrogate starts on the additive fallback and warms up
        # through the demand-driven labeling schedule.
        if ppo_config.curriculum_phase0_episodes > 0 or                 bool(tc_dict.get('curriculum_ts_only')):
            if travel_surrogate is not None:
                # F2 curriculum (report §3.3): Phase 1 trains on the surrogate
                # travel model (supersedes the F1 additive rung). NullTAP as
                # tap_fn is a placeholder — with a travel model plugged in the
                # env never solves TAP itself.
                simplified_config = env_config
                curriculum_env = InfraEnv(network, NullTAP(), simplified_config,
                                          rng_seed=config.seed + 9999)
                curriculum_env.set_travel_model(travel_surrogate)
            else:
                if _additive_curriculum:
                    from env.mdp import compute_additive_travel_lut
                    _lut = compute_additive_travel_lut(env)     # on the real-TAP env, once
                    simplified_config = env_config              # additive travel bypasses tcf
                else:
                    simplified_config = dataclasses.replace(env_config, traffic_cost_factor=0.0)
                curriculum_env = InfraEnv(network, NullTAP(), simplified_config,
                                          rng_seed=config.seed + 9999)
                if _additive_curriculum:
                    curriculum_env._additive_travel = _lut
            # Phase-0 imitation target: configurable via training.curriculum_heuristic
            # ({"agent_type": ..., "extra": {...}}, same schema as warmstart). Built on
            # the simplified curriculum env. Falls back to a hardcoded reactive heuristic
            # for configs that don't specify one.
            _ch_cfg = tc_dict.get('curriculum_heuristic')
            if _ch_cfg is not None:
                heuristic_agent = _build_agent(
                    AgentConfig.from_dict(_ch_cfg),
                    curriculum_env, config.seed,
                )
            else:
                from agents.heuristics import ReactiveAgent
                heuristic_agent = ReactiveAgent(
                    threshold=0.99,
                    env_config=simplified_config,
                    repair_threshold=0.9,
                    restrict_threshold=0.7,
                )
                from agents.heuristics import attach_zone_guard
                attach_zone_guard(heuristic_agent, network)

        # W8 stage HT: in-job Optuna tune of the BC-target heuristic
        # (training.curriculum_heuristic_tune = {'agent_type', 'seconds',
        # 'n_episodes', 'param_space'?, 'tap_rel_gap'?}). The tuned agent
        # replaces curriculum_heuristic as the Phase-0 imitation target.
        _ht_cfg = tc_dict.get('curriculum_heuristic_tune')
        ht_tune = None
        if _ht_cfg is not None:
            _ht_type = str(_ht_cfg.get('agent_type', 'valuedensity'))
            _ht_space = _ht_cfg.get('param_space')
            if not _ht_space:
                _ht_space = {
                    'max_concurrent': {'type': 'int', 'low': 1,
                                       'high': env.config.n_assets},
                    'risk_weight':    {'type': 'float', 'low': 0.0, 'high': 2.0},
                    'degrad_weight':  {'type': 'float', 'low': 0.0, 'high': 2.0},
                    'threshold':      {'type': 'float', 'low': 0.0, 'high': 1.0},
                }

            def _ht_factory(params, _t=_ht_type, _env=(curriculum_env or env),
                            _seed=config.seed):
                return _build_agent(
                    AgentConfig.from_dict({'agent_type': _t,
                                           'extra': dict(params)}),
                    _env, _seed)

            ht_tune = {
                'agent_type': _ht_type,
                'seconds': float(_ht_cfg.get('seconds', 14400.0)),
                'n_episodes': int(_ht_cfg.get('n_episodes', 10)),
                'param_space': _ht_space,
                'factory': _ht_factory,
                'tap_rel_gap': _ht_cfg.get('tap_rel_gap'),
                'plateau_seconds': float(_ht_cfg.get('plateau_seconds', 0.0)),
            }

        trainer = PPOTrainer(agent, env, ppo_config, logger,
                             curriculum_env=curriculum_env,
                             heuristic_agent=heuristic_agent,
                             travel_surrogate=travel_surrogate,
                             surrogate_schedule=surrogate_schedule,
                             ht_tune=ht_tune)
    elif config.agent.agent_type == 'exit':
        from training.exit_trainer import ExItConfig, ExItTrainer
        ex = config.agent.extra or {}
        _rh = ex.get('rollout_horizon', 10)
        exit_config = ExItConfig(
            n_iterations=int(ex.get('n_iterations', 5)),
            n_label_episodes=int(ex.get('n_label_episodes', 10)),
            rollout_horizon=(int(_rh) if _rh is not None else None),
            n_rollouts=int(ex.get('n_rollouts', 30)),
            rollout_selection=ex.get('rollout_selection', 'adaptive'),
            p_threshold=float(ex.get('p_threshold', 0.02)),
            min_rollouts=int(ex.get('min_rollouts', 20)),
            max_rollouts=int(ex.get('max_rollouts', 100)),
            rollout_batch=int(ex.get('rollout_batch', 5)),
            action_threshold=float(ex.get('action_threshold', 0.5)),
            bc_epochs=int(ex.get('bc_epochs', 30)),
            bc_entropy_coef=float(ex.get('bc_entropy_coef', 1e-3)),
            gate_episodes=int(tc_dict.get('gate_episodes', 16)),
            n_eval_episodes=int(tc_dict.get('n_eval_episodes', 50)),
            eval_interval=int(tc_dict.get('eval_interval', 1)),
            time_budget=float(tc_dict.get('time_budget', 86400.0)),
            T_tail=_T_tail,
            seed=config.seed,
            eval_seed=(int(tc_dict['eval_seed']) if tc_dict.get('eval_seed') is not None else None),
            config_hash=_config_hash,
            n_workers=_n_workers,
            snapshot_interval_seconds=float(tc_dict.get('snapshot_interval_seconds', 0.0)),
            defer_eval=bool(tc_dict.get('defer_eval', False)),
            tap_backend=config.tap_backend,
        )
        trainer = ExItTrainer(agent, env, exit_config, logger)
    elif config.agent.agent_type == 'dcl':
        from training.dcl_trainer import DCLConfig, DCLTrainer
        dx = config.agent.extra or {}
        dcl_config = DCLConfig(
            n_rounds=int(dx.get('n_rounds', 3)),
            samples_per_round=int(dx.get('samples_per_round', 2000)),
            collect_steps=int(dx.get('collect_steps', 0)),
            label_buffer_capacity=int(dx.get('label_buffer_capacity', 0)),
            label_buffer_policy=dx.get('label_buffer_policy', 'fifo'),
            buffer_recency_decay=float(dx.get('buffer_recency_decay', 1.0)),
            decay_only_when_full=bool(dx.get('decay_only_when_full', False)),
            rollout_horizon=dx.get('rollout_horizon', None),
            n_rollouts=int(dx.get('n_rollouts', 30)),
            rollout_selection=dx.get('rollout_selection', 'fixed'),
            sh_budget_per_arm=dx.get('sh_budget_per_arm', None),
            p_threshold=float(dx.get('p_threshold', 0.02)),
            min_rollouts=int(dx.get('min_rollouts', 20)),
            max_rollouts=int(dx.get('max_rollouts', 100)),
            rollout_batch=int(dx.get('rollout_batch', 5)),
            action_threshold=float(dx.get('action_threshold', 0.0)),
            initial_action=dx.get('initial_action', 'policy'),
            value_fn_kind=dx.get('value_fn', 'xgboost'),
            finite_horizon=bool(dx.get('finite_horizon', True)),
            eval_interval=int(tc_dict.get('eval_interval', 1)),
            n_eval_episodes=int(tc_dict.get('n_eval_episodes', 10)),
            time_budget=float(tc_dict.get('time_budget', 86400.0)),
            T_tail=_T_tail,
            seed=config.seed,
            eval_seed=(int(tc_dict['eval_seed']) if tc_dict.get('eval_seed') is not None else None),
            config_hash=_config_hash,
            n_workers=int(tc_dict.get('n_workers', 1)),
            tap_backend=config.tap_backend,
            snapshot_interval_seconds=float(tc_dict.get('snapshot_interval_seconds', 0.0)),
            defer_eval=bool(tc_dict.get('defer_eval', False)),
        )
        trainer = DCLTrainer(agent, env, dcl_config, logger,
                             travel_surrogate=travel_surrogate,
                             surrogate_schedule=surrogate_schedule)
    else:
        trainer = Trainer(agent, env, training_config, logger, seed=config.seed,
                          tap_backend=config.tap_backend)
        trainer.travel_surrogate = travel_surrogate
        trainer.surrogate_schedule = surrogate_schedule

    return env, agent, trainer


def _check_extra_keys(agent_type: str, extra: dict, allowed: set) -> None:
    """Fail loudly on unrecognised keys in an agent's `extra` block.

    Config values are read via `extra.get(key, default)`, so a misspelled or
    renamed key is otherwise *silently ignored* and the agent falls back to its
    default — e.g. `max_steps` instead of `rollout_horizon` once silently
    disabled the rollout lookahead and made the agent ~10x worse than its base
    policy. Validating the keys up front turns that class of mistake into an
    immediate, explicit error instead of a corrupted experiment.
    """
    unknown = set(extra) - set(allowed)
    if not unknown:
        return
    import difflib
    lines = []
    for key in sorted(unknown):
        hint = difflib.get_close_matches(key, allowed, n=1)
        suffix = f" (did you mean {hint[0]!r}?)" if hint else ""
        lines.append(f"  - {key!r}{suffix}")
    raise ValueError(
        f"Unknown key(s) in agent.extra for agent_type={agent_type!r}:\n"
        + "\n".join(lines)
        + f"\nValid keys: {sorted(allowed)}"
    )


# Recognised `extra` keys per agent_type. Used by _check_extra_keys to reject
# typos/renamed keys instead of silently falling back to defaults. Extend this
# when adding a new `extra.get(...)` read for one of these agent types.
_ROLLOUT_EXTRA_KEYS = {
    'n_rollouts', 'rollout_horizon', 'rollout_seed', 'action_threshold',
    'initial_action', 'rollout_selection', 'p_threshold', 'min_rollouts',
    'max_rollouts', 'rollout_batch', 'rollout_policy',
    # search time guard + in-rollout zone guard (2026-12-08); off when absent
    'time_budget_seconds', 'time_budget_episodes', 'time_budget_safety', 'rollout_zone_guard',
}
_DCL_EXTRA_KEYS = {
    # decomposition + classifier
    'action_search', 'policy_type', 'value_fn', 'finite_horizon',
    'use_global_context', 'hidden_dims', 'policy_lr', 'policy_epochs',
    'policy_batch_size', 'clf_kwargs', 'class_weight', 'heuristic_policy',
    # approximate-policy-iteration loop
    'n_rounds', 'samples_per_round', 'collect_steps', 'label_buffer_capacity',
    'label_buffer_policy', 'buffer_recency_decay', 'decay_only_when_full', 'cpi_alpha',
    # rollout-improvement oracle
    'rollout_horizon', 'n_rollouts', 'rollout_selection', 'sh_budget_per_arm',
    'p_threshold', 'min_rollouts', 'max_rollouts', 'rollout_batch',
    'action_threshold', 'initial_action',
}
_REACTIVE_EXTRA_KEYS = {'threshold', 'repair_threshold', 'restrict_threshold'}
_PACED_EXTRA_KEYS = {'threshold', 'pace_threshold'}
_LEADTIME_EXTRA_KEYS = {'lead_epochs', 'repair_lead', 'restrict_lead'}
_NETCONCURRENCY_EXTRA_KEYS = {'threshold', 'max_concurrent', 'spread_penalty'}
_HOLDING_EXTRA_KEYS = {'threshold', 'max_concurrent', 'defer_window',
                       'restrict_flow_quantile'}
_VALUEDENSITY_EXTRA_KEYS = {'max_concurrent', 'risk_weight', 'degrad_weight', 'threshold'}
_WORSTFIRST_EXTRA_KEYS = {'max_concurrent', 'threshold', 'use_length'}
_CLAIRVOYANT_EXTRA_KEYS = {'use_dp', 'warm_start', 'max_sweeps', 'time_budget_s',
                          'n_grid', 'nf_max', 'ir_penalty', 'ir_lambda'}
_EXIT_EXTRA_KEYS = {'ppo', 'n_iterations', 'n_label_episodes', 'rollout_horizon',
                    'n_rollouts', 'rollout_selection', 'p_threshold', 'min_rollouts',
                    'max_rollouts', 'rollout_batch', 'action_threshold',
                    'bc_epochs', 'bc_entropy_coef'}
_EXPLORE_FLIP_EXTRA_KEYS = {'base', 'p_base', 'p_high', 'd_ref', 'act_bias', 'renovate_bias'}
_FLIP_SEED_SALT = 0x666C6970  # 'flip' — keep the flip rng stream independent
_MIXTURE_EXTRA_KEYS = {'policies'}
# Allowed keys for one entry of a mixture's `policies` list.
_MIXTURE_ENTRY_KEYS = {'weight', 'agent_type', 'extra', 'value_fn', 'action_gen'}
_MIXTURE_SAMPLED_ENTRY_KEYS = {'weight', 'agent_type', 'renovate_range',
                               'repair_gap_range', 'restrict_gap_range'}
_MIXTURE_SEED_SALT = 0x6D6978  # 'mix' — keep the mixture rng independent of the flip rng


def _asset_flow_proxy(env: InfraEnv) -> np.ndarray:
    """Static per-asset nominal-capacity TAP flow, shape (N,).

    Solved once (not per step) so network-aware heuristics (NetConcurrencyAgent,
    HoldingAgent) can rank/spread renovations without calling TAP inside act().
    """
    flows = np.asarray(env.tap_fn.solve(env.network.nominal_capacities))
    return flows[env.network.asset_indices]


# Keyword arguments PPOAgent.__init__ accepts through agent.extra.ppo_kwargs
# (exp4-collapse added pair_mask / value_norm / popart_beta; ar_order is set
# by the builder, not by configs).
_PPO_KWARGS = {'n_actions', 'actor_lr', 'critic_lr', 'clip_eps', 'entropy_coef',
               'value_coef', 'gae_lambda', 'ppo_epochs', 'mini_batch_size',
               'pair_mask', 'value_norm', 'popart_beta', 'anchor_kl_target', 'anchor_beta',
               'critic_mode',
               # PADC fixes (2026-11-15): zone-cut guard on the PPO sampler, travel-head transform
               'zone_guard', 'travel_transform', 'travel_symlog_scale'}


def _ar_asset_order(env: InfraEnv) -> tuple[np.ndarray, dict]:
    """Decision order of the autoregressive PPO actor (exp4-collapse AR arm):
    assets sorted by the number of zone-splitting pairs they belong to
    (descending — the assets others must condition on decide first), ties by
    standalone single-closure travel cost (descending; `compute_additive_travel_lut`,
    N exact TAP solves on the real-TAP env — zeros under a null TAP, then the
    asset index breaks the tie). Returns (order, provenance dict)."""
    n = env.config.n_assets
    pair_count = env.pair_partner.sum(axis=1).astype(int)
    single = np.zeros(n)
    try:
        if env._additive_travel is None and env._travel_model is None:
            from env.mdp import compute_additive_travel_lut
            single = np.asarray(compute_additive_travel_lut(env)[0], dtype=float)
    except Exception as e:            # order must never block a build
        print(f"[ar-order] single-closure costs unavailable ({e}); index tie-break only")
    order = np.array(sorted(range(n), key=lambda i: (-int(pair_count[i]), -float(single[i]), i)),
                     dtype=int)
    info = {'order': order.tolist(), 'pair_count': pair_count.tolist(),
            'single_closure_cost': single.tolist(),
            'pairs': [list(map(int, p)) for p in env.zone_pairs]}
    return order, info


def _perasset_extra_keys(n: int) -> set:
    """Allowed `extra` keys for a `reactiveperasset` heuristic: 3 thresholds per asset."""
    return {f'{p}_{i}' for i in range(n)
            for p in ('repair_threshold', 'restrict_threshold', 'renovate_threshold')}


def _perasset_thresholds_from_extra(extra: dict, n: int) -> np.ndarray:
    """Map flat per-asset threshold keys into the (N, 3) array PerAssetReactiveAgent expects.

    Columns are [repair, restrict, renovate] (see PerAssetReactiveAgent docstring).
    Used both by _build_agent (warmstart / rollout base policy) and the optuna agent_factory.
    """
    return np.column_stack([
        [extra[f'repair_threshold_{i}']   for i in range(n)],
        [extra[f'restrict_threshold_{i}'] for i in range(n)],
        [extra[f'renovate_threshold_{i}'] for i in range(n)],
    ])  # shape (N, 3)


def _mixture_policy_factory(p: dict, env: InfraEnv, seed: int):
    """Build a ``factory(rng) -> Agent`` for one entry of a mixture's ``policies`` list.

    ``agent_type == 'reactive_sampled'`` is a pseudo-type valid ONLY inside a mixture:
    each episode it samples thresholds ``res <= rep <= ren`` (renovate from
    ``renovate_range``; repair/restrict offset below it by ``repair_gap_range`` /
    ``restrict_gap_range``) and returns a fresh ``ReactiveAgent``. Any other agent_type
    is a normal spec, built once (the factory ignores ``rng`` and returns it)."""
    pt = p.get('agent_type')
    if pt == 'reactive_sampled':
        unknown = set(p) - _MIXTURE_SAMPLED_ENTRY_KEYS
        if unknown:
            raise ValueError(
                f"Unknown key(s) in mixture 'reactive_sampled' entry: {sorted(unknown)}; "
                f"valid: {sorted(_MIXTURE_SAMPLED_ENTRY_KEYS)}")
        from agents.heuristics import ReactiveAgent
        cfg = env.config
        ren_r = tuple(p.get('renovate_range', (0.55, 1.0)))
        rep_g = tuple(p.get('repair_gap_range', (0.05, 0.30)))
        res_g = tuple(p.get('restrict_gap_range', (0.05, 0.30)))

        def factory(rng, cfg=cfg, ren_r=ren_r, rep_g=rep_g, res_g=res_g):
            ren = float(rng.uniform(*ren_r))
            rep = max(0.0, ren - float(rng.uniform(*rep_g)))
            res = max(0.0, rep - float(rng.uniform(*res_g)))
            return ReactiveAgent(ren, cfg, repair_threshold=rep, restrict_threshold=res)
        return factory

    unknown = set(p) - _MIXTURE_ENTRY_KEYS
    if unknown:
        raise ValueError(
            f"Unknown key(s) in mixture policy entry (agent_type={pt!r}): {sorted(unknown)}; "
            f"valid: {sorted(_MIXTURE_ENTRY_KEYS)}")
    sub = _build_agent(AgentConfig.from_dict(p), env, seed)   # 'weight' ignored by from_dict
    return lambda rng, sub=sub: sub


def _build_agent(agent_config: AgentConfig, env: InfraEnv, seed: int, n_workers: int = 1) -> Agent:
    """Build the agent of ``agent_config``; a rule-based heuristic gets the zone-cut
    safeguard when the instance asks for it (``heuristic_safeguard``, 2026-11-11). Nested
    builds (mixtures, rollout bases, warm starts) come back through here, so they carry it too."""
    from agents.heuristics import attach_zone_guard
    return attach_zone_guard(_build_agent_unguarded(agent_config, env, seed, n_workers=n_workers),
                             env.network)


def _build_agent_unguarded(agent_config: AgentConfig, env: InfraEnv, seed: int,
                           n_workers: int = 1) -> Agent:
    at = agent_config.agent_type
    extra = agent_config.extra

    if at in ('reactive', 'optuna_heuristic'):
        # 'optuna_heuristic' carries tuning-only keys (param_space, etc.) consumed
        # in build_experiment, so only validate the plain reactive case.
        if at == 'reactive':
            _check_extra_keys(at, extra, _REACTIVE_EXTRA_KEYS)
        from agents.heuristics import ReactiveAgent
        return ReactiveAgent(
            threshold=extra.get('threshold', 0.7),
            env_config=env.config,
            repair_threshold=extra.get('repair_threshold', None),
            restrict_threshold=extra.get('restrict_threshold', None),
        )

    if at == 'paced':
        _check_extra_keys(at, extra, _PACED_EXTRA_KEYS)
        from agents.heuristics import PacedAgent
        return PacedAgent(threshold=extra.get('threshold', 0.7), pace_threshold=extra.get('pace_threshold'),
                          env_config=env.config)

    if at == 'reactiveperasset':
        from agents.heuristics import PerAssetReactiveAgent
        n = env.config.n_assets
        _check_extra_keys(at, extra, _perasset_extra_keys(n))
        thr = _perasset_thresholds_from_extra(extra, n)
        return PerAssetReactiveAgent(thresholds=thr, env_config=env.config)

    if at == 'leadtime':
        _check_extra_keys(at, extra, _LEADTIME_EXTRA_KEYS)
        from agents.heuristics import LeadTimeAgent
        return LeadTimeAgent(
            lead_epochs=extra.get('lead_epochs', 4.0),
            env_config=env.config,
            repair_lead=extra.get('repair_lead', None),
            restrict_lead=extra.get('restrict_lead', None),
        )

    if at == 'netconcurrency':
        _check_extra_keys(at, extra, _NETCONCURRENCY_EXTRA_KEYS)
        from agents.heuristics import NetConcurrencyAgent
        return NetConcurrencyAgent(
            threshold=extra.get('threshold', 0.7),
            env_config=env.config,
            max_concurrent=extra.get('max_concurrent', 3),
            spread_penalty=extra.get('spread_penalty', 0.0),
            asset_flow=_asset_flow_proxy(env),
        )

    if at == 'holding':
        _check_extra_keys(at, extra, _HOLDING_EXTRA_KEYS)
        from agents.heuristics import HoldingAgent
        return HoldingAgent(
            threshold=extra.get('threshold', 0.7),
            env_config=env.config,
            max_concurrent=extra.get('max_concurrent', 3),
            defer_window=extra.get('defer_window', 4.0),
            restrict_flow_quantile=extra.get('restrict_flow_quantile', 0.5),
            asset_flow=_asset_flow_proxy(env),
        )

    if at == 'valuedensity':
        _check_extra_keys(at, extra, _VALUEDENSITY_EXTRA_KEYS)
        from agents.heuristics import ValueDensityAgent
        return ValueDensityAgent(
            env_config=env.config,
            max_concurrent=extra.get('max_concurrent', 3),
            risk_weight=extra.get('risk_weight', 1.0),
            degrad_weight=extra.get('degrad_weight', 1.0),
            threshold=extra.get('threshold', 0.0),
        )

    if at == 'worstfirst':
        _check_extra_keys(at, extra, _WORSTFIRST_EXTRA_KEYS)
        from agents.heuristics import WorstFirstAgent
        return WorstFirstAgent(
            env_config=env.config,
            max_concurrent=extra.get('max_concurrent', 3),
            threshold=extra.get('threshold', 0.5),
            use_length=extra.get('use_length', True),
        )

    if at in ('adp', 'dqn', 'actor_critic'):
        finite_horizon = extra.get('finite_horizon', True)
        if agent_config.value_fn == 'decomposed' and at != 'adp':
            # The component targets (mc_return_travel) exist only on the ADP
            # (post-decision MC) path; DQN's TD target has no travel split.
            raise ValueError("value_fn='decomposed' is only supported for agent_type='adp'")
        vf = _build_value_fn(agent_config.value_fn, finite_horizon=finite_horizon,
                             env=env, extra=extra)
        # Symlog value-target transform (mirrors the surrogate's measured win on
        # heavy-tailed euro targets): fit sign·log1p(|y|), invert on predict.
        # Composes with the advantage baseline (transform applied AFTER the
        # baseline subtraction, inverted before it is added back).
        _vtt = extra.get('value_target_transform', 'identity')
        if _vtt != 'identity':
            vf.set_target_transform(_vtt)
        # (c) Advantage target: subtract a per-epoch baseline b(t) from the ADP
        # cost-to-go target so the value fn resolves the act-vs-wait signal
        # instead of the dominant time trend. predict adds b(t) back, so the
        # action-generator Q reconstruction stays a valid cost estimate (XGB+NN).
        _ab = extra.get('advantage_baseline', False)
        if _ab:
            if _ab is True or _ab == 'epoch':
                vf.set_baseline_enabled(True)
            elif _ab == 'heuristic_state':
                # (c) variant: frozen b_h(s) fit on the first (post-warmstart ⇒
                # heuristic) batch; V' learns the advantage over the heuristic
                # policy per state instead of over the epoch mean.
                vf.set_baseline_mode('heuristic_state')
            else:
                raise ValueError(
                    "advantage_baseline must be true/'epoch'/'heuristic_state', "
                    f"got {_ab!r}")
        # Optional b_h capacity override (heuristic_state mode; round-4 weak-b_h
        # arm: e.g. {"max_depth": 3, "n_estimators": 100}).
        _hb = extra.get('hbase_xgb')
        if _hb:
            vf.set_state_baseline_params(_hb)
        if agent_config.action_gen == 'portfolio':
            # Learned heuristic selection: candidates = the portfolio members'
            # proposed joint actions, ranked by Q = C + V'. Needs env + seed to
            # build the member policies, so it cannot go through _build_action_gen.
            ag = _build_portfolio_gen(
                extra, env, seed,
                log_q_breakdown=extra.get('log_q_breakdown', False))
        else:
            ag = _build_action_gen(agent_config.action_gen,
                                   log_q_breakdown=extra.get('log_q_breakdown', False))

        from training.trainer import TrainingConfig  # reuse default

        if at == 'adp':
            from agents.dqn import ADPAgent
            # init_action: 'empty' (search from do-nothing) | 'policy' (search from
            # the warmstart heuristic's action). The warmstart_policy itself is
            # attached in build_experiment, which can see training.warmstart.
            return ADPAgent(vf, ag, env, TrainingConfig(), finite_horizon=finite_horizon,
                            init_action_mode=extra.get('init_action', 'empty'),
                            n_step=int(extra.get('n_step', 0)))

        if at == 'dqn':
            from agents.dqn import DQNAgent
            return DQNAgent(vf, ag, env, TrainingConfig(), finite_horizon=finite_horizon,
                            init_action_mode=extra.get('init_action', 'empty'),
                            td_n=int(extra.get('td_n', 1)))

        # actor_critic — build an ADPAgent as the value-based critic
        from agents.dqn import ADPAgent
        adp = ADPAgent(vf, ag, env, TrainingConfig(), finite_horizon=finite_horizon)
        from agents.fn.policy import PolicyNetwork
        from agents.actor_critic import ActorCriticAgent
        input_dim = (5 * env.config.n_assets + 1) if finite_horizon else 5 * env.config.n_assets
        pnet = PolicyNetwork(input_dim=input_dim, n_assets=env.config.n_assets,
                             hidden_dims=extra.get('hidden_dims', [256, 256]),
                             T=env.config.T, finite_horizon=finite_horizon)
        return ActorCriticAgent(adp, pnet,
                                patience=extra.get('patience', 20))

    if at == 'pretrained':
        # Frozen pretrained policy: rebuild the agent from another config's
        # `agent` block (same architecture/params) on THIS env, then load its
        # trained artifacts. Non-learning by construction (the wrapped agent is
        # used act-only: DCL round-0 base, MC-rollout base, eval subject).
        #   extra: {'config': 'configs/foo.json',        # source experiment config
        #           'load_path': 'pretrained/foo/agent'}  # save() dir
        _check_extra_keys(at, extra, {'config', 'load_path'})
        src = ExperimentConfig.from_file(extra['config'])
        inner = _build_agent(src.agent, env, seed, n_workers=1)
        inner.load(extra['load_path'])
        return inner

    if at == 'exit':
        # Expert iteration (round-5 arm A): the agent IS a pretrained PPOAgent
        # (the apprentice + deployed policy); the ExIt loop lives in
        # training/exit_trainer.py (wired in build_experiment).
        _check_extra_keys(at, extra, _EXIT_EXTRA_KEYS)
        ppo_spec = extra.get('ppo')
        if not ppo_spec:
            raise ValueError("agent_type='exit' requires extra.ppo = "
                             "{'config': ..., 'load_path': ...} (the pretrained actor seed).")
        return _build_agent(
            AgentConfig(agent_type='pretrained', extra=dict(ppo_spec)), env, seed)

    if at == 'qmc':
        # MC fitted-Q on state-action pairs; steepest-descent search scored by Q
        # directly (no env cost calls). Full-MC targets only — reject bootstrap
        # at run time via QMCAgent.predict.
        from agents.dqn import QMCAgent
        return QMCAgent(
            env=env,
            xgb_params=extra.get('xgb_params'),
            finite_horizon=extra.get('finite_horizon', True),
            target_transform=extra.get('value_target_transform', 'identity'),
            init_action_mode=extra.get('init_action', 'empty'),
            max_sweeps=int(extra.get('max_sweeps', 4)),
        )

    if at == 'ppo':
        from agents.ppo import PPOAgent
        finite_horizon = extra.get('finite_horizon', True)
        input_dim = (5 * env.config.n_assets + 1) if finite_horizon else 5 * env.config.n_assets
        ppo_kwargs = dict(extra.get('ppo_kwargs', {}))
        # exp4-collapse switches live in ppo_kwargs; a misspelt one must fail here.
        _check_extra_keys('ppo.ppo_kwargs', ppo_kwargs, _PPO_KWARGS)
        actor_arch = extra.get('actor_arch', 'flat')
        ar_info = None
        if actor_arch == 'ar':
            # AR arm: fixed decision order = pair involvement desc, then
            # standalone single-closure travel cost desc (N TAP solves at build time).
            ar_order, ar_info = _ar_asset_order(env)
            ppo_kwargs['ar_order'] = ar_order
        agent = PPOAgent(
            env=env,
            input_dim=input_dim,
            n_assets=env.config.n_assets,
            hidden_dims=extra.get('hidden_dims', [256, 256]),
            finite_horizon=finite_horizon,
            actor_arch=actor_arch,
            actor_asset_id=extra.get('actor_asset_id', 'index'),   # per-asset identity (2026-11-03)
            actor_hidden_dims=extra.get('actor_hidden_dims'),         # actor-only width (T_WIDE)
            **ppo_kwargs,
        )
        if ar_info is not None:
            agent.ar_order_info = ar_info      # written to <run_dir>/ar_order.json
        return agent

    if at == 'marl':
        from agents.marl import CTDEAgent
        return CTDEAgent()

    if at in ('rollout', 'sequential_rollout'):
        _check_extra_keys(at, extra, _ROLLOUT_EXTRA_KEYS)
        if at == 'rollout':
            from agents.rollout import MonteCarloRolloutAgent as RolloutCls
        else:
            from agents.rollout import SequentialMCRolloutAgent as RolloutCls
        rollout_policy_cfg = extra.get('rollout_policy', {'agent_type': 'reactive', 'threshold': 0.7})
        rollout_policy = _build_agent(
            AgentConfig(
                agent_type=rollout_policy_cfg['agent_type'],
                extra={k: v for k, v in rollout_policy_cfg.items() if k != 'agent_type'},
            ),
            env, seed,
        )
        return RolloutCls(
            rollout_policy=rollout_policy,
            env=env,
            n_rollouts=extra.get('n_rollouts', 30),
            rollout_horizon=extra.get('rollout_horizon', None),
            seed=extra.get('rollout_seed', seed),
            action_threshold=extra.get('action_threshold', 0.5),
            initial_action=extra.get('initial_action', 'policy'),
            # Adaptive (sequential Wilcoxon) rollout budgeting is the default
            # (p=0.02, min=20, max=100 — the chosen Pareto operating point from
            # the instance_10p sweep: ~sub-1% mean cost regret at ~62% rollouts
            # saved). Set rollout_selection='fixed' to restore the legacy
            # fixed-n_rollouts behaviour. See docs/adaptive_rollout_literature.md.
            selection=extra.get('rollout_selection', 'adaptive'),
            p_threshold=extra.get('p_threshold', 0.02),
            min_rollouts=extra.get('min_rollouts', 20),
            max_rollouts=extra.get('max_rollouts', 100),
            rollout_batch=extra.get('rollout_batch', 5),
            # B = time_budget_seconds over the evaluation's waves of n_workers episodes
            time_budget_seconds=extra.get('time_budget_seconds'),
            time_budget_workers=n_workers,
            time_budget_episodes=int(extra.get('time_budget_episodes', 50)),
            time_budget_safety=float(extra.get('time_budget_safety', 0.95)),
            rollout_zone_guard=bool(extra.get('rollout_zone_guard', False)),
        )

    if at == 'dcl':
        _check_extra_keys(at, extra, _DCL_EXTRA_KEYS)
        from agents.dcl import DCLAgent, build_decomposition

        action_search = extra.get('action_search', 'sequential')
        decomposition = build_decomposition(
            action_search,
            env,
            estimator_kind=extra.get('policy_type', 'xgboost'),
            use_global_context=extra.get('use_global_context', True),
            hidden_dims=extra.get('hidden_dims', [256, 256]),
            lr=extra.get('policy_lr', 1e-3),
            epochs=extra.get('policy_epochs', 30),
            batch_size=extra.get('policy_batch_size', 256),
            clf_kwargs=extra.get('clf_kwargs', None),
            class_weight=extra.get('class_weight', None),
            finite_horizon=extra.get('finite_horizon', True),
        )
        heuristic_cfg = extra.get('heuristic_policy',
                                  {'agent_type': 'reactive', 'extra': {'threshold': 0.8}})
        heuristic = _build_agent(AgentConfig.from_dict(heuristic_cfg), env, seed)
        return DCLAgent(policy=decomposition, base_heuristic=heuristic,
                        env=env, action_search=action_search,
                        cpi_alpha=float(extra.get('cpi_alpha', 0.0)),
                        cpi_seed=seed)

    if at == 'clairvoyant':
        # Perfect-information (wait-and-see) baseline. Solves a per-seed
        # deterministic plan from the episode's exact replayed noise; a lower
        # bound on any non-anticipative policy's cost. `warm_start` is an optional
        # {agent_type, extra} heuristic spec used as a local-search start.
        _check_extra_keys(at, extra, _CLAIRVOYANT_EXTRA_KEYS)
        from agents.clairvoyant import ClairvoyantAgent
        _tb = extra.get('time_budget_s', None)
        _ms = extra.get('max_sweeps', None)          # None ⇒ run BCD to its local optimum
        return ClairvoyantAgent(
            use_dp=bool(extra.get('use_dp', True)),
            warm_start_spec=extra.get('warm_start', None),
            max_sweeps=(int(_ms) if _ms is not None else None),
            time_budget_s=(float(_tb) if _tb is not None else None),
            n_grid=int(extra.get('n_grid', 128)),
            nf_max=int(extra.get('nf_max', 24)),
            seed=seed,
            # information-relaxation bound (synthesis paper): 'netfree' | 'travel'
            ir_penalty=extra.get('ir_penalty', None),
            ir_lambda=float(extra.get('ir_lambda', 1.0)),
        )

    if at == 'donothing':
        _check_extra_keys(at, extra, set())
        from agents.heuristics import DoNothingAgent
        return DoNothingAgent(env.config)

    if at == 'explore_flip':
        # Behavior wrapper: base policy + the old warmstart "bit-flip" exploration.
        # Composes as a mixture mode (flip-wrap a reactive mode, leave do-nothing pure).
        _check_extra_keys(at, extra, _EXPLORE_FLIP_EXTRA_KEYS)
        base_spec = extra.get('base')
        if not base_spec:
            raise ValueError("agent_type='explore_flip' requires a 'base' policy spec in agent.extra.")
        from agents.heuristics import FlipWrapperAgent
        base = _build_agent(AgentConfig.from_dict(base_spec), env, seed)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), _FLIP_SEED_SALT]))
        return FlipWrapperAgent(
            base, env, rng,
            p_base=float(extra.get('p_base', 1.0 / 120)),
            p_high=float(extra.get('p_high', 0.50)),
            d_ref=float(extra.get('d_ref', 0.5)),
            act_bias=float(extra.get('act_bias', 0.9)),
            renovate_bias=float(extra.get('renovate_bias', 0.7)),
        )

    if at == 'ga':
        # Adaptive GA planner (agents/ga/DESIGN.md): receding-horizon SAA with
        # PLBE-accelerated evaluation. Non-learner, clairvoyant-style lifecycle
        # (no env held; the eval harness supplies it per episode). Extra keys
        # are the GAConfig dataclass fields — the dataclass is the single
        # source of truth, so the validator imports it lazily here.
        from agents.ga import GAConfig, GAPlannerAgent
        _check_extra_keys(at, extra, GAConfig.extra_keys())
        return GAPlannerAgent(config=GAConfig.from_extra(extra), seed=seed)

    if at == 'mixture':
        # Per-episode weighted mixture of behavior policies (warmstart diversification).
        # Flips are now per-policy: to add acting-bias exploration to a mode, make that
        # mode an 'explore_flip' wrapping a base policy — and leave the 'donothing' mode
        # un-wrapped so failure-coverage episodes stay pure.
        _check_extra_keys(at, extra, _MIXTURE_EXTRA_KEYS)
        from agents.mixture import MixtureAgent
        policies = extra.get('policies', [])
        if not policies:
            raise ValueError("agent_type='mixture' requires a non-empty 'policies' list in agent.extra.")
        modes = [(float(p.get('weight', 1.0)), _mixture_policy_factory(p, env, seed))
                 for p in policies]
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), _MIXTURE_SEED_SALT]))
        return MixtureAgent(modes, rng)

    raise ValueError(f"Unknown agent_type: {at!r}")


def _build_portfolio_gen(extra: dict, env: InfraEnv, seed: int,
                         log_q_breakdown: bool = False):
    """Build a PortfolioGenerator from `agent.extra.portfolio` (adp/dqn only).

    `portfolio` is a non-empty list of {agent_type, extra} policy specs (same
    schema as training.warmstart / a mixture entry — any _build_agent type
    works, including 'pretrained'). Optional
    `portfolio_include_do_nothing` (default true) adds the all-zeros action as
    an always-available candidate.
    """
    from agents.action_gen import PortfolioGenerator
    specs = extra.get('portfolio')
    if not specs:
        raise ValueError(
            "action_gen='portfolio' requires a non-empty 'portfolio' list of "
            "{agent_type, extra} policy specs in agent.extra.")
    policies = [_build_agent(AgentConfig.from_dict(s), env, seed) for s in specs]
    names = [s.get('agent_type', type(p).__name__)
             for s, p in zip(specs, policies)]
    return PortfolioGenerator(
        policies, names=names,
        include_do_nothing=bool(extra.get('portfolio_include_do_nothing', True)),
        log_q_breakdown=log_q_breakdown)


def _build_value_fn(name: str, finite_horizon: bool = True, env: InfraEnv | None = None,
                    extra: dict | None = None):
    """`env` is needed by graph-structured VFs ('gnn'); `extra` carries the
    round-5 VF knobs (monotone_vf, vf_warm_refit) read here so every consumer
    of a value_fn name (adp/dqn/actor_critic, DCL value head) shares them."""
    extra = extra or {}
    if name == 'xgboost':
        from agents.fn.value_fn import XGBoostValueFn
        warm = extra.get('vf_warm_refit') or {}
        return XGBoostValueFn(
            finite_horizon=finite_horizon,
            monotone=bool(extra.get('monotone_vf', False)),
            refit_mode='warm' if warm else 'scratch',
            trees_per_refit=int(warm.get('trees_per_refit', 200)),
            max_trees=int(warm.get('max_trees', 2000)),
            thinning=extra.get('vf_thinning'),
        )
    if extra.get('monotone_vf') or extra.get('vf_warm_refit') or extra.get('vf_thinning'):
        raise ValueError(
            f"monotone_vf / vf_warm_refit / vf_thinning are only supported for "
            f"value_fn='xgboost', got value_fn={name!r}")
    if name == 'neural':
        from agents.fn.value_fn import NeuralValueFn
        return NeuralValueFn(finite_horizon=finite_horizon)
    if name == 'ranking':
        from agents.fn.ranking import RankingValueFn
        return RankingValueFn(finite_horizon=finite_horizon)
    if name == 'decomposed':
        from agents.fn.value_fn import DecomposedValueFn
        return DecomposedValueFn(finite_horizon=finite_horizon)
    if name == 'separable':
        from agents.fn.value_fn import SeparableValueFn
        return SeparableValueFn(finite_horizon=finite_horizon,
                                alpha=float(extra.get('separable_alpha', 1e-3)))
    if name == 'gnn':
        if env is None:
            raise ValueError("value_fn='gnn' needs the env (network graph).")
        from agents.fn.gnn_value_fn import GNNValueFn
        gk = extra.get('gnn_kwargs') or {}
        return GNNValueFn(env.network, finite_horizon=finite_horizon, **gk)
    raise ValueError(f"Unknown value_fn: {name!r}")


def _build_action_gen(name: str, log_q_breakdown: bool = False):
    if name == 'local_search':
        from agents.action_gen import LocalSearchGenerator
        return LocalSearchGenerator(log_q_breakdown=log_q_breakdown)
    if name == 'sequential':
        from agents.action_gen import SequentialGenerator
        return SequentialGenerator(log_q_breakdown=log_q_breakdown)
    if name == 'bdq':
        from agents.action_gen import BDQGenerator
        return BDQGenerator()
    raise ValueError(f"Unknown action_gen: {name!r}")
