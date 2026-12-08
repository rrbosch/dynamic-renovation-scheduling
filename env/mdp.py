"""MDP environment for infrastructure maintenance scheduling."""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional

from env.network import NetworkData
from env.degradation import (gamma_step, markov_degrade_step,
                             markov_renovation_step, wiener_step)
from env.noise import keyed_philox
from env.tap import TAPSolver
from env.travel_model import closure_config, nominal_baseline_tstt


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class State:
    d:      np.ndarray  # (N,) condition levels in [0,1]
    h:      np.ndarray  # (N,) remaining renovation work (>0 = under renovation)
    ell:    np.ndarray  # (N,) load restriction indicator (bool-like float)
    r:      np.ndarray  # (N,) repair-used indicator (bool-like float)
    n_fail: np.ndarray  # (N,) consecutive failed steps
    t:      int = 0     # current epoch index (populated by InfraEnv)

    def features(self) -> np.ndarray:
        """Flat concatenation, shape (5N,). Input to value function."""
        return np.concatenate([self.d, self.h, self.ell, self.r, self.n_fail])

    def copy(self) -> 'State':
        return State(self.d.copy(), self.h.copy(),
                     self.ell.copy(), self.r.copy(), self.n_fail.copy(), self.t)


# ---------------------------------------------------------------------------
# EnvConfig
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EnvConfig:
    n_assets: int
    gamma: float
    mu_h: float | np.ndarray
    sigma_h: float | np.ndarray
    delta_repair: float
    alpha0: np.ndarray        # (N,) baseline shape rates
    beta: np.ndarray          # (N,) Gamma rate parameters
    c_ren: np.ndarray         # (N,) renovation costs (€/asset)
    c_rep: np.ndarray         # (N,) repair costs (€/asset)
    asset_lengths_m: np.ndarray  # (N,) metres per asset
    T: int = 120
    dt: float = 0.5
    d_fail: float = 1.0
    # Transition dynamics: 'gamma_wiener' (default: Gamma degradation + Wiener
    # renovation progress) or 'markov' (advance-one-state deterioration chain +
    # geometric renovation completion, matched to the same expected lifespans /
    # durations — see env/degradation.py). Instance-level key `dynamics`.
    dynamics: str = 'gamma_wiener'
    markov_n_states: int = 10
    # Markov hazard shape: 'uniform' (same advance probability in every state),
    # 'escalating' (probability doubles per state: x/2x/4x/... — Exp-3, W8) or
    # 'geometric' (p[y] = p0*ratio^(y/(K-1)), clamped at 1 and recalibrated to
    # e_fail — a fixed hazard curve of normalized condition so the state count
    # can vary; synthesis paper D18). All three are per-state tables, see
    # env.degradation.markov_hazard_table.
    markov_hazard: str = 'uniform'
    markov_hazard_ratio: float = 1.0      # 'geometric' only: p(1)/p(0)
    # Markov renovation progress when any sigma_h > 0: 'geometric' (default:
    # memoryless completion, h carries no progress signal) or 'wiener' (the
    # gamma family's drift + diffusion progress, observable remaining work h;
    # synthesis paper D29). Instance-level key `markov_renovation`.
    markov_renovation: str = 'geometric'
    # Renovation progress noise: 'calendar' (default: epoch t's eps drives whatever
    # renovation runs at t) or 'project' (the k-th renovation of an asset draws its
    # own stream, so its duration does not depend on its start epoch; synthesis
    # paper D30, env.renovation.ProgressNoiseSource). Instance key `renovation_noise`.
    renovation_noise: str = 'calendar'
    # Semi-deterministic dynamics blend: per-asset degradation increment =
    # det_blend * E[increment] + (1-det_blend) * sampled increment (Wiener
    # diffusion scaled by 1-det_blend). Two roles, one field (composition rule,
    # 2026-09-20):
    #  * the value built from the instance JSON (`det_blend`, default 0.0 =
    #    fully stochastic) is the environment's TRUE dynamics — what every
    #    evaluation runs on (PPOTrainer.evaluate asserts equality with it) and
    #    what the GA belief evaluator propagates;
    #  * the PPO curriculum ladder (W8 CV) overrides it TRANSIENTLY via
    #    dataclasses.replace around collection batches with values >= the
    #    instance's, running from 1 down to the instance's value, and restores
    #    the instance config in a finally block.
    det_blend: float = 0.0
    eta_ren: float = 0.05
    eta_load: float = 0.50
    restrict_degrad_multiplier: float = 0.5   # degradation rate multiplier reduction under restriction
    vot: float = 10.76           # value of time (euros per vehicle-hour)
    traffic_cost_factor: float = 1.0  # scales raw traffic cost
    risk_base: float = 10_000.0       # €/m/year per failure step (scalar floor)
    # Per-asset escalation base (decision #15, 2026-09-29): the instance stores
    # risk_base_per_asset[i] = max(risk_base, closure-anchored value) where the
    # closure-anchored value makes K years (default 4) of cumulative hold cost
    # equal one renovation of asset i (construction + single-closure travel
    # over the renovation duration) — so no asset is ever cheaper to abandon
    # than to renovate, whatever its closure cost. None = the scalar everywhere
    # (every instance generated before 2026-09-29). Read it via risk_rate().
    risk_base_per_asset: Optional[np.ndarray] = None
    d_init: Optional[np.ndarray] = None
    allow_repair:   bool = True   # if False, repair action is always infeasible
    allow_restrict: bool = True   # if False, load-restriction action is always infeasible
    # Agent-side information only (never read by the dynamics or the costs): the
    # exact travel cost per epoch when asset i alone is closed, from the instance's
    # risk_rule.single_closure_cost_per_epoch (#15). The per-asset PPO actor's
    # 'static' identity encoding reads it (2026-11-03); None on older instances.
    single_closure_cost: Optional[np.ndarray] = None

    class Config:
        # Allow numpy arrays in frozen dataclass
        arbitrary_types_allowed = True

    def risk_rate(self) -> np.ndarray:
        """(N,) escalation base in €/m/year per failure step: the per-asset
        array when the instance carries one, else the scalar broadcast."""
        if self.risk_base_per_asset is not None:
            r = np.asarray(self.risk_base_per_asset, dtype=float)
            if r.shape != (self.n_assets,):
                raise ValueError(f"risk_base_per_asset must have shape ({self.n_assets},), "
                                 f"got {r.shape}")
            return r
        return np.full(self.n_assets, float(self.risk_base))


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class InfraEnv:
    """
    MDP environment for infrastructure maintenance scheduling.

    Actions: 0=none, 1=repair, 2=renovate, 3=restrict
    """

    ACTION_NONE = 0
    ACTION_REPAIR = 1
    ACTION_RENOVATE = 2
    ACTION_RESTRICT = 3

    def __init__(
        self,
        network: NetworkData,
        tap_fn: TAPSolver,
        config: EnvConfig,
        rng_seed: int = 0,
    ):
        self.network = network
        self.tap_fn = tap_fn
        self.config = config
        # Stateless, phase-keyed randomness (see env/noise.py). The env no longer
        # holds a mutable stepping RNG; each episode derives a fresh generator
        # from (phase, base_seed, episode_idx) via begin_episode(). `rng_seed`
        # becomes the default base seed used when a caller does not pass one.
        self._base_seed = int(rng_seed)
        self._noise_gen: Optional[np.random.Generator] = None  # transition noise (per episode)
        self._progress = None   # project-indexed progress tracker (renovation_noise='project')
        self._reset_gen: Optional[np.random.Generator] = None  # d_init sampling (per episode)
        self._episode_ready = False   # True after begin_episode(), until consumed by reset()
        self._auto_ep = 0             # counter for the auto-begin fallback
        self._t = 0

        # Pre-compute baseline travel cost: full nominal capacities, no ongoing projects,
        # solved at the strict BASELINE_REL_GAP whatever tolerance the solver runs at
        # (a loose baseline biased every travel cost by a constant; see travel_model).
        self._c_travel_baseline = nominal_baseline_tstt(network, tap_fn)
        self.last_cost_breakdown = (0.0, 0.0, 0.0)  # (c_travel, c_maint, c_risk)
        # Optional NAIVE-ADDITIVE travel mode (PPO curriculum, item 4). When set to
        # (ct_ren, ct_res) — per-asset marginal single-closure travel costs (€, already
        # tcf/vot/dt-scaled; see compute_additive_travel_lut) — c_travel is the SUM of the
        # active assets' marginals instead of a TAP solve. This drops the super-additive
        # congestion synergy (that is precisely what Phase 2 on the real env then adds),
        # giving the curriculum a cheap, non-zero, per-project travel signal. None ⇒ normal
        # TAP-based travel (no hot-path cost for real envs).
        self._additive_travel: Optional[tuple[np.ndarray, np.ndarray]] = None
        # Optional pluggable travel-cost model (env/travel_model.py; report
        # docs/surrogate_tap_integration.md §4). When set, ALL travel-cost
        # computation (step costs + travel_cost helper) delegates to it and no
        # TAP is solved by the env itself. Takes precedence over the legacy
        # _additive_travel mode. None ⇒ exact TAP path, bit-identical to before.
        self._travel_model = None            # Optional[TravelCostModel]
        # Optional label sink: called as sink(kappa, extra_veh_hours, phase) for
        # every EXACT travel solve the env performs (step + travel_cost). Used
        # to harvest on-policy surrogate labels (make_label_sink filters out
        # evaluation phases — report §4 rule 1). None ⇒ zero hot-path cost.
        self._travel_label_sink = None
        self._phase: Optional[str] = None    # phase tag of the current episode
        # exp4-collapse (2026-10-07): zone-splitting asset pairs, computed
        # lazily from the graph (env/zone_pairs.py); read by the PPO agent for
        # the pair_hits diagnostic and the MASK arm. Never touches step()/reset().
        self._zone_pairs: Optional[list] = None

    @property
    def zone_pairs(self) -> list:
        """Sorted (i, j) asset pairs whose joint renovation splits the zone set."""
        if self._zone_pairs is None:
            from env.zone_pairs import zone_splitting_pairs
            self._zone_pairs = zone_splitting_pairs(self.network)
        return self._zone_pairs

    @property
    def pair_partner(self) -> np.ndarray:
        """(N, N) bool partner matrix of zone_pairs."""
        from env.zone_pairs import partner_matrix
        return partner_matrix(self.zone_pairs, self.config.n_assets)

    # ------------------------------------------------------------------
    # Episode randomness keying
    # ------------------------------------------------------------------

    def begin_episode(self, phase: str, episode_idx: int,
                      base_seed: int | None = None) -> None:
        """Arm the next episode with a stateless, phase-keyed noise stream.

        All randomness for the upcoming episode (the `d_init` sampling in
        reset() and the per-step transition noise in step()) is derived
        deterministically from ``(phase, seed, episode_idx)`` — independent of
        any prior draws, of how many episodes ran before, of parallelism, and of
        resumes. Different ``phase`` tags ("training" / "evaluation" /
        "rollout" / ...) yield structurally independent streams.

        Call this immediately before reset() for each episode. `base_seed`
        defaults to the env's construction seed.
        """
        seed = self._base_seed if base_seed is None else int(base_seed)
        self._noise_gen = keyed_philox("transition", phase, seed, int(episode_idx))
        self._reset_gen = keyed_philox("reset", phase, seed, int(episode_idx))
        self._episode_ready = True
        self._phase = phase
        self._progress = None
        if self.config.renovation_noise == 'project':
            from env.renovation import ProgressNoiseSource
            self._progress = ProgressNoiseSource(phase, seed, int(episode_idx),
                                                 self.config.n_assets).tracker()
        elif self.config.renovation_noise != 'calendar':
            raise ValueError(f"unknown renovation_noise {self.config.renovation_noise!r} "
                             f"(expected 'calendar' | 'project')")

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> State:
        """
        Sample initial state:
          d ~ Uniform(0, 0.5) per asset
          h = 0, ell = 0, r = 0

        If begin_episode() was not called since the last reset, an auto-begin
        fallback keys the episode on ("default", base_seed, auto_counter) so
        ad-hoc env use (tests, scripts) stays deterministic.
        """
        cfg = self.config
        if not self._episode_ready:
            self.begin_episode("default", self._auto_ep)
            self._auto_ep += 1
        self._episode_ready = False  # consumed; explicit callers re-arm each episode

        d = (cfg.d_init.copy() if cfg.d_init is not None
             else self._reset_gen.uniform(0.0, 0.5, size=cfg.n_assets))
        h = np.zeros(cfg.n_assets)
        ell = np.zeros(cfg.n_assets)
        r = np.zeros(cfg.n_assets)
        n_fail = np.zeros(cfg.n_assets)
        self._t = 0
        return State(d, h, ell, r, n_fail)

    def set_state(self, state: State, t: int) -> None:
        """
        Restore the environment to a previously visited (state, t) without
        copying any expensive objects (network, tap_fn, config).
        Allows rollout agents to fork from a checkpoint using env.step() if
        needed, instead of deepcopying the environment.
        """
        if self.config.renovation_noise != 'calendar':
            raise NotImplementedError('set_state cannot restore project-indexed '
                                      'progress noise (renovation_noise=project)')
        self._t = t

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, state: State, action: np.ndarray) -> tuple[State, float, bool]:
        """
        action: (N,) int array, values in {0,1,2,3}.
        1. Assert feasibility (raises ValueError if action is infeasible).
        2. Compute effective capacities.
        3. Solve TAP -> flows.
        4. Compute cost.
        5. Apply degradation (gamma_step) and renovation progress (wiener_step).
        6. Apply renovation completions: where h<=0, reset d=0, ell=0, r=0.
        Returns (next_state, cost, done).
        """
        cfg = self.config
        net = self.network

        # 1. Feasibility check
        self.assert_feasible(state, action)

        # 2. Apply action effects on state (for s_post)
        state_post = self.post_decision_state(state, action, check=False)

        # 3+4. Effective capacities + TAP — only when travel cost comes from the
        # exact TAP path. A pluggable travel model (or the additive curriculum
        # mode) computes c_travel itself in _compute_cost; solving TAP here
        # would be wasted work (and, for surrogate envs, defeat the purpose).
        if self._travel_model is None and self._additive_travel is None:
            caps = self._effective_capacities(state_post)
            flows = self.tap_fn.solve(caps)
        else:
            caps = flows = None

        # 5. Cost (use post-action capacities already computed above)
        total, c_travel, c_maint, c_risk = self._compute_cost(state, action, flows, caps,
                                                              s_post=state_post)
        cost = total
        self.last_cost_breakdown = (c_travel, c_maint, c_risk)

        # 6 & 7. Stochastic transitions from post-decision state.
        # Noise comes from the episode-scoped, phase-keyed generator (armed in
        # begin_episode / reset); the same inverse-CDF transform is used as in
        # rollouts (see degradation.py). Lazily auto-begin if step() is somehow
        # reached without a reset (e.g. set_state forking).
        if self._noise_gen is None:
            self.begin_episode("default", self._auto_ep)
            self._auto_ep += 1
            self._episode_ready = False
        n = cfg.n_assets
        noise = (self._noise_gen.random(n), self._noise_gen.standard_normal(n))
        if self._progress is not None:            # project-indexed progress (D30)
            noise = (noise[0], self._progress.draw(state.h, state_post.h, noise[1]))
        next_state, _ = self.stochastic_transition(state_post, self._t + 1, noise)
        self._t += 1
        next_state.t = self._t
        done = self._t >= cfg.T
        return next_state, cost, done

    # ------------------------------------------------------------------
    # Post-decision state
    # ------------------------------------------------------------------

    def post_decision_state(self, state: State, action: np.ndarray,
                            check: bool = True) -> State:
        """
        State after applying action but before stochastic transitions.
        Used for value function targets: v = cost + gamma * V(s_post).

        check=False skips assert_feasible; callers that pre-checked feasibility
        (action generators, step()) should pass check=False to avoid the redundant
        feasible_actions() call.
        """
        cfg = self.config
        if check:
            self.assert_feasible(state, action)

        renovate = action == self.ACTION_RENOVATE
        repair = action == self.ACTION_REPAIR
        restrict = action == self.ACTION_RESTRICT

        # np.where creates new arrays naturally — no upfront .copy() needed
        h = np.where(renovate, 1.0, state.h)
        d = np.where(repair, np.maximum(0.0, state.d - cfg.delta_repair), state.d)
        r = np.where(repair, 1.0, state.r)
        ell = np.where(restrict, 1.0, state.ell)

        s_post = State(d, h, ell, r, state.n_fail.copy())
        s_post.t = state.t              # same epoch as input state (pre-transition)
        return s_post

    # ------------------------------------------------------------------
    # Effective capacities
    # ------------------------------------------------------------------

    def _effective_capacities(self, state: State) -> np.ndarray:
        """
        Shape (E,). Each asset is a bidirectional link: renovation/restriction
        reduces the capacity of *all* directed edges of the asset (both
        directions). Assets under renovation get eta_ren * c_e, assets under
        restriction get eta_load * c_e, others unchanged. Renovation takes
        precedence over restriction.

        Must stay in sync with travel_model.capacities_from_config (the
        κ-based twin used by the pluggable travel models).
        """
        cfg = self.config
        net = self.network
        nominal = net.nominal_capacities
        caps = nominal.copy()

        under_ren = state.h > 0      # (N,)
        under_load = state.ell > 0   # (N,)

        # Per-asset capacity factor (renovation precedence over restriction).
        factor = np.ones(net.n_assets)
        factor[under_load & ~under_ren] = cfg.eta_load
        factor[under_ren] = cfg.eta_ren

        # Apply to every directed edge of each asset's bidirectional link.
        # Assignment from nominal (not *=) is robust to any repeated edge index.
        asset_edges = net.asset_edges
        if asset_edges is None:                      # legacy single-edge fallback
            asset_edges = net.asset_indices[:, None]
        for col in range(asset_edges.shape[1]):
            e = asset_edges[:, col]
            caps[e] = nominal[e] * factor

        return caps

    # ------------------------------------------------------------------
    # Travel cost helper (for action generators)
    # ------------------------------------------------------------------

    def _additive_c_travel(self, s_post: State) -> float:
        """Naive-additive travel: sum the per-asset marginal single-closure costs of the
        currently-active assets (renovation precedence over restriction). See
        `_additive_travel` / `compute_additive_travel_lut`."""
        ct_ren, ct_res = self._additive_travel
        under_ren = s_post.h > 0
        under_load = (s_post.ell > 0) & (~under_ren)
        return float(np.sum(ct_ren[under_ren]) + np.sum(ct_res[under_load]))

    def travel_cost(self, s_post: State) -> float:
        """
        Compute c_travel for a given post-decision state by calling TAP.
        Used by action generators to include traffic cost in Q(s, a).
        Delegates to the pluggable travel model when one is set.
        """
        if self._travel_model is not None:
            return self._travel_model.travel_cost(s_post)
        if self._additive_travel is not None:
            return self._additive_c_travel(s_post)
        cfg = self.config
        net = self.network
        caps = self._effective_capacities(s_post)
        flows = self.tap_fn.solve(caps)
        tt = net.free_flow_tt * (
            1.0 + net.bpr_beta * (flows / np.maximum(caps, 1e-9)) ** net.bpr_nu
        )
        extra_veh_hours = (float(np.sum(flows * tt)) - self._c_travel_baseline) / 60.0
        if self._travel_label_sink is not None:
            self._travel_label_sink(closure_config(s_post), extra_veh_hours, self._phase)
        return cfg.traffic_cost_factor * cfg.vot * extra_veh_hours * cfg.dt * 365

    def set_travel_model(self, model) -> None:
        """Plug in a TravelCostModel (env/travel_model.py) — F1 additive, F2
        surrogate, or F3 exact. All env travel-cost computation delegates to it
        (step costs included; env.step then skips its own TAP solve). Pass None
        to restore the built-in exact TAP path."""
        self._travel_model = model

    def set_travel_label_sink(self, sink) -> None:
        """Attach sink(kappa, extra_veh_hours, phase), called for every exact
        travel solve the env performs — see travel_model.make_label_sink.
        Pass None to detach."""
        self._travel_label_sink = sink

    def stochastic_transition(
        self, s_post: State, t: int, noise: tuple[np.ndarray, np.ndarray]
    ) -> tuple[State, int]:
        """
        Apply stochastic transitions from a post-decision state.

        noise = (u, eps), each shape (N,): u are uniforms for the Gamma
        degradation increment, eps are standard normals for the Wiener
        renovation step. The caller supplies the noise so rollout agents can
        feed state/seed-derived common random numbers (CRN) and the real
        environment can feed its own rng draws.
        Returns (next_state, t+1).
        """
        cfg = self.config
        u, eps = noise

        if cfg.dynamics == 'gamma_wiener':
            d_new = gamma_step(s_post.d, cfg.alpha0, cfg.beta, s_post.ell, cfg.dt, u,
                               restrict_degrad_multiplier=cfg.restrict_degrad_multiplier,
                               det_blend=cfg.det_blend)
            h_new = wiener_step(s_post.h, cfg.mu_h, cfg.sigma_h, cfg.dt, eps,
                                det_blend=cfg.det_blend)
        elif cfg.dynamics == 'markov':
            d_new = markov_degrade_step(s_post.d, cfg.alpha0, cfg.beta, s_post.ell,
                                        cfg.dt, u,
                                        restrict_degrad_multiplier=cfg.restrict_degrad_multiplier,
                                        n_states=cfg.markov_n_states,
                                        hazard=cfg.markov_hazard,
                                        det_blend=cfg.det_blend,
                                        hazard_ratio=cfg.markov_hazard_ratio)
            if np.all(np.asarray(cfg.sigma_h) == 0.0):
                # De-varianced instances (Exp-3, W8: sigma_h = 0 removes
                # renovation-duration variance): deterministic drift progress.
                # Geometric completion would reintroduce the variance the
                # generation explicitly removed.
                h_new = wiener_step(s_post.h, cfg.mu_h, 0.0, cfg.dt, eps)
            elif cfg.markov_renovation == 'wiener':
                # Wiener progress, as gamma_wiener (synthesis paper D29).
                h_new = wiener_step(s_post.h, cfg.mu_h, cfg.sigma_h, cfg.dt, eps,
                                    det_blend=cfg.det_blend)
            else:
                # NOTE: geometric completion has no meaningful det_blend
                # (Bernoulli event; h carries no progress signal) — unblended.
                h_new = markov_renovation_step(s_post.h, cfg.mu_h, cfg.dt, eps)
        else:
            raise ValueError(f"unknown dynamics {cfg.dynamics!r} "
                             f"(expected 'gamma_wiener' | 'markov')")
        d_new = np.where(s_post.h > 0, s_post.d, d_new)

        ell_new = s_post.ell.copy()
        r_new = s_post.r.copy()

        completed = (s_post.h > 0) & (h_new <= 0)
        d_new = np.where(completed, 0.0, d_new)
        ell_new = np.where(completed, 0.0, ell_new)
        r_new = np.where(completed, 0.0, r_new)
        h_new = np.where(h_new <= 0, 0.0, h_new)

        still_failed = (d_new >= cfg.d_fail) & (h_new == 0)
        n_fail_new = np.where(still_failed, s_post.n_fail + 1, 0.0)

        next_state = State(d_new, h_new, ell_new, r_new, n_fail_new)
        next_state.t = t
        return next_state, t + 1

    def maint_risk_cost(self, state: State, action: np.ndarray) -> tuple[float, float]:
        """(c_maint, c_risk) — the two cheap, travel-free cost components.
        Single source of the formulas for immediate_cost and the travel-model
        search paths (which batch c_travel separately)."""
        cfg = self.config
        c_maint = float(
            np.sum(cfg.c_ren * (action == self.ACTION_RENOVATE)) +
            np.sum(cfg.c_rep * (action == self.ACTION_REPAIR))
        )
        failed = (state.d >= cfg.d_fail) & (state.h == 0)
        c_risk = float(np.sum(
            cfg.risk_rate() * state.n_fail * cfg.asset_lengths_m * cfg.dt * failed
        ))
        return c_maint, c_risk

    def immediate_cost(self, state: State, action: np.ndarray, s_post: State,
                       travel_model=None) -> float:
        """
        C(s, a) = c_maint + c_risk + c_travel.
        s_post must already be computed (post_decision_state(state, action)).
        Callers pass s_post explicitly to avoid recomputing it when it is
        already needed for value function prediction.

        `travel_model` (optional TravelCostModel) overrides the travel term for
        THIS call only — used by rollout oracles to evaluate candidates at a
        cheaper fidelity while the env itself stays exact (surrogate report
        §3.4). None ⇒ the env's own travel path (default, unchanged).
        """
        c_maint, c_risk = self.maint_risk_cost(state, action)
        c_travel = (travel_model.travel_cost(s_post) if travel_model is not None
                    else self.travel_cost(s_post))
        return c_maint + c_risk + c_travel

    def immediate_cost_components(
        self, state: State, action: np.ndarray, s_post: State,
        travel_model=None,
    ) -> tuple[float, float, float]:
        """Same as immediate_cost but returns (c_maint, c_risk, c_travel) separately.

        Used by opt-in diagnostic logging (action generators) to decompose
        Q(s,a) = c_maint + c_risk + c_travel + V'(s_post). Not on the hot path.
        """
        c_maint, c_risk = self.maint_risk_cost(state, action)
        c_travel = (travel_model.travel_cost(s_post) if travel_model is not None
                    else self.travel_cost(s_post))
        return c_maint, c_risk, c_travel

    # ------------------------------------------------------------------
    # Cost
    # ------------------------------------------------------------------

    def _compute_cost(self, state: State, action: np.ndarray,
                      flows: np.ndarray, caps: np.ndarray,
                      s_post: 'State | None' = None) -> tuple[float, float, float, float]:
        """Travel time cost + maintenance costs + escalating risk."""
        cfg = self.config
        net = self.network

        if self._travel_model is not None and s_post is not None:
            # Pluggable travel-cost model (F1/F2/F3 — env/travel_model.py).
            c_travel = self._travel_model.travel_cost(s_post)
        elif self._additive_travel is not None and s_post is not None:
            # Naive-additive curriculum travel (item 4): no TAP, no synergy.
            c_travel = self._additive_c_travel(s_post)
        else:
            # Traffic cost using already-computed post-decision capacities
            tt = net.free_flow_tt * (
                1.0 + net.bpr_beta * (flows / np.maximum(caps, 1e-9)) ** net.bpr_nu
            )
            extra_veh_hours = (float(np.sum(flows * tt)) - self._c_travel_baseline) / 60.0
            c_travel = cfg.traffic_cost_factor * cfg.vot * extra_veh_hours * cfg.dt * 365
            if self._travel_label_sink is not None and s_post is not None:
                self._travel_label_sink(closure_config(s_post), extra_veh_hours, self._phase)

        # Construction costs (c_ren = 50_000 * length, c_rep = 25_000 * length)
        c_maint = float(
            np.sum(cfg.c_ren * (action == self.ACTION_RENOVATE)) +
            np.sum(cfg.c_rep * (action == self.ACTION_REPAIR))
        )

        # Escalating risk for failed assets not yet under renovation
        failed = (state.d >= cfg.d_fail) & (state.h == 0)
        c_risk = float(np.sum(
            cfg.risk_rate() * state.n_fail * cfg.asset_lengths_m * cfg.dt * failed
        ))

        return c_travel + c_maint + c_risk, c_travel, c_maint, c_risk

    # ------------------------------------------------------------------
    # Feasibility
    # ------------------------------------------------------------------

    def feasible_actions(self, state: State) -> np.ndarray:
        """
        Shape (N, 4) bool. Column i = feasibility of action i.
        """
        n = self.config.n_assets
        mask = np.ones((n, 4), dtype=bool)

        under_ren = state.h > 0

        # repair: not under renovation AND repair not yet used AND repair allowed
        mask[:, self.ACTION_REPAIR] = (~under_ren) & (state.r == 0) & self.config.allow_repair

        # renovate: not already renovating
        mask[:, self.ACTION_RENOVATE] = ~under_ren

        # restrict: not under renovation AND no restriction active AND restrict allowed
        mask[:, self.ACTION_RESTRICT] = (~under_ren) & (state.ell == 0) & self.config.allow_restrict

        return mask

    def assert_feasible(self, state: State, action: np.ndarray) -> None:
        """Raise ValueError if any action is infeasible for the given state."""
        feas = self.feasible_actions(state)
        valid = feas[np.arange(self.config.n_assets), action]
        if valid.all():
            return
        violations = np.where(~valid)[0].tolist()
        if violations:
            details = ', '.join(
                f"asset {i}: action={action[i]} not in {np.where(feas[i])[0].tolist()}"
                for i in violations
            )
            raise ValueError(f"Infeasible actions at assets: {details}")

    @property
    def t(self) -> int:
        return self._t


def compute_additive_travel_lut(env: 'InfraEnv') -> tuple[np.ndarray, np.ndarray]:
    """Per-asset marginal single-closure travel costs for the naive-additive curriculum (item 4).

    For each asset i, ``ct_ren[i]`` = the real (TAP-based) travel cost when *only* asset i is under
    renovation (η_ren) from an otherwise-pristine network, and ``ct_res[i]`` likewise for restriction
    (η_load). Values are in € (tcf/vot/dt-scaled, exactly as env.travel_cost returns), so the additive
    curriculum travel is just their sum over active assets — no synergy. Must be called on a
    **real-TAP** env (before any additive mode is enabled); ~2N TAP solves, once."""
    if env._additive_travel is not None or env._travel_model is not None:
        raise ValueError("compute_additive_travel_lut must run on a real-TAP env "
                         "(additive mode off, no travel model plugged in).")
    n = env.config.n_assets
    z = np.zeros(n)
    ct_ren = np.zeros(n)
    ct_res = np.zeros(n)
    for i in range(n):
        s_ren = State(z.copy(), z.copy(), z.copy(), z.copy(), z.copy())
        s_ren.h[i] = 1.0                      # asset i under renovation
        ct_ren[i] = env.travel_cost(s_ren)
        s_res = State(z.copy(), z.copy(), z.copy(), z.copy(), z.copy())
        s_res.ell[i] = 1.0                    # asset i restricted
        ct_res[i] = env.travel_cost(s_res)
    return ct_ren, ct_res


def closure_anchored_risk_base(env: 'InfraEnv', k_years: float = 4.0,
                               floor: float | None = None,
                               single_closure_cost: np.ndarray | None = None
                               ) -> tuple[np.ndarray, dict]:
    """Per-asset escalation base r_i (€/m/year per failure step), decision #15.

    Rule: holding asset i failed for K = k_years / dt epochs must cost, cumulatively,
    at least one renovation of that asset,
        R_i = c_ren_i + C_close_i / (mu_h_i * dt),
    where C_close_i is the exact single-closure travel cost per epoch (asset i alone
    under renovation, nominal network otherwise) and 1/(mu_h_i * dt) the expected
    closure duration in epochs. With the escalating cost r_i * n * L_i * dt summed over
    n = 1..K this gives r_i* = R_i / (L_i * dt * K(K+1)/2). The stored value is the
    FLOORED rule max(floor, r_i*), floor = the instance's scalar risk_base (10,000
    €/m): assets whose renovation is cheap keep today's escalation; only assets whose
    closure is expensive (the network hubs) are lifted, by up to ~7,000x on Anaheim,
    so that abandoning them is never optimal. Motivation (2026-09-28/29): with the
    scalar the perfect-information plan left 4 of 20 ana20 assets failed for the whole
    horizon because a 3-year closure at 15-148 B per epoch cost more than 80 years of
    linear escalation (~12 B discounted).

    Returns (r, info); info carries the ingredients for the instance file.
    """
    cfg = env.config
    n = cfg.n_assets
    dt = float(cfg.dt)
    if floor is None:
        floor = float(cfg.risk_base)
    if single_closure_cost is None:
        single_closure_cost, _ = compute_additive_travel_lut(env)
    c_close = np.asarray(single_closure_cost, dtype=float)
    c_ren = np.asarray(cfg.c_ren, dtype=float)
    L = np.asarray(cfg.asset_lengths_m, dtype=float)
    mu = np.broadcast_to(np.asarray(cfg.mu_h, dtype=float), (n,))
    dur = 1.0 / (mu * dt)                                  # closure epochs per renovation
    R = c_ren + c_close * dur
    K = max(1, int(round(float(k_years) / dt)))
    S = K * (K + 1) / 2.0
    r_star = R / (L * dt * S)
    r = np.maximum(float(floor), r_star)
    info = {'kind': 'closure_anchored_floored', 'k_years': float(k_years), 'k_epochs': int(K),
            'floor': float(floor), 'single_closure_cost_per_epoch': c_close.tolist(),
            'renovation_duration_epochs': dur.tolist(), 'renovation_cost_incl_closure': R.tolist(),
            'r_star': r_star.tolist(), 'n_lifted': int((r_star > floor).sum())}
    return r, info
