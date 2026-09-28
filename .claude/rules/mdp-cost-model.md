---
paths:
  - "env/**"
  - "training/**"
  - "agents/**"
  - "experiments/**"
  - "configs/**"
---

# MDP dynamics, cost model, terminology, design rationale & notation

Domain-model reference for the maintenance-scheduling MDP. The always-on summary (state
variables, actions, objective, truncation modes) lives in `.claude/CLAUDE.md` §2; this file
holds the detailed dynamics, terminology, and design rationale. The paper↔code notation map
lives (canonically, corrected 2026-08-06) in the root `CLAUDE.md` — the copy that used to sit
at the bottom of this file was stale and has been removed.

## Degradation

```
ΔG_i ~ Gamma(α_i(ℓ_i) · Δt,  β_i)
α_i(ℓ_i) = (1 - (1 - restrict_degrad_multiplier) · ℓ_i) · α_i^0
d_i^{t+1} = min(1, d_i + ΔG_i)
```

Shape rate depends only on the load restriction indicator. `restrict_degrad_multiplier`
(default 0.5) is the **fraction of α⁰ retained** under restriction — 0.5 = rate halved,
1.0 = no effect, 0.0 = degradation fully stopped — independent of the capacity effect
`eta_load`. No traffic-flow coupling in degradation. `EnvConfig` has no `kappa` field (the
ternary closure config κ used by the travel model is derived per-state by
`travel_model.closure_config`).

## Renovation duration

```
h^{t+1} = h - μ_h·Δt + σ_h·√Δt·ε,   ε ~ N(0,1)
```
Completes at first epoch where h ≤ 0. On completion: `d←0, ell←0, r←0, h←0`.

## Cost function

```
C(S_t, A_t) = C_maint + C_travel + C_risk
```

**C_maint**: `Σ c_ren_i · 1{a_i=renovate} + c_rep_i · 1{a_i=repair}`

**C_travel**: Extra vehicle-hours (EVH) × VOT, annualized. General form (all fidelities):
```
C_travel = traffic_cost_factor · vot · EVH(κ) · dt · 365
```
where `κ = closure_config(state)` is the ternary closure config and `EVH(κ)` = extra
vehicle-hours vs the nominal-capacity baseline. The exact (F3) path computes
`EVH = (Σ f_e·τ_e − B_travel) / 60` from a TAP solve; `B_travel` = baseline total travel time
at nominal capacities in **vehicle-minutes** (pre-computed once as `env._c_travel_baseline`;
`ExactTravel._baseline` holds a copy, and `SurrogateTravel` encodes it implicitly — its labels
are EVH relative to it). Fidelities F1 (`AdditiveTravel` LUT) / F2 (`SurrogateTravel`,
on-policy XGBoost) / F3 (`ExactTravel`, Frank-Wolfe TAP) live in `env/travel_model.py` —
details in `.claude/rules/env-internals.md`, design in `docs/surrogate_tap_integration.md` §2.

**C_risk**: Escalating risk for failed assets not yet under renovation:
```
C_risk = dt · Σ r_i · n_fail_i · L_i · 1{d_i >= d_fail} · 1{h_i = 0}
```
Risk per epoch increases linearly with duration of failure (`n_fail_i` counter). Assets under active renovation (`h_i > 0`) are excluded. `r_i = EnvConfig.risk_rate()[i]`: the instance's per-asset `risk_base_per_asset` when present, else the scalar `risk_base` (10,000 €/m).

**Per-asset r_i (decision #15, 2026-09-29, floored closure-anchored rule):**
`r_i = max(risk_base, R_i / (L_i · dt · K(K+1)/2))` with `R_i = c_ren_i + C_close_i / (mu_h_i · dt)` (one renovation: construction + exact single-closure travel over the expected closure duration) and `K = 4 years / dt`. Holding an asset failed for four years then costs at least one renovation of it, for every asset and network, so abandonment is never optimal; cheap-to-close assets keep the scalar. Computed by `env.mdp.closure_anchored_risk_base` (2N TAP solves) and written into the instance by `experiments/apply_risk_rule.py` (`risk_base_per_asset` + `risk_rule`). Why: with the scalar, the perfect-information plan on ana20 abandoned the 4 hub assets (closure 15–148 B/epoch) for the whole horizon — 80 years of linear escalation (~12 B discounted) is cheaper than one 3-year closure — and risk was 85–95 % of every policy's cost. The scalar 10,000 €/m had no recorded basis (introduced 2026-07-01 with the per-metre cost model, never calibrated).

## Truncation details

The truncation-mode summary table (`none` / `horizon_rollout` / `bootstrap`) lives in
`.claude/CLAUDE.md` §2. Details:

- **T_tail** is an **instance-level** parameter (years), set at instance generation and stored in
  the instance JSON. Default = **1× `e_fail_mean`** (the expected asset lifespan), overridable via
  `generate_instance.py --t-tail-years`. It is converted to epochs via `int(T_tail / dt)`.
  `configs.py` sources it from the instance (`inst['T_tail']`); old instances lacking the field fall
  back to `mean(beta/alpha0)`. The `training.T_tail` config key is no longer consulted.
- **Evaluation always uses `horizon_rollout`** (T + tail_epochs) regardless of training mode. The
  eval loops run the full `eval_length = T + tail_epochs` and **do not break on `env.step`'s
  `done`** (which fires at the planning horizon `t = T`); the env keeps stepping into the tail. This
  holds for `Trainer` (sequential + parallel worker), `OptunaHeuristicTrainer`, and `PPOTrainer`.
  Note: `horizon_rollout` *training* now also simulates the tail — both training paths (sequential +
  parallel worker) skip the `done`-break when `truncation_mode == 'horizon_rollout'`, collecting all
  T + tail_epochs transitions (verified). `bootstrap`/`none` still stop at `done` (= T).

## Terminology

- **Warmstart** = filling the replay buffer with heuristic-generated transitions before training begins.
  Sized in **states/transitions** via `training.n_warmstart_states` (not episodes); the loop collects
  whole episodes until that many transitions are buffered. Heuristic = `training.warmstart`
  (`{agent_type, extra}`). **Warmstart exploration** is no longer a trainer step: to give V'
  coverage of acting post-states (the heuristic alone is ~98% do-nothing), wrap the warmstart agent
  in the **`explore_flip`** heuristic (`agents.heuristics.FlipWrapperAgent`) — a per-asset, `d`-ramped,
  acting-biased (esp. renovate) flip on top of any base policy, `extra:
  {base, p_base, p_high, d_ref, act_bias, renovate_bias}`. It composes per-policy (one mode of a
  warmstart `mixture` is `explore_flip`-wrapped while the `donothing` mode stays pure). Collection-only,
  reproducible via an explicit rng. (Was baked into `_run_warmstart` via `warmstart_explore_*`,
  removed 2026-06-24.)
- **Advantage baseline** (fix (c), `agent.extra.advantage_baseline`, ADP only, default off) = the value
  fn subtracts a per-epoch baseline `b(t) = mean(mc_return - cost | epoch t)` before fitting (so V'
  learns an *advantage*, removing the dominant epoch-trend variance that swamps the act-vs-wait signal)
  and adds `b(t)` back on `predict`. Encapsulated in `ValueFn` (base class holds `b(t)`; `ADPAgent.update`
  calls `value_fn.fit_targets(post_states, y)`), so `Q(s,a) = C(s,a) + V'(s_post)` stays a valid cost
  estimate for **both** XGBoost and the neural VF. `b(t)` is frozen on the first fit and checkpointed.
  With the flag off, `fit_targets` is bit-identical to the old `fit(X, y)`.
- **init_action** (ADP only, `agent.extra.init_action`) = the seed of the local action search:
  `'empty'` starts from do-nothing (all zeros); `'policy'` starts from the warmstart heuristic's action
  at each decision (same heuristic as the buffer warmstart; wired in `build_experiment`). Independent of
  whether/how the buffer is warmstarted. The action generators (`LocalSearchGenerator`,
  `SequentialGenerator`) take an optional `init_action` arg (None ⇒ zeros).
- **Truncation** = how the end of an episode is handled for training targets (none / horizon_rollout / bootstrap)

## Design decisions

**Why escalating risk (C_risk) instead of flat penalty (C_fail):**
A flat per-epoch penalty `c_fail · 1{d >= d_fail}` provides no incentive to address failure *soon*. The escalating formulation `n_fail · L_i · risk_base · dt` penalizes the *duration* of failure, creating a gradient that increases over time spent in the failed state and naturally reflects accumulating risk (structural weakening, liability).

**Why length-proportional costs:**
`c_ren = 50_000 · L_i`, `c_rep = 25_000 · L_i`. Renovation and repair cost should scale with the physical size of the intervention. This also couples the risk cost to asset size via `L_i`.

**Why 5-variable state (include n_fail):**
Without `n_fail` in the state, the agent cannot distinguish an asset that just entered failure from one that has been failed for 10 epochs. Since cost is escalating, these states have different cost-to-go and the value function must see the counter.

**Two agent classes implement different bootstrapping strategies:**
- `ADPAgent` (agent_type `'adp'`): target = `mc_return - cost` (future-only discounted return). V' approximates future costs only; current-step costs (c_maint, c_travel, c_risk) are added explicitly in action generators as `Q(s,a) = C(s,a) + V'(s_post)`. Trains on post-decision state features. Lower-variance targets; natural for ADP/XGBoost.
- `DQNAgent` (agent_type `'dqn'`): target = `cost + γ·V(s_next; θ_prev)`. TD(0) bootstrap on `s_next` (post-stochastic-transition). Trains on pre-decision state features. More natural for standard DQN, actor-critic, MARL CTDE.
Both `post_state` and `next_state` are stored in every `Transition`.

**Feature space difference (ValueFn vs PolicyNetwork):**
- `ValueFn`: flat 5N state features `[d, h, ell, r, n_fail]` (+ optional `t` column for finite_horizon=True → 5N+1)
- `PolicyNetwork`: per-asset features with global context `[d_i, h_i, ell_i, r_i, n_fail_i, idx, mean_d, mean_nf, t_norm]` (9 features per asset)

This is intentional — the value function operates on the full state vector while the policy network processes per-asset observations with shared context for parameter efficiency.

## Notation mapping (paper → code)

→ Canonical table in the root `CLAUDE.md` (corrected + extended 2026-08-06; single copy —
do not duplicate it back here). Key corrections vs the table that used to live here:
`config.gamma` is **already per-epoch** (`configs.py:163`: `inst['gamma'] ** inst['dt']`);
`config.T` is in **epochs**; `f_degrad` = fraction of α⁰ **retained**; `B_travel` is in
vehicle-minutes and no longer single-homed.
