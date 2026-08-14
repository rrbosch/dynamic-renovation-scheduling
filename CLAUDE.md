# CLAUDE.md — RL Infrastructure Maintenance Scheduling (pointer)

This root file is deliberately thin. The live project context for Claude sessions is
`.claude/CLAUDE.md` (always-on summary; its section numbering preserves the old root's, so
references like "CLAUDE.md §2" or "§8" resolve there) plus `.claude/rules/*.md` (path-scoped
deep reference). The one substantive thing kept here is the **canonical paper ↔ code notation
table** below, corrected 2026-08-06 against the code (notation audit: paper repo,
`notes/notation-audit-2026-08-06.md`).

Paper: **"Reinforcement Learning for Dynamic Infrastructure Renovation Scheduling"**
(Bosch, Rogetzer, van Heeswijk, Mes — University of Twente).

## Where things live

| Topic | Home |
|---|---|
| Usage intent, MDP summary, project structure, code status, design principles | `.claude/CLAUDE.md` |
| Degradation / renovation / cost formulas, terminology, design rationale | `.claude/rules/mdp-cost-model.md` |
| `State` / `EnvConfig` tables, multi-fidelity travel model (F1/F2/F3), env hooks | `.claude/rules/env-internals.md` |
| Stateless phase-keyed RNG, CRN (evaluation + rollout) | `.claude/rules/randomness-and-crn.md` |
| Agent internals (value fns, normalization, round-5 machinery) | `.claude/rules/agents-internals.md` |
| Instance generation, instance JSON schema, configs wiring | `.claude/rules/experiments-and-instances.md` |
| Surrogate / multi-fidelity design + the **live experiment campaign log** | `docs/surrogate_tap_integration.md` (campaign: §9–§9g) |
| Experiment strategy & top-level status | `EXPERIMENTS.md` |
| Snellius / HPC | `hpc/` (`snellius_reference.md`, `registry_conventions.md`) |

Each fact has exactly one doc home (the table above). If a doc contradicts the code, **the code
wins** — fix the doc. There is no longer a doc-precedence chain to remember.

## Notation mapping (paper → code) — canonical

The only copy of this table. Older copies (the pre-2026-08 root §7 and the one in
`.claude/rules/mdp-cost-model.md`) glossed `γ`, `T`, `f_degrad`, and `B_travel` incorrectly and
were removed; details in the 2026-08-06 notation audit.

### State, dynamics, costs

| Paper | Code | Notes |
|---|---|---|
| `d_i^t` | `state.d[i]` | condition ∈ [0,1], monotone increasing |
| `h_i^t` | `state.h[i]` | remaining renovation work, normalized to [0,1] (set to 1.0 on renovate) |
| `ℓ_i^t` | `state.ell[i]` | load-restriction indicator |
| `r_i^t` | `state.r[i]` | repair-used indicator (once per renovation cycle) |
| `n_i^t` | `state.n_fail[i]` | consecutive failed epochs |
| `t` | `state.t` | 6th state field; appended as a feature under `finite_horizon` (→ 5N+1) |
| `α_i^0` | `config.alpha0[i]` | baseline Gamma shape rate |
| `β_i` | `config.beta[i]` | Gamma rate parameter |
| `μ^h`, `σ^h` | `config.mu_h`, `config.sigma_h` | always coerced to `(N,)` by the canonical build path |
| `η^ren` | `config.eta_ren` | capacity factor during renovation — consumed in BOTH `InfraEnv._effective_capacities` and `travel_model.capacities_from_config`; keep in sync |
| `η^load` | `config.eta_load` | capacity factor under restriction (same two consumers) |
| `f_degrad` | `config.restrict_degrad_multiplier` | **fraction of α⁰ retained** under restriction: `α = (1 − (1−f)·ℓ)·α⁰` — 0.5 = rate halved, 1.0 = no effect, 0.0 = fully stopped |
| `δ` | `config.delta_repair` | condition improvement from repair |
| `d_fail` | `config.d_fail` | failure threshold (default 1.0) |
| `d^0` | `config.d_init` | `None` ⇒ sampled U(0, 0.5) at reset |
| `A(s)` | `env.feasible_actions` | repair once per cycle (`r == 0`), nothing while `h > 0`, restrict only if `ℓ == 0`; `allow_repair` / `allow_restrict` toggles |
| `L_i` | `config.asset_lengths_m[i]` | asset length (metres) |
| `c_i^ren`, `c_i^rep` | `config.c_ren[i]`, `config.c_rep[i]` | length-proportional: 50 000·L_i / 25 000·L_i |
| `r_base` | `config.risk_base` | €/m/year per failure step |
| `α_tcf` | `config.traffic_cost_factor` | scales the travel cost term |
| `ν_vot` | `config.vot` | €/vehicle-hour. Symbol clash: NOT `network.bpr_nu` (the BPR exponent, 4.0) |
| `B_travel` | `env._c_travel_baseline` | baseline total travel time in **vehicle-minutes** (the /60 comes after subtraction). No longer the single home: `ExactTravel._baseline` holds a copy; `SurrogateTravel` encodes it implicitly (its labels are extra veh-h *relative to* it) |
| `T` | `config.T` | planning horizon in **epochs** (default 120 = 60 yr at dt = 0.5), NOT years. Evaluation episodes run `T + tail_epochs` |
| `T_tail` | instance JSON `T_tail` → `tail_epochs` | evaluation tail: **years** in the instance (default 1× `e_fail_mean`); `configs.py` converts via `int(T_tail / dt)` |
| `Δt` | `config.dt` | epoch length in years (0.5) |
| `γ` | `config.gamma` | **already the per-epoch factor** — `configs.py:163` sets `gamma = inst['gamma'] ** inst['dt']`; the annual value (e.g. 0.97) exists only in the instance JSON. All discounting uses `config.gamma ** t` with `t` = epoch index |

### Network / TAP

| Paper | Code | Notes |
|---|---|---|
| `τ_e^0`, `c_e` | `network.free_flow_tt`, `network.nominal_capacities` | BPR constants: `bpr_beta` = 0.15, `bpr_nu` = 4.0 |
| one asset = one bidirectional link | `NetworkData.asset_edges` `(N, 2)` | both directed edges get the asset's capacity factor; `asset_indices = asset_edges[:, 0]` for flow lookups |
| equilibrium tolerance | `FastTAP.rel_gap_tol` = 1e-3 | `max_iter` = 100 |

### Multi-fidelity travel model (post-dates the old table)

| Paper | Code | Notes |
|---|---|---|
| `κ` | `travel_model.closure_config(state)` | `(N,)` uint8: 0 nominal / 1 restricted / 2 renovating. Derived per state — `EnvConfig` itself has no `kappa` field |
| EVH, `g(κ)` | `TravelCostModel.evh_from_config(κ)` | extra vehicle-hours vs baseline; € conversion `tcf · vot · evh · dt · 365` |
| F1 / F2 / F3 | `AdditiveTravel` / `SurrogateTravel` / `ExactTravel` | additive LUT / on-policy XGBoost / Frank-Wolfe TAP (`env/travel_model.py`) |
| x/y/z labeling rule | `travel_surrogate.every_episodes` (x), `top_y` (y), `promote_after` (z) | demand-driven labeling schedule + promotion z-rule |
| — | `pairwise_ranking_accuracy` | the surrogate go/no-go metric |
| — | `LabelSink.exclude_phases=('evaluation',)` | invariant: evaluation never feeds the surrogate |

Full travel-model reference: `.claude/rules/env-internals.md`; design + campaign:
`docs/surrogate_tap_integration.md` §2, §8–§9.
