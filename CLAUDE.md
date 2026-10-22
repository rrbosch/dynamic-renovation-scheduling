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

Paper symbols follow the GA paper's notation (approved 2026-09-29; resolutions and GA sources in `RL Paper/notes/notation-rl-vs-ga-2026-09-29.md`): assets `p ∈ 𝒫`, periods `t ∈ 𝒯`, network `𝒢=(𝒩,𝒜)` with arcs `(i,j)`, O-D `w` with demand `m_w`, flows `f_ij`, link travel time `c_ij = r_ij(1 + a(f_ij/σ_ij)^b)`, state `S_t`, action `u_p^t`, closure configuration `κ_t`. Code names are unchanged.

The only copy of this table. Older copies (the pre-2026-08 root §7 and the one in
`.claude/rules/mdp-cost-model.md`) glossed `γ`, `T`, `f_degrad`, and `B_travel` incorrectly and
were removed; details in the 2026-08-06 notation audit.

### State, dynamics, costs

| Paper | Code | Notes |
|---|---|---|
| `z_p^t` | `state.d[i]` | condition ∈ [0,1], monotone increasing |
| `h_p^t` | `state.h[i]` | remaining renovation work, normalized to [0,1] (set to 1.0 on renovate) |
| `y_p^t` | `state.ell[i]` | load-restriction indicator |
| `ζ_p^t` | `state.r[i]` | repair-used indicator (once per renovation cycle) |
| `τ_p^t` | `state.n_fail[i]` | consecutive failed epochs |
| `t` | `state.t` | 6th state field; appended as a feature under `finite_horizon` (→ 5N+1) |
| `α_p` | `config.alpha0[i]` | baseline Gamma shape rate |
| `β_p` | `config.beta[i]` | Gamma rate parameter |
| `ρ_p`, `ξ_p` | `config.mu_h`, `config.sigma_h` | always coerced to `(N,)` by the canonical build path |
| `η^ren` | `config.eta_ren` | capacity factor during renovation — consumed in BOTH `InfraEnv._effective_capacities` and `travel_model.capacities_from_config`; keep in sync |
| `η^load` | `config.eta_load` | capacity factor under restriction (same two consumers) |
| `ψ` | `config.restrict_degrad_multiplier` | **fraction of α⁰ retained** under restriction: `α = (1 − (1−f)·ℓ)·α⁰` — 0.5 = rate halved, 1.0 = no effect, 0.0 = fully stopped |
| `Δz^rep` | `config.delta_repair` | condition improvement from repair |
| `z^fail` | `config.d_fail` | failure threshold (default 1.0) |
| `z_p^0` | `config.d_init` | `None` ⇒ sampled U(0, 0.5) at reset |
| `𝒰(S_t)`, action `u_p^t` | `env.feasible_actions` | repair once per cycle (`r == 0`), nothing while `h > 0`, restrict only if `ℓ == 0`; `allow_repair` / `allow_restrict` toggles |
| `L_p` | `config.asset_lengths_m[i]` | asset length (metres) |
| `c_p^ren`, `c_p^rep` | `config.c_ren[i]`, `config.c_rep[i]` | length-proportional: 50 000·L_i / 25 000·L_i × the instance's maintenance scale (`comments.maint_cost_scale`; 0.37 on the Barcelona bcn instances → 18 500 / 9 250 €/m) |
| `c_p^risk` | `config.risk_rate()[i]` | €/m/year per failure step, per asset (`risk_base_per_asset`, floored at `config.risk_base`; decision #15) |
| `ω` | `config.traffic_cost_factor` | daily expansion factor (peak-hour equivalents per day; 10 on the Exp-3 instances, decision #16) |
| `ν` | `config.vot` | €/vehicle-hour. Symbol clash: NOT `network.bpr_nu` (the BPR exponent: scalar 4.0, or a per-edge `(E,)` array on Barcelona) |
| `tt_base` | `env._c_travel_baseline` | baseline total travel time in **vehicle-minutes** (the /60 comes after subtraction). No longer the single home: `ExactTravel._baseline` holds a copy; `SurrogateTravel` encodes it implicitly (its labels are extra veh-h *relative to* it) |
| `T` | `config.T` | planning horizon in **epochs** (= instance `years` / dt; 160 = 80 yr on the bcn instances), NOT years. Evaluation episodes run `T + tail_epochs` |
| `T_tail` | instance JSON `T_tail` → `tail_epochs` | evaluation tail: **years** in the instance (default 1× `e_fail_mean`); `configs.py` converts via `int(T_tail / dt)` |
| `Δt` | `config.dt` | epoch length in years (0.5) |
| `γ` | `config.gamma` | **already the per-epoch factor** — `configs.py:173` sets `gamma = inst['gamma'] ** inst['dt']`; the annual value (e.g. 0.97) exists only in the instance JSON. All discounting uses `config.gamma ** t` with `t` = epoch index |

### Network / TAP

| Paper | Code | Notes |
|---|---|---|
| `r_ij`, `σ_ij` | `network.free_flow_tt`, `network.nominal_capacities` | BPR constants: `bpr_beta` = 0.15, `bpr_nu` = 4.0 (Sioux Falls/Anaheim) or a per-edge exponent array (Barcelona, recovered by `load_barcelona`) |
| one asset = one bidirectional link | `NetworkData.asset_edges` `(N, 2)` | both directed edges get the asset's capacity factor; `asset_indices = asset_edges[:, 0]` for flow lookups |
| equilibrium tolerance | `make_tap(backend=...)`: `'fast'` = FastTAP (Frank-Wolfe), `'algb'` = AlgBTAP (Algorithm B, exp5) | strict 1e-3 for evaluation; training 1e-2 via `set_rel_gap` |

### Multi-fidelity travel model (post-dates the old table)

| Paper | Code | Notes |
|---|---|---|
| `κ` | `travel_model.closure_config(state)` | `(N,)` uint8: 0 nominal / 1 restricted / 2 renovating. Derived per state — `EnvConfig` itself has no `kappa` field |
| `TTD(κ)` | `TravelCostModel.evh_from_config(κ)` | extra vehicle-hours vs baseline; € conversion `tcf · vot · evh · dt · 365` |
| F1 / F2 / F3 | `AdditiveTravel` / `SurrogateTravel` / `ExactTravel` | additive LUT / on-policy XGBoost / exact TAP, FW or Algorithm B (`env/travel_model.py`) |
| x/y/z labeling rule | `travel_surrogate.every_episodes` (x), `top_y` (y), `promote_after` (z) | demand-driven labeling schedule + promotion z-rule |
| — | `pairwise_ranking_accuracy` | the surrogate go/no-go metric |
| — | `LabelSink.exclude_phases=('evaluation',)` | invariant: evaluation never feeds the surrogate |

Full travel-model reference: `.claude/rules/env-internals.md`; design + campaign:
`docs/surrogate_tap_integration.md` §2, §8–§9.
