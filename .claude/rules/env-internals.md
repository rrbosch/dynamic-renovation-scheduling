---
paths:
  - "env/**"
---

# `env/` internals reference

Per-file API reference for the environment. See also `.claude/rules/mdp-cost-model.md` (dynamics
& cost) and `.claude/rules/randomness-and-crn.md` (noise/CRN).

## `env/degradation.py`

```python
def gamma_step(d, alpha0, beta, ell, dt, u, restrict_degrad_multiplier=0.5) -> np.ndarray:
    """Inverse-CDF Gamma increment from externally supplied uniforms u, shape (N,).
    alpha = (1 - (1-f)*ell) * alpha0;  delta = gammaincinv(alpha*dt, u) / beta."""

def wiener_step(h, mu_h, sigma_h, dt, eps) -> np.ndarray:
    """Wiener step from externally supplied standard normals eps, shape (N,).
    Only advances assets where h > 0. Returns updated h, shape (N,)."""
```

Noise is supplied by the caller, not drawn inside — see `.claude/rules/randomness-and-crn.md`.

## `env/mdp.py — State`

```python
@dataclass
class State:
    d:      np.ndarray  # (N,) condition
    h:      np.ndarray  # (N,) renovation progress
    ell:    np.ndarray  # (N,) load restriction
    r:      np.ndarray  # (N,) repair-used
    n_fail: np.ndarray  # (N,) consecutive failed steps

    def features(self) -> np.ndarray:
        return np.concatenate([self.d, self.h, self.ell, self.r, self.n_fail])
        # shape (5N,) — NOT (4N,)
```

## `env/mdp.py — EnvConfig`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `n_assets` | int | — | N |
| `T` | int | 120 | Planning horizon in **epochs** (120 = 60 yr at dt=0.5); eval episodes run `T + tail_epochs` |
| `dt` | float | 0.5 | Epoch length (years) |
| `gamma` | float | — | **Per-epoch** discount factor — `configs.py:163` sets it to `inst['gamma'] ** inst['dt']`; the annual value exists only in the instance JSON. Discounting = `gamma ** t`, t in epochs |
| `d_fail` | float | 1.0 | Failure threshold |
| `eta_ren` | float | 0.05 | Capacity factor during renovation |
| `eta_load` | float | 0.50 | Capacity factor under load restriction |
| `restrict_degrad_multiplier` | float | 0.5 | **Fraction of α⁰ retained** under restriction (`α = (1−(1−f)·ℓ)·α⁰`): 0.5=rate halved, 1.0=no effect, 0.0=fully stopped |
| `mu_h` | float\|array | — | Wiener drift (per asset or scalar) |
| `sigma_h` | float\|array | — | Wiener volatility |
| `delta_repair` | float | — | Condition improvement from repair |
| `alpha0` | `(N,)` | — | Baseline shape rates |
| `beta` | `(N,)` | — | Gamma rate parameters |
| `c_ren` | `(N,)` | — | Renovation costs (length-proportional) |
| `c_rep` | `(N,)` | — | Repair costs (length-proportional) |
| `asset_lengths_m` | `(N,)` | — | Physical length per asset (metres) |
| `vot` | float | 10.76 | Value of time (€/vehicle-hour) |
| `traffic_cost_factor` | float | 1.0 | Scales raw traffic cost |
| `risk_base` | float | 10_000 | €/m/year per failure step |
| `d_init` | `(N,)\|None` | None | Fixed initial conditions (or sample Uniform) |

**No `c_fail` field. No `kappa` field on `EnvConfig`** (the ternary closure config κ is
derived per-state by `travel_model.closure_config` — see below). **No traffic-flow coupling
in degradation.**

## `env/travel_model.py` — multi-fidelity TravelCostModel (surrogate roadmap step 1)

Everything is keyed on the **ternary closure config** `κ = closure_config(state)` (uint8,
0 nominal / 1 restricted / 2 renovating; renovation dominates) since every travel-cost
fidelity is a function of κ alone. Imports numpy only (no env.mdp/env.tap) — mdp imports it.

- `TravelCostModel` ABC: `cost_from_config(κ) -> €`, `cost_from_config_batch(K)`,
  `travel_cost(s_post)` / `travel_cost_batch(states)` derived; `save/load`.
- `ExactTravel` (F3): TAP path bit-identical to `InfraEnv.travel_cost` (multiplication
  order matters for bit-identity!); `evh_from_config(κ)` = the label quantity
  (extra vehicle-hours); `ExactTravel.from_env(env)` reuses the env baseline.
- `AdditiveTravel` (F1): the `compute_additive_travel_lut` marginals, ≡ legacy
  `env._additive_travel` mode.
- `SurrogateTravel` (F2): XGBoost on κ features; **on-policy**: append-only label store
  (κ→evh), `maybe_refit()` gated by min_labels + `max(refit_every, refit_growth·n_at_fit)`
  new labels (log-spaced refits, amortized-linear cost; `refit_growth` default 0.1),
  seeded; demand tracking
  (`most_requested_unlabeled`/`label_top_requested(y)` = x/y rule, `promote_after` = z rule).
  **Tracker is compact & bounded** (exp0_surr OOM post-mortem): ONE dict
  `κ.tobytes() → (count << 40 | order)`, κ decoded from the key; only UNLABELED configs
  tracked (labeled queries short-circuit before counting, labeling removes the entry);
  `max_tracked_requests` (default 200k, 0=unbounded) with deterministic top-half prune by
  (count desc, order asc) — ~28 MB bounded; tracker stays in checkpoints (bit-identical
  resume); legacy 3-dict checkpoints convert on load. Truth short-circuits (labeled κ →
  exact value; all-nominal → 0); `fallback=` serves pre-fit queries;
  `feature_set='onehot'|'engineered'`;
  **`target_transform='symlog'` (default) is critical** — raw evh is heavy-tailed and fits
  poorly (SF N=20: rank-acc 0.89→0.95, MAPE 79%→17% at 3k labels vs identity).
- `make_label_sink(surrogate, exclude_phases=('evaluation',))` → for
  `env.set_travel_label_sink` (report §4 rule 1: eval solves never become labels).
- `pairwise_ranking_accuracy(y_true, y_pred)` — the go/no-go metric.

`InfraEnv` hooks: `set_travel_model(model)` (all travel cost delegates; env.step skips its
own TAP solve), `set_travel_label_sink(sink)` (called `(κ, evh, phase)` on every exact env
solve), `env._phase` set by `begin_episode`; `immediate_cost(...)` /
`immediate_cost_components(...)` take an optional per-call `travel_model=` override
(rollout oracles), with `maint_risk_cost(state, action)` as the shared travel-free part.
Defaults (None) are bit-identical to the pre-travel-model env. `capacities_from_config`
must stay in sync with `InfraEnv._effective_capacities`. Tests: `tests/test_travel_model.py`.

**Step-2 consumption** (config block `training.travel_surrogate`, wired in
`experiments/configs.py`; tests `tests/test_travel_surrogate_integration.py`):
adp/dqn — `agent.search_travel_model` → batched surrogate travel in the action gens
(`generate(..., travel_model=)`), exact-commit; dcl — oracle `travel_model=` via
`make_oracle`, round-boundary `DemandLabelingSchedule.run_now()`; **rollouts are batched**:
with a travel model, `_single_rollout` runs the dynamics first and evaluates all steps' κ
in ONE `cost_from_config_batch` (bit-identical Q; 2.3× per oracle decision); ppo — Phase 0 on the
real env harvests labels, Phase-1 curriculum env carries the surrogate, per-episode x/y
schedule. Surrogate checkpointed with Trainer/DCLTrainer.
**Invariant (tested): ExactTravel as travel_model ≡ default path bit-identically.**

**Parallelism (n_workers > 1) supported** — VFA-style semantics: surrogate FROZEN within
a collection batch, updated between batches. `__getstate__` ships a worker snapshot
(exact solver stripped, counters reset, predict threads capped); workers rebind via
`attach_exact(ExactTravel.from_env(worker_env))` (+ sink for training episodes) and
return `collect_worker_delta()` (labels + demand counts); parents merge in episode order
(`merge_worker_delta`) → invariant across n_workers > 1; n_workers = 1 streams labels
live (fresher, not bit-identical to parallel). `LabelSink` is a picklable class.
`track_requests` / `pause_tracking`: eval queries never count as demand nor trigger
promotions (all eval paths pause tracking; eval workers discard state anyway).
Design & findings: `docs/surrogate_tap_integration.md` §8 steps 1–2.

## `env/network.py — NetworkData` (bidirectional-link assets)

**Each asset is one bidirectional link** = both directed edges of a physical road.

- `link_edges`: `(L, 2)` — the two directed-edge indices of every bidirectional link
  (Sioux Falls: `L = 38`). Built by `_pair_bidirectional_links` (pairs `(a,b)` with the
  first unpaired `(b,a)`).
- `asset_edges`: `(N, 2)` — the directed edges controlled by each asset. Renovation
  (`eta_ren`) / restriction (`eta_load`) scale the capacity of **all** of an asset's
  directed edges (`mdp._effective_capacities` loops the columns, assigning from nominal
  so any repeated index is safe).
- `asset_indices`: `(N,)` = `asset_edges[:, 0]` — the forward edge, kept for the
  per-asset flow lookups used by network-aware heuristics.
- `load_sioux_falls(n_assets, asset_links=None)`: `asset_links` is an optional explicit
  list of link indices (into `link_edges`) used as assets — overrides `n_assets`
  (`n_assets ≤ 38`). Read from the instance JSON's optional `asset_links` field by
  `configs.build_experiment`. The clairvoyant's travel LUTs (`agents/clairvoyant.py`)
  consume `asset_edges`, so its capacity configs match the env exactly.
