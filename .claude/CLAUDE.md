# CLAUDE.md — RL Infrastructure Maintenance Scheduling

Authoritative design-decisions and context file for Claude sessions. Deep, subsystem-specific
reference lives in `.claude/rules/` (path-scoped — those files load automatically when you open
matching files; see the index at the bottom). Section numbers below are stable and referenced
from code/docs (e.g. "CLAUDE.md §2", "§8"). The root `CLAUDE.md` is a thin pointer holding only
the doc map and the canonical paper↔code notation table (corrected 2026-08-06).

## 0. Usage Intent

This is scientific code written for a research paper. The following principles govern how it is used:

- **Laptop-first, Snellius-ready.** Development and preliminary experiments run on a personal laptop. Once code is stable, production runs move to Snellius (Dutch national supercomputer). Entry points such as `experiments/run.py` must remain fully CLI-driven with argument support (e.g. `python run.py configs/foo.json`) so they can be submitted as batch jobs.
- **Reproducibility first.** Every experiment is seeded and fully deterministic given the seed. Instance files, config JSONs, and checkpoints together must be sufficient to reproduce any result.
- **Interruptible / resumable.** Experiments can be stopped at any time and resumed from the latest checkpoint. Checkpoint save/load logic must remain robust.
- **Speed matters in hot paths.** Training and evaluation loops run for many episodes; unnecessary overhead compounds quickly. Prioritise vectorised numpy operations, avoid Python-level per-step loops, and prefer compiled/numba paths where they already exist. Do not add slowdowns to code that runs inside the training or evaluation loop.
- **Scientific insight.** The primary output is not software — it is results for a paper. Changes should support clean comparisons, stable logging, and interpretable outputs rather than engineering convenience for its own sake.
- **Grounded in the literature.** Where possible, algorithmic choices should be grounded in published scientific work. When implementing a method, look up related papers first and, when relevant, cite them (author, year, title, venue) in the Python module/class docstring — so the paper's related-work section can be written from the code, and reviewers can trace each component to its lineage. Existing examples: adaptive rollout budgeting (`docs/adaptive_rollout_literature.md`), the traffic surrogate (arXiv:2506.05933).

---

## 1. Project Overview

Schedule maintenance (renovate / repair / restrict / do nothing) for a portfolio of N infrastructure assets (road edges) over a finite planning horizon of T half-year epochs. Decisions affect traffic flows across the whole network. Goal: minimise expected discounted cost.

Paper: **"Reinforcement Learning for Dynamic Infrastructure Renovation Scheduling"**
(Bosch, Rogetzer, van Heeswijk, Mes — University of Twente).

---

## 2. MDP Formulation

### State (5 variables, shape `(5N,)`)

```
S_t = (d, h, ell, r, n_fail)
```

| Variable | Shape | Description |
|----------|-------|-------------|
| `d` | `(N,)` | Condition in [0,1]. 0=pristine, 1=critical failure. Monotone increasing. |
| `h` | `(N,)` | Remaining renovation work. >0 = under renovation; reset to 0 on completion. |
| `ell` | `(N,)` | Load restriction indicator (bool-like float). |
| `r` | `(N,)` | Repair-used indicator (bool-like float). At most one repair per renovation cycle. |
| `n_fail` | `(N,)` | Consecutive failed steps (n_fail[i] increments each epoch d[i] >= d_fail). |

`state.features()` returns flat `np.concatenate([d, h, ell, r, n_fail])`, shape `(5N,)`.

### Actions

`{0=none, 1=repair, 2=renovate, 3=restrict}` — joint action shape `(N,)`.

### Dynamics & cost

Degradation (Gamma process, or the Markov escalating-hazard chain of the `_mk` instances — the paper's main case), renovation duration (Wiener drift + volatility; deterministic when σ_h = 0, as in exp5), and the full cost function
`C(S_t, A_t) = C_maint + C_travel + C_risk` (with the escalating `C_risk`) are specified in
`.claude/rules/mdp-cost-model.md`. Summary: cost = maintenance + extra-travel (VOT, annualized)
+ escalating failure risk; the objective minimises the expected discounted total.

### Objective

```
π* = argmin_π  E[ Σ_{t=0}^{T-1} γ^t · C(S_t, π(S_t)) ]
```

### Truncation modes (`TrainingConfig.truncation_mode`)

| Mode | Simulates | Trains on | Terminal G |
|------|-----------|-----------|------------|
| `"none"` | T epochs only | all T transitions | `G = 0` at t=T |
| `"horizon_rollout"` | T + tail_epochs | all T + tail_epochs transitions | `G = 0` at end |
| `"bootstrap"` | T epochs only | all T transitions | `G = V(s_T)` where s_T is treated as t=0 (stationary VFA) |

> **Truncation details** (T_tail sourcing, evaluation-tail mechanics), **terminology** (warmstart,
> advantage_baseline, init_action), design rationale (§3), notation (§7), and the detailed
> degradation/renovation/cost formulas all live in `.claude/rules/mdp-cost-model.md`.

---

## 3. Design Decisions

→ Moved to `.claude/rules/mdp-cost-model.md`: why escalating risk (C_risk) over a flat penalty,
length-proportional costs, the 5-variable state, the `ADPAgent` vs `DQNAgent` bootstrapping
split, and the `ValueFn` vs `PolicyNetwork` feature-space difference.

---

## 4. Project Structure

```
project/
├── env/
│   ├── network.py          NetworkData, load_network, load_sioux_falls, load_anaheim, load_barcelona,
│   │                       load_amsterdam (stub)
│   ├── degradation.py      gamma_step, wiener_step, markov_degrade_step, markov hazard table
│   ├── tap.py              TAPSolver protocol, FastTAP (numba), NullTAP, make_tap
│   ├── tap_algb.py         AlgBTAP (Algorithm B, warm-started bushes; exp5 backend 'algb')
│   ├── zone_pairs.py       zone-splitting asset-pair test
│   ├── surrogate.py        SurrogateTAP (legacy flow-predicting stub)
│   ├── travel_model.py     TravelCostModel ABC, ExactTravel (F3), AdditiveTravel (F1),
│   │                       SurrogateTravel (F2, on-policy), closure_config, make_label_sink
│   └── mdp.py              State, EnvConfig, InfraEnv (set_travel_model / set_travel_label_sink)
├── agents/
│   ├── base.py             Agent ABC
│   ├── heuristics.py       ReactiveAgent, PacedAgent, PerAssetReactiveAgent, LeadTimeAgent,
│   │                       NetConcurrencyAgent, HoldingAgent, ValueDensityAgent, WorstFirstAgent
│   ├── dqn.py              ADPAgent, DQNAgent, QMCAgent (state-action MC fitted-Q)
│   ├── value_fn.py         ValueFn ABC, XGBoostValueFn, NeuralValueFn, DecomposedValueFn
│   ├── action_gen.py       LocalSearchGenerator, SequentialGenerator, PortfolioGenerator,
│   │                       BDQGenerator (stub)
│   ├── fn/gnn_value_fn.py  GNNValueFn (GAT over the link graph)
│   ├── ranking.py          RankingValueFn
│   ├── actor_critic.py     PolicyNetwork, ActorCriticAgent
│   ├── rollout.py          MonteCarloRolloutAgent
│   ├── clairvoyant.py      ClairvoyantAgent (perfect-information solution, DP/BCD; secondary reference)
│   ├── ga/                 PLBE-GA (mode 'saa' planner / 'clairvoyant' = the perfect-information floor of record)
│   ├── ppo.py              PPOAgent (flat / per_asset / ar actors, symlog, anchor KL)
│   └── marl.py             CTDEAgent (stub)
├── training/
│   ├── buffer.py           Transition, ReplayBuffer
│   ├── trainer.py          TrainingConfig, Trainer (incl. gated VFA promotion)
│   ├── exit_trainer.py     ExItConfig, ExItTrainer (expert iteration on the PPO actor)
│   ├── ppo_trainer.py      PPOConfig, PPOTrainer (HT/PT/TS/CV/T curriculum ladder)
│   └── goexplore.py        surprise-prioritised Go-Explore restarts
├── experiments/
│   ├── configs.py          AgentConfig, ExperimentConfig, build_experiment
│   ├── generate_instance.py  Generate per-asset parameters JSON
│   ├── run.py              CLI entry point
│   ├── evaluate_checkpoints.py  posthoc_eval (validation selection, decision #14)
│   ├── process_results.py  standardized results processor (--policy selected)
│   ├── instance_audit.py   instance acceptance audit (C1-C7)
│   ├── select_best_heuristic.py  per-instance best tuned heuristic (validation-selected)
│   └── make_paper_tables.py  manuscript tables from instances/configs
│   └── sweep.py            Parallel sweep over configs
├── instances/              Generated instance JSON files
├── utils/
│   ├── logging.py          RunLogger
│   └── metrics.py          discounted_cost, per_asset_stats
└── vis/                    Visualization tools
```

---

## 5. Key File Reference

Per-file API reference is split into path-scoped rules (they load when you open matching files):

- **`env/` internals** — `.claude/rules/env-internals.md` (`degradation.py` signatures, `mdp.py` `State`, `EnvConfig` table)
- **RNG / noise / CRN** — `.claude/rules/randomness-and-crn.md` (stateless phase-keyed noise, `begin_episode`, evaluation + rollout CRN)
- **`agents/` internals** — `.claude/rules/agents-internals.md` (`NeuralValueFn` input/target normalization)
- **`experiments/` + instances** — `.claude/rules/experiments-and-instances.md` (`generate_instance.py`, instance JSON schema, `configs.py` `input_dim`)

---

## 6. Current Status

### Implemented and working
- `env/network.py`: Sioux Falls, Anaheim and Barcelona networks (`load_network` dispatch; Barcelona with per-link BPR exponents)
- `env/degradation.py`: `gamma_step`, `wiener_step`
- `env/tap.py`: `FastTAP` (numba FW), `NullTAP`, `make_tap`; `env/tap_algb.py`: `AlgBTAP` (Algorithm B)
- `env/mdp.py`: Full MDP with 5-variable state, escalating risk cost, VOT travel cost
- `env/travel_model.py`: multi-fidelity `TravelCostModel` (F1 additive / F2 on-policy XGBoost
  surrogate with symlog target, label store, demand-driven labeling / F3 exact), plugged via
  `env.set_travel_model` + `set_travel_label_sink` — surrogate roadmap step 1
  (`docs/surrogate_tap_integration.md` §8); details in `.claude/rules/env-internals.md`
- `agents/heuristics.py`: `ReactiveAgent`, `PacedAgent`, `PerAssetReactiveAgent`, and (network-aware
  / lifetime-aware baselines) `LeadTimeAgent`, `NetConcurrencyAgent`, `HoldingAgent`,
  `ValueDensityAgent`, `WorstFirstAgent`. All tunable via `agent_type: optuna_heuristic`
  (`heuristic_type`); any can be an ADP warmstart or MC-rollout base (see `_build_agent`).
- `agents/value_fn.py`: `XGBoostValueFn`, `NeuralValueFn` (input/target normalized),
  `DecomposedValueFn` (two-head V'_mr + V'_travel on component targets; ADP-only,
  `value_fn: 'decomposed'`). Optional symlog `value_target_transform` on all VFs
  (composes with the advantage baseline; persisted in checkpoints).
- `agents/action_gen.py`: `LocalSearchGenerator` (steepest-descent, **batched** —
  one `value_fn.predict` per sweep, not per candidate; ~5.5x faster for XGBoost),
  `SequentialGenerator`, `PortfolioGenerator` (`action_gen: 'portfolio'`, adp/dqn —
  learned heuristic selection: each member of `agent.extra.portfolio` ({agent_type,
  extra} specs) proposes its joint action per decision epoch, do-nothing added by
  default (`portfolio_include_do_nothing`), infeasible per-asset entries sanitized
  to 0; commits argmin Q = C + V' — so the ordinary ADP/DQN value updates learn
  *which heuristic to follow in which state*. Logs `portfolio_choice` in
  step_metrics; members built via `_build_portfolio_gen` in configs.py, any
  _build_agent type incl. 'pretrained' works)
- `agents/dqn.py`: `ADPAgent` (routes component targets to `DecomposedValueFn`),
  `DQNAgent` (TD(0), fits via `fit_targets` so baseline/transform compose;
  `truncation_mode: 'none'` in configs — `done` stays True in the tail so
  horizon_rollout would zero the TD bootstrap there), `QMCAgent` (agent_type
  `'qmc'`: MC fitted-Q on [5N(+t) state ⊕ 4N action one-hot]; steepest-descent
  flip search scored by Q with NO env cost/TAP calls; `value_fn = self` Trainer shim)
- `agents/actor_critic.py`: `PolicyNetwork`, `ActorCriticAgent`; `agents/ppo.py`: PPO (normalized)
- `agents/ranking.py`: `RankingValueFn` (LambdaRank + isotonic calibration back to euros;
  predict inverts the target transform and re-adds the advantage baseline, so it composes
  in Q = C + V' — both require `calibrate=True`)
- `agents/rollout.py`: `MonteCarloRolloutAgent` (fixed/adaptive Wilcoxon budgeting)
- `agents/clairvoyant.py`: `ClairvoyantAgent` — perfect-information (wait-and-see) solution (a heuristic upper bound on the perfect-information optimum; the paper calls the floor of record, the PLBE-GA clairvoyant in `agents/ga`, an empirical floor, never a lower bound — decision #13).
  Replays each eval seed's exact future via `keyed_philox` and solves the deterministic plan with an
  exact per-asset 4-action DP (`perasset_dp`, grid + renovation macro) coordinated by **block-coordinate
  descent** through the exact TAP travel lookup. Reports an optimality gap per seed (`UB` vs `LB0` =
  travel-free decomposition, optionally `LB-cache`). Non-learning; `Trainer.train()` no-ops and
  `evaluate()` pre-solves per seed via the new `Agent.on_episode_start` hook. (SDP/non-anticipative
  counterpart deferred — see EXPERIMENTS.md W5.)
- Round-5 machinery (2026-08-03, `.claude/rules/agents-internals.md` for details):
  monotone-constrained XGB V' (`extra.monotone_vf`), warm-start boosting with tree
  forgetting (`extra.vf_warm_refit`), `SeparableValueFn` (`value_fn: 'separable'`),
  `GNNValueFn` (`value_fn: 'gnn'`), gated VFA promotion (`training.gated_updates`),
  `ExItTrainer` (`agent_type: 'exit'` — expert iteration on the PPO actor), true
  DAgger for DCL via unbounded fifo label buffer, lasso-thinned VFA deployment
  (`extra.vf_thinning` — local `lasso_thinning` library, compiled pruned booster
  serves predict, episode-grouped no-loss certificate). Arms 66–81 in the registry.
- `training/buffer.py`: FIFO, lowest-error, stochastic knockout
- `training/trainer.py`: Full training loop; `none`/`bootstrap`/`horizon_rollout` truncation (tail
  simulated in training for `horizon_rollout`); time-based periodic eval (`eval_interval_seconds`)
- `experiments/configs.py`: Full wiring via `build_experiment`
- `experiments/generate_instance.py`: Length-based parameter generation

### Stubs (raise NotImplementedError)
- `CTDEAgent` (`agents/marl.py`)
- `BDQGenerator` (`agents/action_gen.py`)
- `SurrogateTAP.load_pretrained` (`env/surrogate.py`)
- `load_amsterdam` (`env/network.py`)

---

## 7. Notation Mapping (paper → code)

→ Canonical table in the root `CLAUDE.md` (corrected + extended 2026-08-06: `config.gamma` is
per-epoch, `config.T` is in epochs, `f_degrad` = fraction of α⁰ retained, `B_travel` in
vehicle-minutes and multi-homed, plus network/TAP and multi-fidelity travel-model symbols).

---

## 8. Key Design Principles

- **No global random state; environment randomness is stateless and phase-keyed.** There is no mutable `env.rng`. All env noise derives from `env.noise.keyed_philox("phase", seed, episode_idx, ...)` (blake2b→Philox); callers arm each episode with `env.begin_episode(phase, episode_idx, base_seed=None)`. Distinct `phase` tags ("training"/"evaluation"/"warmstart"/"optuna_trial"/"rollout") give structurally independent streams; evaluation omits agent identity from the key → **shared CRN across agents** (paired comparison). Runs are a pure function of `(config.seed, phase, episode_idx)` — reproducible, resume-safe, parallelism-invariant; no env RNG is checkpointed. Other RNGs (warmstart action-flip, action_gen permutation, model fitting) still pass an explicit `np.random.Generator`. (Mechanics: `.claude/rules/randomness-and-crn.md`.)
- **`ADPAgent` vs `DQNAgent` (separate classes, no `bootstrap_mode` param).** `ADPAgent`: target = `mc_return - cost`; V' trained on post-decision features. `DQNAgent`: target = `cost + γ·V(s_next; θ_prev)` — natural for standard DQN/MARL. Both `post_state` and `next_state` are stored in every `Transition`.
- **TAP as swappable callable.** `InfraEnv` takes `tap_fn: TAPSolver`. Config selects `'fast'` (default), `'algb'` (Algorithm B) or `'null'`. `make_tap` raises `ValueError` for any other backend string.
- **Action generators rank by `Q(s,a) = c_maint + c_risk + c_travel + V'(s_post)`.** All three cost components that are deterministic given (s,a) are computed explicitly. `env.travel_cost(s_post)` calls TAP during search — this is intentional. `env.step()` also calls TAP once for the committed action.
- **Feasibility is checked strictly.** `env.assert_feasible()` raises `ValueError` on infeasible actions (unlike the spec which said silent masking — code validates).
- **Action generators must pre-check feasibility before calling `post_decision_state()`.** Compute `feas = env.feasible_actions(state)` once and check `feas[i, a]` before evaluating each candidate. Pass `check=False` to `post_decision_state()` to skip the redundant internal `assert_feasible()` call. External / novel agents that skip pre-checking should use the default `check=True`.
- **Vectorize over assets.** Degradation and renovation updates are one numpy call each.
- **TAP caches are bounded.** `FastTAP` uses `_BoundedCache(maxsize=10_000)` (LRU eviction). `AlgBTAP` has no memo cache: it warm-starts its bushes, so a repeated closure state is re-solved within tolerance, not bit-identically.
- **Multi-core parallelization via `n_workers`.** Single config parameter in `TrainingConfig` (JSON: `training.n_workers`, default 1). Rules: (1) evaluation always parallelizes episodes across workers; (2) value-based training parallelizes episode collection between VFA updates; (3) `MonteCarloRolloutAgent` parallelizes the N rollouts per Q estimation call using a persistent pool; (4) only ONE layer of parallelism active at a time (no nesting); (5) uses `multiprocessing.get_context('spawn')` on Windows; (6) each worker reconstructs its own `InfraEnv` + TAP from `(network, tap_backend, env_config, seed)` to avoid pickling numba/TAP objects; (7) `n_workers=1` produces identical results to pre-parallelization code.

---

## Reference rules (`.claude/rules/`)

Path-scoped rule files that load automatically when you open matching files:

| Rule | Loads when working in | Covers |
|------|-----------------------|--------|
| `mdp-cost-model.md` | env, training, agents, experiments, configs | degradation/renovation/cost formulas, terminology, design rationale (§3) — notation (§7) lives in the root `CLAUDE.md` |
| `randomness-and-crn.md` | env, agents, training | stateless phase-keyed RNG, `begin_episode`/`keyed_philox`, evaluation + rollout CRN |
| `env-internals.md` | env | `degradation.py` signatures, `State`, `EnvConfig` table |
| `agents-internals.md` | agents, training | `NeuralValueFn` input/target normalization |
| `experiments-and-instances.md` | experiments, configs, instances | `generate_instance.py` params, instance JSON schema, `configs.py` `input_dim` |
