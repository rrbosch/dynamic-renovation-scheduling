---
paths:
  - "agents/**"
  - "training/**"
---

# `agents/` internals reference

Per-file API reference for agents/value functions. See also `.claude/rules/mdp-cost-model.md`
(ADP vs DQN, terminology, advantage baseline) and `.claude/rules/randomness-and-crn.md`
(rollout CRN). The implemented-vs-stub inventory is in `.claude/CLAUDE.md` §6.

## `agents/value_fn.py — NeuralValueFn`

Input dim = **5N** (not 4N). **Implemented** — torch MLP (`hidden_dims` default `(256, 256)`),
selected via `value_fn: "neural"`. File lives at `agents/fn/value_fn.py`. **Normalizes inputs and
targets** (z-scores features; standardizes the target, frozen on first `fit`, un-normalized on
`predict`). This is essential: ADP value targets are euro cost-to-go ~1e11, and an un-normalized MLP
collapses to a constant (→ do-nothing policy). XGBoost needs no such scaling (tree, scale-invariant).
The same return/input normalization was applied to the PPO critic and the policy networks
(`agents/ppo.py`, `agents/fn/policy.py`, `build_policy_input`).

## Round-3 value/policy machinery (2026-07-28)

- **`DecomposedValueFn`** (`agents/fn/value_fn.py`, `value_fn: 'decomposed'`, ADP-only):
  V'(s) = V'_mr(s) + V'_tv(s), two XGBoost heads fit on component targets. The trainer's
  backward pass assigns `Transition.cost_travel` / `mc_return_travel` alongside the totals
  (n-step bootstraps each head off its OWN predictions via `predict_components`);
  `ADPAgent.update` routes on `is_decomposed` → `fit_components(states, y_mr, y_tv)`.
  Epoch baseline / symlog / augmenter delegate per head; `heuristic_state` baseline is
  rejected (b_h is fit on TOTAL returns). Metrics prefixed `mr_*`/`tv_*`. Old pickled
  buffers lack the new Transition fields — always read via `getattr(t, 'cost_travel', 0.0)`.
- **`QMCAgent`** (`agents/dqn.py`, agent_type `'qmc'`): MC fitted-Q on
  [5N(+t) state ⊕ 4N per-asset action one-hot], target = full `mc_return` (cost INCLUDED).
  Steepest-descent single-flip search scored by Q directly — NO env cost/TAP/surrogate
  calls (the immediate cost lives inside Q). `value_fn = self` shim satisfies the Trainer
  (`prefers_full_dataset`/`last_fit_metrics`/`_model`); `n_step` fixed 0; `bootstrap`
  truncation unsupported (`predict` raises). Supports `init_action: 'policy'` (warmstart
  seed attach in build_experiment) and `value_target_transform: symlog`.
- **`value_target_transform`** (`agent.extra`, adp/dqn/qmc): symlog on the value target,
  applied AFTER the baseline subtraction, inverted inside predict BEFORE the baseline is
  re-added. Now PERSISTED in every VF's save payload (missing key ⇒ 'identity').
- **`RankingValueFn`** composition: the isotonic calibrator maps score → the (baseline-
  subtracted, transformed) y that `fit` saw, so predict inverts the transform and adds
  the baseline back — baseline/transform REQUIRE `calibrate=True` (guards raise).
- **DQN**: `update` now fits via `fit_targets` on pre-decision states (bit-identical with
  baseline off + identity transform). Use `truncation_mode: 'none'` — `done` stays True
  for every tail step, so `horizon_rollout` would zero the TD bootstrap over the tail.
- **DCL CPI + label-buffer knobs**: `DCLAgent(cpi_alpha, cpi_seed)` mixes new/prev policy
  per decision (coin = `keyed_philox("cpi", seed, t, state)`; coin ≥ α ⇒ PREVIOUS policy =
  `prev_est` or base heuristic; trainer calls `decomposition.snapshot_prev()` before each
  refit when α > 0; `.prev` persisted). `DCLConfig.label_buffer_policy`
  ('fifo'|'reservoir'|'balanced') + `buffer_recency_decay` (state weight decay^age;
  weighted fit via `fit(..., state_weights=)` → xgboost sample_weight / weighted CE,
  class×row weights renormalized to Σw = n). Fresh-only OOS metrics unchanged.

## Round-4 machinery (2026-07-31)

- **`agent_type: 'pretrained'`** (configs.py): frozen policy wrapper — rebuilds the agent
  from another config's `agent` block on THIS env, then `load(extra['load_path'])`.
  Used as DCL `heuristic_policy` (round-0 base), MC-rollout `rollout_policy`, or eval
  subject. `PPOAgent.load` added (actor/critic state dicts + ret-norm stats; architecture
  must match — guaranteed by rebuilding from the source config). Artifacts staged under
  `pretrained/<name>/` — must be synced to Snellius for the round-4 arms.
- **DQN n-step TD** (`agent.extra.td_n`, default 1): collection-time annotations
  `Transition.tdn_cost/tdn_disc/tdn_state` assigned by `trainer._assign_nstep_td`
  (all three collection paths, gated on `agent.td_n > 1`) — the buffer is sampled
  unordered, so successor chains cannot be rebuilt at update time. `tdn_disc = γ^K`
  (0 at terminal, tdn_state None). n=1 ≡ TD(0) exactly; rows from pre-td_n pickles fall
  back to TD(0) via hasattr. DQN also takes `init_action: 'policy'` now (warmstart attach
  extended to all ValueBasedAgents).
- **`training.resume_from`** (run.py): config-driven continuation — explicit checkpoint
  dir, bypasses the config-hash match AND the 'complete' flag. Checked AFTER incomplete
  auto-detect, so an interrupted continuation prefers its own (new-hash) checkpoints.
  Continuation configs keep the ORIGINAL run_name (same run dir, continuous snapshots)
  with a raised time_budget (total, incl. already-elapsed).
- **`buffer_strategy: 'lowest_error_lazy'`**: batched eviction (overshoot by
  knockout_fraction·capacity, then one argpartition pass dropping the lowest-error batch).
  Same retention preference as 'lowest_error' (inf-error rows never dropped) at ~1/(frac·cap)
  the eviction cost. Separate name — 'lowest_error' semantics unchanged (reproducibility).
- **Weak b_h**: `agent.extra.hbase_xgb` (dict) → `ValueFn.set_state_baseline_params` —
  overrides the b_h XGB params (round-4 arm: depth 3 / 100 trees).
- **`DCLConfig.decay_only_when_full`**: apply buffer recency weights only once the label
  buffer is at capacity (pair with a capacity that actually fills, e.g. 1500).
- **QMC trust region** = `max_sweeps: 1` (each sweep commits ONE flip off the seed action,
  so max_sweeps IS the flip budget; no new code).

## Round-5 machinery (2026-08-03; plan §9f, dispatch §9g of the surrogate report)

- **Monotone XGB V'** (`agent.extra.monotone_vf`, xgboost only): native
  `monotone_constraints` — +1 on the d and n_fail blocks, 0 on h/ell/r/t/augmenter
  columns. Layout inferred at `fit_targets` (which records `_n_assets`); a bare
  `fit(X, y)` call with monotone on raises. Symlog composes (monotone transform);
  epoch baseline composes (constant in d); `heuristic_state` would break it.
- **Warm-refit XGB** (`agent.extra.vf_warm_refit: {trees_per_refit, max_trees}`):
  continues boosting onto the incumbent booster (`xgb_model=`), slices the OLDEST
  rounds first when over cap (`booster[overflow:]`) — the new rounds then fit the
  sliced model's residuals on current data, so head-drop damage is repaired inside
  the same `fit()`. Early stopping disabled in warm mode (deterministic sizes).
- **`SeparableValueFn`** (`value_fn: 'separable'`): per-asset additive ridge basis
  (10 d-bins, h, h>0, ell, r, 7 n_fail bins — per-asset coefficients) + global
  concurrency coupling (n_closed, n_closed², n_restricted, n_failed, t, t²).
  Closed-form normal-equations fit; `_feats` override = the basis, so baselines/
  symlog compose. Powell 2011 / Godfrey & Powell 2002 cited in the docstring.
- **`GNNValueFn`** (`value_fn: 'gnn'`, `agents/fn/gnn_value_fn.py`): manual dense
  GAT (no torch_geometric) over the bidirectional-link graph — nodes = ALL 38
  links (assets + context), adjacency = shared endpoints, features = 5 dynamic +
  t + [cap, fftt, is_asset]. Sum-pool asset embeddings ⊕ mean-pool all → head.
  Needs env at build (`_build_value_fn(name, finite_horizon, env, extra)`).
  Rejects flat feature augmenters and the heuristic_state baseline.
- **Gated VFA promotion** (`training.gated_updates` + `gate_episodes`,
  `Trainer._gated_update`): acting VF = last promoted; each update fits a
  candidate, promoted iff it beats the incumbent's CACHED score on the
  paired-CRN "gate" phase block (one gate eval per update). Rejection restores
  the incumbent object; the knockout backstop fits-then-restores (errors only).
  Unsupported for qmc (`value_fn is agent`). `_run_eval_episode` takes an
  optional 8th phase arg (default "evaluation").
- **`ExItTrainer`** (`agent_type: 'exit'`, `training/exit_trainer.py`): expert
  iteration — seqroll expert (short-horizon adaptive rollouts) around the CURRENT
  PPO actor → unbounded DAgger label aggregate → `PPOAgent.bc_fit` (actor-only
  CE on (s, a*), no critic/RolloutBuffer) → gate promote-iff-better. The built
  `agent` IS the pretrained PPOAgent (`extra.ppo = {config, load_path}`), so
  snapshots/evaluate_checkpoints work unchanged. Checkpoint carries the DAgger
  aggregate (`dagger.pkl`) + incumbent gate score; phases: "exit_collect"
  (labeling), "gate", "rollout" (inside the expert), "evaluation".
- **True DAgger for DCL** = config-only: `label_buffer_capacity: 1e9` +
  `label_buffer_policy: 'fifo'` (never evicts ⇒ every round refits on all rounds'
  labels). Canonical DCL (capacity 0) fits ONLY fresh labels each round — the
  round-4 degradation mechanism.
- **Lasso-thinned VFA** (`agent.extra.vf_thinning: {tolerance, val_split,
  selection, grouped, max_rows}`, xgboost only; local `lasso_thinning` library
  from the sibling `Lasso_ensemble_thinning/` project — must be pip-installed):
  after every fit, `_maybe_thin` runs the exact non-negative LARS path on the
  per-tree matrix (row-subsampled to `max_rows`, whole episodes when grouped)
  and, if the no-loss certificate holds, serves predict from the COMPILED
  pruned booster (`to_model()`; stale `best_iteration` attr stripped — early-
  stopped pools otherwise break sklearn's iteration_range slicing). Certificate
  failure ⇒ full pool serves (`on_failure='full'`). The POOL stays `_model`
  (warm continuations boost on full-pool residuals). Groups = episode ids:
  `Transition.episode` (training = global ep idx, warmstart = -1_000_000 - i,
  old pickles -1 via getattr) → `ValueFn.set_fit_groups` in ADP/DQN `update`;
  < 5 distinct groups ⇒ ungrouped fallback. Positive weights preserve
  monotone_vf. Metrics: `thin_kept/pool/constraint_met/deployed_trees/grouped`.
  Composes with warm refit = the library's RL winner recipe (boost-on +
  grouped certificate). Refs in the docstring: Friedman & Popescu 2003 (ISLE),
  Efron et al. 2004 (LARS), Meinshausen 2007 (relaxed lasso).
