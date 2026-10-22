# Adaptive GA planner with Progressive Lower Bound Evaluation (`agents/ga/`)

> **Third mode, 2026-09-15:** `GAConfig.mode='analytical'` — the same receding-horizon
> planner with an *analytic* expected-cost fitness (belief propagation over the hidden
> condition, deterministic closure trajectory under deterministic renovation durations)
> replacing the SAA scenario average. Built for the static-vs-dynamic synthesis paper;
> design and derivation in [ANALYTICAL_DESIGN.md](ANALYTICAL_DESIGN.md). SAA stays as its
> validation arm.

> **Revision 2026-09-08 (user-directed; supersedes the parts of this document it
> contradicts):**
> 1. **Two modes, one search core** — `GAConfig.mode`: `'saa'` = the receding-horizon
>    SAA planner described here; `'clairvoyant'` = perfect-information solver (the
>    episode's exact noise is replayed via `ReplayBank`, a single solve at t = 0 with
>    the whole `total_budget_s`, exact `simulate_intended`, replayed by `act`;
>    metrics `clairvoyant_cost / lb / gap`). Rationale: CLAIRVOYANT_DESIGN.md.
> 2. **Estimator = the paper's XGBoost quantile surrogate, pinball α = 0.2**
>    (`surrogate.py`): trained on the exact pattern cache, first fit at
>    `surrogate_min_train` cached patterns, refit every `surrogate_retrain_interval`
>    exact solves, 10 % holdout with early stopping, predictions clamped at the
>    all-nominal baseline (0); before the first fit unseen patterns are bounded by 0.
>    The F1-additive / subset-max bounds of §2.3 are **removed** (on Anaheim, F1 is
>    unbiased rather than optimistic — CLAIRVOYANT_DESIGN.md appendix). The F1 LUT
>    survives only as the per-asset travel *attribution* for operator site biasing.
> 3. **Elimination pruning only** (§2.3 as written); the paper's lazy-evaluation
>    avenue is not implemented.
> 4. **Seeds = random-permutation constructive build** (`seed.py`,
>    `n_constructive_seeds`): assets are placed in a random order; each is solved by
>    its per-asset DP (analytical mode: `analytical_dp.AnalyticalProposer`) against the
>    already-placed assets' fixed plans — their closure patterns priced from the cache
>    where solved, else by `seed_lookup`: `'gated'` (default, D25 §5, 2026-10-18) = PLBE's
>    F2 pricing surrogate (median-quantile twin of the pruning surrogate) once its rolling
>    out-of-sample MAPE over a full 200-solve window is below `surrogate_gate_mape`, exact
>    TAP solves until then; `'exact'`; `'f1'` (additive, congestion-blind). Not-yet-placed
>    assets are treated as non-existent. Two guards keep the gate honest while the pricer is
>    deployed (`patterns.PatternCostCache.price`): every `surrogate_audit_every`-th priced
>    pattern is solved exactly instead (so the MAPE keeps measuring the deployed model —
>    without it the gate opened at ~700 solves during seed 1 on gamma_cv30 and never saw
>    another exact solve: seeds 22.7 B vs 6.3 B with exact pricing), and patterns denser
>    than any training pattern are solved exactly (support guard). History: in the ana20_mk
>    check an early pruning surrogate (200 patterns) mispriced single closures ~100x and
>    every seed collapsed to a do-nothing plan — hence the gate rather than a bare surrogate.
>    SAA mode plans the seeds on the certainty-equivalent path (`CENoiseBank`),
>    clairvoyant mode on the replayed noise. The former `seed_dp` CE-DP-under-F1 seed
>    (§2.4) is gone.
> 5. **Markov dynamics** are simulated natively (`scenarios.Dynamics`, `simulate.py`:
>    uniform/escalating hazard, deterministic-drift or geometric renovation), so both
>    modes run on the Exp-3 twins; `stall_generations` adds a convergence stop.
> 6. **Search TAP accuracy** (`search_tap_rel_gap`, default 1e-2 = the paper's loose
>    1 % gap): every solve inside a round (cache, seeds, settlement) runs at the
>    relaxed gap; the env's strict gap is restored on exit, so the harness's own
>    steps, the clairvoyant's final `simulate_intended` and the bounds stay exact.
>    Measured need: strict solves on the disrupted ana20_mk network cost ~1 s each.

Design worked out 2026-08-10 from the idea note (§1) + the PLBE paper (Bosch, Rogetzer,
van Heeswijk & Mes, *Progressive Lower Bound Evaluation for Urban Road Renovation
Scheduling*, minor revision at CACAIE; arXiv:2602.15554). That paper's §6 names exactly
this extension as future work: *"the static scheduling framework presented here could be
extended to dynamic settings that incorporate new information about infrastructure
degradation as it becomes available, potentially formulated as a Markov Decision
Process."* This module is that extension, built as a **non-anticipative online planning
baseline** for the sf20 benchmark: sample-average approximation (SAA) over sampled
scenario futures, optimized by a seeded, adaptive genetic algorithm, re-optimized
receding-horizon style after every realized transition. In OR terms it is an
open-loop feedback control (OLFC) policy whose inner optimizer is a GA with
surrogate-bounded progressive evaluation.

The original idea note, verbatim (2026-08):

> Divide budget up into initial optimization and reoptimization. Allocate a larger
> portion of time (50%?) for init opt, then the remainder for re-opt with time
> proportional to the length of the remaining horizon.
> Optimize for a set of n generated rollouts. Then, after the whole plan is made,
> step 1, see realized results, and reoptimize. W.r.t the size of n, you can use a
> static nr or start small (n=10) and increase over time towards a large nr (n=200).
> Initial opt needs to adapt PLBE; do one gene per asset per timestep. Start with
> naive/additive traffic and make plan per asset, ignoring network effects. Start GA
> with that as starting individual. Mutations can be changing the times of non-zero
> actions, adding nz actions, swapping nz actions. Maybe you can influence which
> actions are mutated by deconstructing costs into marginal contributions.
> population sizes can be small considering you start from the same individual at
> gen=0. Crossovers can be ...?

Terminology guard: in this codebase "rollout" already names the MC-rollout agents, and
in the PLBE paper "scenario" names a per-period closure set. Here:

| term | meaning here |
|---|---|
| **scenario** ω | one sampled exogenous future: Gamma degradation uniforms + Wiener duration normals over the remaining horizon (the note's "generated rollouts") |
| **closure pattern** κ | the ternary per-asset config `closure_config(s_post)` ∈ {0,1,2}^N — the paper's "traffic scenario", the unit of travel-cost caching |
| **plan / genome** X | intended action matrix (H, N), one gene per asset per epoch |

---

## 1. Why the PLBE transfer is clean here

Facts of this MDP (verified against `env/mdp.py`, `env/travel_model.py`,
`.claude/rules/mdp-cost-model.md`):

1. The env is **functional**: `feasible_actions`, `post_decision_state`,
   `stochastic_transition(s_post, t, (u, eps))`, `maint_risk_cost` are pure and take
   caller-supplied noise. A planner simulates plans without touching env state
   (the `simulate_intended` idiom, `agents/clairvoyant.py:103`).
2. **Degradation does not depend on traffic** (only on the restriction latch ℓ via
   `restrict_degrad_multiplier`). Hence for a fixed plan X and scenario ω the state
   trajectory — and with it every maintenance/risk cost and every closure pattern
   κ_t(X, ω) — is *independent of travel fidelity*. The objective decomposes exactly:

   ```
   C(X, ω) = Σ_t γ^t · [ c_maint + c_risk ](X, ω, t)     ← cheap, exact, vectorized
           + Σ_t γ^t · g(κ_t(X, ω))                      ← expensive part, κ-keyed
   ```

3. `g(κ)` is a pure function of the pattern (constant demand), so a **global pattern
   cache** κ → g(κ) is valid across individuals, generations, re-optimization rounds
   and (within a worker) episodes — the exact analog of the paper's `S_eval` memory.
   FastTAP on sf20: ~12 ms per fresh config, ~0.14 ms warm (campaign log §9).
4. F1 (additive LUT) **under-estimates** exact travel — measured 1.34× super-additive
   on sf20 (`docs/rl_underperformance_action_plan.md`) — so it is a natural optimistic
   estimator, with the same caveat as the paper (Braess-type exceptions possible; the
   paper measured 0.19–0.48 % false prunes and accepted them).

So the paper's machinery maps 1:1:

| PLBE paper (static, bi-objective) | here (dynamic, single-objective SAA) |
|---|---|
| traffic scenario = per-period closure set | closure pattern κ_t(X, ω), ternary |
| risk objective R, cheap closed form | maint+risk part of C, cheap vectorized sim |
| `S_eval` cache of Frank-Wolfe results | global κ → g(κ) cache at search fidelity |
| XGBoost pinball-loss q=0.05 surrogate | F1 additive LUT (training-free) |
| CostliestSubsetHeuristic (max over cached subsets) | subset-max over cached κ' ⊑ κ (componentwise, severity order 0<1<2) |
| "dominated by incumbent front ⇒ prune" | "optimistic bound ≥ survival cutoff ⇒ prune" |
| exactify most frequent scenario first | exactify pattern with largest summed discounted weight first |
| EliminationPruning (mark with estimate) | censored fitness = bound; censored individuals never become elites |

The single-objective selection cutoff plays the role of the Pareto front: an offspring
whose *optimistic* total already cannot make the survivor set cannot influence the
search, so its exact travel is never computed.

---

## 2. Component design

### 2.1 Genome and decoding

- `X ∈ {0,1,2,3}^{H×N}` (uint8), `H = eval_length − t0` (eval_length = T + tail_epochs
  = 188 on sf20 — the tail accrues risk and must be planned, not just T).
- Genes are **intent**. At simulation/execution time each epoch's gene vector is
  projected onto the realized feasible set exactly as `simulate_intended` does
  (infeasible → `ACTION_NONE`): renovate while renovating, second repair (r-latch),
  re-restrict (ℓ-latch) all become no-ops. No genome-level feasibility repair is
  attempted — feasibility depends on realized renovation durations, which are
  scenario-specific, so intent + projection is the only representation that is
  well-defined across scenarios. (This differs from the paper's genome — start time
  per project, one project execution — because here assets cycle: ~5 renovations per
  asset over 80 years, stochastic durations, repair/restrict side-actions.)
- Warm start across rounds: drop the executed epoch's row, keep the rest.

### 2.2 Fitness: SAA over CRN scenarios

- `fitness_n(X) = (1/n) Σ_{ω<n} C(X, ω)`, discounted from the round's root epoch
  (the γ^{t0} prefactor is common to all candidates, so relative ranking matches the
  harness metric).
- Scenario noise: `keyed_philox("ga", seed, root_state.features().tobytes(), t0, ω)` —
  the `rollout_noise` contract (`agents/rollout.py:16`): the key excludes the genome
  (⇒ CRN across all individuals of a round), includes the root state and epoch
  (⇒ fresh, non-anticipative streams every re-optimization), and uses a dedicated
  `"ga"` phase tag (⇒ structurally independent from the evaluation stream: no
  clairvoyance by construction).
- **Nested scenario sets**: scenario ω is the same object regardless of n, so growing
  n only appends scenarios. A settled individual's fitness is extended incrementally:
  simulate only the new scenarios and merge `(n_old·f_old + n_inc·f_inc)/n_new`.
- Per-scenario precompute (`ScenarioBank`): the Gamma inverse-CDF is the expensive
  transform, and α has only two values per asset (ℓ ∈ {0,1}), so each scenario
  materializes `incr0`, `incr1` (H, N) once — the same trick as `perasset_dp`'s
  `shift0/shift1` — plus the Wiener deltas. The per-generation simulator is then pure
  arithmetic.
- The batch simulator (`simulate.py`) runs all offspring × all scenarios as
  (B, n, N)-shaped array ops per epoch (projection rules, post-decision, costs,
  transition — mirroring `InfraEnv` semantics op-for-op; regression-tested against
  `env.step`). It returns per-individual: discounted maint+risk mean, per-asset
  attribution scores, and the sparse pattern-weight vector (pattern id → Σ γ^t/n over
  occurrences) against a round-global pattern table. Pattern rows are deduplicated
  per epoch via `np.unique` before touching any Python dict, so the hot path stays
  vectorized.

### 2.3 PLBE evaluation of a generation

```
sim offspring batch → mr_b, weights w_b(κ) for all b            (no travel yet)
resolve patterns:   cached κ → exact g(κ);  uncached κ → ĝ(κ) = max(F1(κ), subsetmax(κ))
LB_b = mr_b + Σ_κ w_b(κ)·[g or ĝ](κ)
process offspring in ascending-LB order (most promising first):
    cutoff = μ-th best settled fitness among parents ∪ already-settled offspring
    while LB_b < cutoff + margin and ∃ uncached κ with w_b(κ) > 0:
        κ* = argmax_κ w_b(κ)·ĝ(κ)          # summed-contribution priority (paper's rule)
        g(κ*) ← exact solve at search fidelity; insert into global cache
        LB_b += w_b(κ*)·(g − ĝ)(κ*)
    if LB_b ≥ cutoff + margin:  censor  (fitness := LB_b, never an elite)
    else:                       settled (fitness = LB_b, now fully exact)
```

- Because the cache is global, refinements paid for by one offspring tighten every
  later offspring's resolve for free — that, plus best-first processing, is where the
  order-dependence of the paper's EP variant becomes a feature.
- `search_fidelity`:
  - `'exact'` (default): g = F3 `ExactTravel`. PLBE is what makes exact-in-the-loop
    affordable — the same claim as the paper. On sf20 the pattern reuse across
    188 epochs × n scenarios × a population that shares most plan structure is
    enormous; typically a few hundred *new* TAP configs per generation early, near
    zero late.
  - `'additive'`: g = F1. The bound is then exact by definition, PLBE degenerates to
    plain evaluation — the cheap ablation arm, and the honest control for "does
    synergy-aware fitness matter".
  - An online F2 (`SurrogateTravel` trained on the cache, pinball-style) is the
    documented extension for Anaheim/Amsterdam-scale instances where fresh exact
    solves cost seconds; not implemented in round 1 (seam: any `TravelCostModel`
    works as the exact solver, and the estimator is pluggable).
- Guard rails: `prune_margin_frac` (default 0.0 — prune iff bound ≥ cutoff, the
  paper's stance), `max_pattern_solves_per_gen` (optional hard cap; overflow ⇒ the
  remaining offspring are censored at their bounds — selection degrades gracefully).
- Optimism status is **heuristic, not proven**, exactly as in the paper: F1 can
  over-estimate only under Braess-type anomalies (EVH < 0), and subset-max assumes
  monotonicity of g in componentwise closure severity. Both are empirically sound on
  Sioux Falls; the paper's measured false-prune rate at comparable bounds was
  0.19–0.48 %. `prune_margin_frac > 0` buys extra safety if ever needed.

### 2.4 Seeding (the note's "plan per asset, ignoring network effects")

Reuses the clairvoyant's per-asset machinery — `perasset_dp` + `_asset_params`
(`agents/clairvoyant.py:284,153`) — but fed **certainty-equivalent noise instead of
replayed noise**, so it stays non-anticipative:

- `u_col ≡ u*` with `u* = gammainc(α·dt, α·dt)` (the CDF evaluated at the mean), so
  the deterministic degradation path degrades at the *mean* rate — the median (u=0.5)
  of this skewed Gamma would systematically under-degrade. `eps_col ≡ 0` gives the
  mean renovation duration ⌈1/(μ_h·dt)⌉ epochs.
- `travel_penalty[k, t] = [0, ct_res_i, ct_ren_i]` — the asset's own F1 marginals
  (`compute_additive_travel_lut`, 2N TAP solves once per episode), constant over t,
  *undiscounted* (the DP discounts internally). This is precisely "naive/additive
  traffic, per asset, no network effects": under F1 the joint problem separates, so
  the concatenated per-asset DP plans are the exact F1-optimal joint plan.
- Population at t0=0: {CE-DP seed, do-nothing} + mutated copies up to `pop_size`
  (all mutants of the seed — hence the note's "population sizes can be small").
  Later rounds: shifted elites from the previous round + do-nothing + mutants; if an
  asset newly failed (n_fail ≥ 1, h = 0) and the elite plan has no renovate for it
  within a lead window, a targeted reseed forces `renovate` at the first epoch in a
  copy of the best elite (a failed asset's DP answer is renovate-now; no need to
  re-run the DP for that).

### 2.5 Variation operators

Mutations (the note's three, plus the two needed closures of the move set), all
acting on (i, t) sites of one asset row:

| op | move |
|---|---|
| `shift` | move one non-zero gene along its asset row by ±Geometric steps; direction biased toward "earlier" proportional to how late the action sits (paper's `TrafficBasedMutation` direction rule) |
| `add` | insert a non-zero action at (i, t); type-biased: renovate near/after expected failure, repair mid-life, restrict shortly before renovate |
| `swap` | exchange the epochs of two non-zero genes of the same asset, or the whole rows' genes at one epoch between two assets (coordination move) |
| `remove` | delete a non-zero gene (the seed over- or under-provisions; without removal the plan can only grow) |
| `flip` | change the action type at a non-zero gene (renovate↔repair↔restrict) |

- **Marginal-contribution site selection** (the note's "deconstructing costs into
  marginal contributions"): the simulator accumulates per-asset discounted
  (maint + risk) exactly and per-asset F1 travel attribution (LUT marginal of each
  active closure), giving `asset_scores` (N,) per individual for free. Operators
  sample the asset ∝ shift-to-positive normalized scores (uniform fallback), then the
  epoch near that asset's cost mass. High-cost assets get mutated; converged cheap
  assets are left alone.
- **Adaptive operator selection**: the paper's decayed-counter bandit
  (`CompositeMutation`): usage/success counters initialized to a prior, both decayed
  `c ← τ·c + 1` (τ=0.9) each generation, operator drawn ∝ success/usage, usage
  credited at draw, success credited when the offspring strictly beats its better
  parent's fitness. The decay fixed point gives idle operators a drift back to
  score 1.0 — automatic resurrection, no explicit exploration term. Off-switch:
  `adaptive_operators=false` → uniform.
- Number of mutations per offspring ~ 1 + Geometric(0.5) (paper's schedule, shifted:
  every offspring that skipped crossover must mutate at least once or it duplicates
  a parent; duplicates of parents are dropped and redrawn).

Crossovers — the note's open question, answered with a pool of three plus a
pass-through, under the same bandit:

1. **`asset_row_uniform`** (primary): each asset's entire row inherited from parent A
   or B with p=½; the complementary child takes the other rows. Rationale: the
   building blocks of this problem are *per-asset schedules* (within-asset timing is
   tightly coupled: restrict→repair→renovate cycles), while the network coupling is
   *which assets are closed concurrently* — row-uniform searches exactly that
   co-occurrence space without ever breaking a within-asset cycle. This is the
   direct analog of gene-uniform crossover in the paper (their gene = a whole
   project's timing decision = our row).
2. **`asset_row_guided`** ("best-of-breed", the paper's `CustomCrossover` analog):
   per asset, inherit from parent A with probability `s_B/(s_A+s_B)` where `s_P` is
   parent P's attributed cost share for that asset — each child leans toward taking
   every asset from whichever parent handles it more cheaply. Greedy pressure with
   stochastic slack; the bandit will decide whether the greed pays.
3. **`temporal_window`**: choose a window [t1, t2); child = A outside, B inside (and
   the complement). Preserves cross-asset coordination *within* time windows — the
   quantity Fig. 8–10 of the paper show matters (which closures co-occur, not how
   many) — and is the orthogonal cut to #1.
4. **`no_crossover`**: pass-through (mutation-only reproduction). Keeping it in the
   pool lets the bandit shut crossover off if it hurts — the paper found this
   valuable enough to ship.

### 2.6 The adaptive loop (one optimization round)

(μ+λ) elitist GA, defaults μ = λ = `pop_size` = 24:

```
init population (seeds + mutants), settle all on scenarios[0:n_min]
while budget remains:
    f ← elapsed/allocated;  n_target ← round(n_min·(n_max/n_min)^f)      # geometric
    if n grew: extend all settled survivors to n_target (incremental scenarios only)
    parents ← binary tournaments on fitness (censored individuals carry their bound)
    offspring ← crossover→mutation via bandit; parent-duplicates redrawn
    PLBE-evaluate offspring (§2.3)
    survivors ← best μ of settled(parents ∪ offspring)
    bandit credit; loop
return best settled genome
```

The n-schedule realizes the note's 10→200: early generations rank coarsely on 10
scenarios (cheap, high selection pressure), the final generations rank on up to 200
(low SAA noise exactly when decisions are final). Growth by *elapsed budget fraction*
works identically under wall-clock and generation budgets.

### 2.7 Budget split and re-optimization (the note's first paragraph)

`total_budget_s` = B per evaluation episode (default 600 s; ~seqroll-order planning
cost: 50 eps × 600 s / 16 workers ≈ 31 min wall per arm).

- **Init**: `init_frac`·B (default 0.5) at t = 0, horizon H = 188.
- **Re-opt** at epochs t ∈ {reopt_every, 2·reopt_every, …}: share ∝ remaining horizon,
  `b_t = (1−init_frac)·B·(L−t)/Σ_{t'}(L−t')`, L = eval_length. With L=188,
  reopt_every=1: b_1 ≈ 3.2 s, decaying linearly — a few warm-started generations per
  step against an almost-fully-cached pattern set (re-opt rounds mostly re-rank
  shifted elites under fresh scenarios conditioned on the *realized* state).
- **Carry-over floor**: rounds whose `b_t + carry < min_round_budget_s` are skipped
  and their budget carried forward, so late-horizon slivers pool into occasional
  real re-optimizations instead of hundreds of useless ones.
- `budget_mode='generations'` replaces wall-clock with fixed generation counts
  (`init_generations` / `reopt_generations`) — bit-reproducible, used by tests; the
  wall-clock mode is the benchmark mode (Snellius runs are single-arm wall-clock
  budgeted, same convention as every other planner here).

### 2.8 Lifecycle, CRN, and harness integration

- `GAPlannerAgent(Agent)` holds **no env** (clairvoyant pattern — pickles small for
  `n_workers=16`); `on_episode_start(phase, episode_idx, base_seed, env, horizon)`
  stores the worker env + episode info and resets per-episode state. The initial
  optimization runs lazily in the first `act(state)` call — the harness does not pass
  the reset state to `on_episode_start`, and deferring to `act` keeps the agent
  non-anticipative by construction (it only ever sees realized states).
- `act(state)`: if `state.t` is a due re-opt epoch, re-optimize from the realized
  state under that round's budget; then return `plan[state.t − plan_t0]` projected
  onto `env.feasible_actions(state)` (the `np.where(feas[idx, a], a, NONE)` idiom).
- Operator RNG: `default_rng(SeedSequence([seed, _GA_SEED_SALT, episode_idx]))` —
  explicit, salted, per-episode (codebase rule: no global RNG). Scenario RNG is the
  keyed-philox stream above. `budget_mode='generations'` ⇒ the whole episode is a
  pure function of (seed, episode_idx).
- The κ cache and F1 LUT are rebuilt per episode (workers rebuild envs per episode;
  LUT = 2N solves ≈ 0.5 s). Under `n_workers=1` both persist across episodes on the
  agent — same results, faster.
- `step_metrics` logs per decision: round epoch, generations run, n at finish, best
  fitness, cache size, exact solves, pruned/settled counts, round seconds → lands in
  `agent_metrics.csv` for free.
- Registry: `agent_type: "ga"` branch in `experiments/configs.py::_build_agent`
  (clairvoyant-style: config-only ctor), keys validated against the `GAConfig`
  dataclass fields (single source of truth), plus a `ga` label branch in
  `experiments/algorithm_meta.py`. Evaluated via the non-learner pattern:
  `training.n_episodes: 0`, `n_eval_episodes: 50`, `experiments/run.py` →
  `trainer.evaluate(50, resume=True, save_episodes=True)`.

---

## 3. Computational envelope (sf20, defaults)

Per generation at (B=24 offspring, n scenarios, H=188, N=20):

| piece | cost |
|---|---|
| batch state sim | H epochs × numpy ops on (24·n, 20) arrays — ~0.2 s at n=10, ~2–3 s at n=200 |
| scenario materialization | 2·H·N gammaincinv per *new* scenario, once per round (~8 ms/scenario) |
| pattern resolve | np.unique per epoch + one dict pass over unique rows — ≪ sim cost |
| exact solves | only PLBE-surviving uncached κ: ~10²–10³ × 12 ms in the first generations, →0 later (cache + FastTAP LRU both warm) |
| per-asset DP seed | N × `perasset_dp(H, n_grid=64, nf_max=12)` ≈ a few seconds, once per episode |

Init budget 300 s comfortably fits tens of generations with n growing 10→200;
re-opt rounds (≈3 s early) fit 1–4 warm-started generations at small n — which is the
right shape: re-opt is plan *repair* under new information, not fresh search.

## 4. Relation to existing agents (why this baseline earns its slot)

- vs **seqroll / MC rollout**: rollout improves a base policy one epoch at a time
  with per-decision simulations; the GA optimizes the *whole remaining trajectory
  jointly* under CRN scenarios, with global travel-cache reuse. Complementary
  points on the compute-quality curve; identical CRN eval makes them paired.
- vs **clairvoyant**: same plan-space and same per-asset DP substrate, but
  clairvoyant sees the realized noise (bound), the GA sees sampled scenarios
  (policy). The gap GA↔clairvoyant is then interpretable as the value of
  information, holding the optimizer family fixed.
- vs **valuedensity heuristic**: the GA's seed (per-asset F1 DP) is already
  network-blind-optimal; everything the GA adds beyond the seed is measurable
  coordination value — a clean ablation for the paper (seed-only arm =
  `budget_mode: generations, init_generations: 0`).

## 5. Config surface (defaults)

See `GAConfig` in [config.py](config.py) — every field is an `agent.extra` key;
unknown keys fail loudly via `_check_extra_keys`. Headline defaults:
`total_budget_s=600, init_frac=0.5, reopt_every=1, min_round_budget_s=0.5,
n_min=10, n_max=200, pop_size=24, search_fidelity='exact', prune_margin_frac=0.0,
adaptive_operators=true, seed_dp=true, budget_mode='wallclock'`.

## 6. Open questions / extensions (not round 1)

1. **Online F2 surrogate as the PLBE estimator** (paper-faithful pinball XGBoost on
   the cache) — required at Anaheim/Amsterdam scale; seam exists.
2. **Scenario-level racing** (successive halving over scenarios inside a generation,
   reusing `agents/rollout.py::sequential_halving`) on top of pattern-level PLBE.
3. **Event-triggered re-optimization** (replan on realized-vs-predicted κ divergence)
   as an alternative to the time-proportional schedule.
4. **Tail-risk fitness** (CVaR over scenarios instead of the mean) — the eval already
   reports CVaR10; the SAA structure supports it directly.
5. Whether the **executed-plan majority cleanup** (canonicalize genes that are
   no-ops in ≥x% of scenarios) is worth adding as a sixth mutation operator.

## Coordinate descent (coord.py; 2026-10-14)

Per-asset DP coordinate descent is a plan-improvement step (Robbert's directive: re-solve
one asset's whole column with the other columns fixed, rather than a one-step lookahead that
would insert actions without re-timing the later ones). For each asset in a random
permutation: build the (3, H) travel penalty of the asset's class given the others' closure
trajectory (`seed.asset_penalty_lut`: cached exact pattern values, else the gated F2 pricer
with audit and support guard — `cd_lookup='gated'`, see §4 of the recipe — exact solves while
the gate is closed), run `clairvoyant.perasset_dp` from the asset's
observed start state (`h0/ell0/r0/nf0`, added 2026-10-14; mid-renovation assets stay locked
until completion) once per CE quantile, and accept the best candidate column only if the
PLAN's true fitness (belief / replayed, exact travel at the search fidelity, one batched
`_simulate_into` + `settle`) improves by `cd_tol`. Stop when a sweep accepts nothing, after
`cd_sweeps` sweeps, or when the round budget is exhausted. Monotone in the fitness by
construction, whatever the CE proposals are worth.

Two uses (`GAConfig`): `cd_polish` — after every GA round (the GA loop leaves `cd_frac` of a
wall-clock round to it; a stall exit hands over its leftover); `reopt_method='cd'` — a
re-optimization round is the descent only (no generations), the cheap every-epoch variant.
The t=0 round is always a GA round (+ polish). Metrics `ga_cd_*`, `ga_reopt_method`.

**The descent's move as a mutation (`operators.DPColumnMutation`, `mut_dp`, 2026-10-19).** syn2
showed the descent beats a GA round at low CV while the GA keeps an edge at high CV through closure
coordination; `mut_dp=True` adds the descent's single move to the mutation pool so one method has both:
one call replaces ONE asset's column (site sampled like the other mutations, attribution-biased) by its
per-asset DP best response to the other columns (analytical DP; CE DP on the replayed path in
clairvoyant mode), patterns priced by the gated lookup. No exact evaluation inside — acceptance is the
GA's own, and the operator bandit learns the move's success rate like any other mutation's. The bandit
is cost-blind (success per draw, not per second); two guards: `mut_dp_max_solves` (25) makes a call
decline when the gate is closed and its LUT would need more exact pattern solves than that (smoke
2026-10-19: unguarded, 22 calls cost 264 s of a 300 s round through 1349 solves), and
`mut_dp_max_per_gen` caps the draws per generation. One instance is bound per GA round
(root and horizon fixed). Metrics `ga_mut_dp_{calls,changed,seconds,lut_solves}` and, new, the
mutation bandit's draw probabilities `ga_mut_p_<name>` for every operator. Kept, off by default:
Robbert judged the move wasteful as a mutation (the same asset is re-solved in unchanged contexts).

**Memetic alternation (`memetic`, 2026-10-20).** The combination that replaced it: GA generations
alternating with coordinate-descent phases, parametrised the standard memetic way (Sudholt,
"Parametrization and balancing local and global search", Handbook of Memetic Algorithms; Hart 1994):
local search **frequency** tau = `memetic_every` (a CD phase after every tau generations), local search
**depth** delta = `cd_sweeps` (passes per descent; the descent's own convergence check ends it early), and
**targets** = the `memetic_top` best distinct plans of the population that were not descended before in
the round (Hart's rule against redundant local search on the same solution; a descended plan is
recorded both before and after its descent). Lamarckian: an improved plan replaces its individual
(re-simulated so its attribution scores exist). A per-round **proposal memo** in `coordinate_descent`
(key: asset + the other columns' closure classes) lets every later descent reuse a proposal whose
context has not changed, so repeated phases cost only the assets whose context moved; the memo is used
in memetic GA rounds only, so CD-only rounds and the plain polish behave as before. The final polish is
skipped when the best plan was already descended. **Phases run only when the F2 pricing gate is open**
(Robbert 2026-10-20): with a cold cache every descent prices its 20 LUTs by exact TAP solves (smoke on
gamma cv30 from a 10-min snapshot: > 40 min for 20 generations vs 6 min plain); a gated phase is counted
in `ga_memetic_gated`. No pricer (additive fidelity) or a non-gated `cd_lookup`: no gate. Metrics
`ga_memetic_{phases,descents,accepted,seconds,skipped,gated}`; in memetic rounds `ga_cd_*` are the
round's descent totals.
`memetic_scope='reopt'` confines phases to re-optimisation rounds (the t=0 round is a plain GA round and the
memetic knobs leave the snapshot fingerprint, so MA re-opt arms share the GA arms' t=0 solve);
`init_method='cd'` makes the t=0 round the constructive seeds plus a descent to convergence of the best one
(no generations). With memetic phases at t=0 the cd_* knobs stay in the fingerprint (syn3, 2026-10-20).

### CE paths for the DPs (2026-10-14)
`scenarios.CENoiseBank`: Gamma assets see the mean (or quantile) increment every epoch; Markov
assets see an equidistributed uniform sequence (golden-ratio recurrence, per-asset phase), because
a constant uniform never advances a low-hazard state and made every Markov seed and CD proposal
a do-nothing column (found 2026-10-14 on the syn1 markov instances).

### Belief proposals and greedy descent (2026-10-18)
Diagnosis on the converged syn1 plans (mid-episode root, same incumbent): a 300 s GA round found
−6.8 % (markov cv50) / −1.2 % (gamma cv50) where the CE-proposal descent found −0.4 % / −0.05 %, with
3 quantile paths or exact lookups changing nothing. The per-asset DP on one certainty-equivalent
path proposes columns optimal for that path, not for the belief's hedged timing. Replacement
(`analytical_dp.AnalyticalProposer`, `cd_proposals='analytical'`, default): for a renovate-only column the
asset's expected risk is the evaluator's own psum recursion restricted to one cycle, so the
belief-optimal column given the others' closure classes is a DP over cycle start epochs, O(H²),
exact to 1e-13 against `simulate_analytical`. Root cases (observed d0, restricted rate, inherited
failure counter, mid-renovation lock) are handled; repairs/restrictions are left to the GA.
Greedy variant (`cd_method`/`reopt_method='gcd'`, Robbert's directive): assets in `cd_order`
('degradation' worst-first, or 'intervention' earliest-planned-first), restart the pass after every
accepted column; converged when a full pass accepts nothing. Naming of arms: [method][interval|E]
— GA1/GA2/GA5/GAE, CD1/CD2/CD5/CDE, GCD1/GCD2/GCD5/GCDE (syn2, `configs/gen_synthesis_batch2.py`).
