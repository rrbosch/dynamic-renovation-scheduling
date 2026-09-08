# Clairvoyant PLBE-GA — adapting the PLBE NSGA-II as a perfect-information solver for the renovation MDP

> **Status (2026-09-08, same day): BUILT** as `agents/ga` `mode='clairvoyant'`
> (`GAConfig.mode`), with Robbert's directives on top of this proposal:
> (i) the estimator is the paper's XGBoost quantile surrogate with pinball
> α = 0.2 (`agents/ga/surrogate.py`) — the F1-additive / subset-max bounds of §3.2
> and §6.1 were dropped as inferior; (ii) elimination pruning only (§6.2) — the
> lazy-evaluation avenue (§6.3) is not implemented; (iii) the constructive seed
> (§7 S2) is a random-permutation build: assets are placed in a random order, each
> by its exact per-asset DP against the already-placed assets' fixed plans, with
> not-yet-placed assets treated as non-existent (`agents/ga/seed.py`); the lookups are priced from the cache or the F1 additive estimate, never the surrogate (an early surrogate mispriced seeds ~100x in the ana20_mk check); search solves run at the paper's loose 1 % TAP gap, the final plan at the strict gap;
> (iv) the genotype stays the intent matrix (§4 fallback) — the cycle-list
> genotype is not built; (v) the same module still runs the non-anticipative SAA
> planner (`mode='saa'`), now on both dynamics families. Tests: `tests/test_ga.py`
> (26). Block-D′ configs: `configs/gen_exp3_clair_ga.py` → `hpc/registries/exp3_clair_ga.json`.
> First result (laptop, ana20_mk episode 0, 600 s budget): 27.02 B vs 34.39 B for one
> DP/BCD sweep, 46.56 B for R5 and 53.95 B for T on the same CRN episode; the
> constructive seeds alone reach 35.96 B; 526 generations on 2,622 exact solves.
> The sections below are the original proposal, kept for the rationale.

Design proposal, 2026-09-08. Pseudocode only; nothing here is built yet beyond what
`agents/ga/` already provides (noted per section). Source material: the PLBE codebase
`python_restructured` (Bosch, Rogetzer, van Heeswijk & Mes, *Progressive Lower Bound
Evaluation for Urban Road Renovation Scheduling*, arXiv:2602.15554, accepted at CACAIE),
the existing receding-horizon GA planner (`agents/ga/DESIGN.md`) and the DP/BCD
clairvoyant (`agents/clairvoyant.py`, markov-aware since commit `a716af3`).

## 0. Summary

Goal: a perfect-information solver that, for one evaluation episode with its noise
replayed, finds a cheaper joint schedule than the current DP + block-coordinate-descent
(BCD) clairvoyant within the same per-episode budget, on all eight Exp-3 instances
(Gamma and markov twins, N = 20 … 150).

Why a GA with PLBE instead of more BCD: BCD pays 3·H exact TAP solves per asset per
sweep because it prices *every* class at *every* epoch (48,000 solves ≈ 2.8 h per
sweep at N = 80, measured 2026-09-08); a population-based search only ever needs the
travel of closure patterns that actually occur in candidate plans, and PLBE avoids
solving even those for candidates that cannot enter the survivor set. The paper
measured 85–89 % fewer traffic simulations on SF-76 and 3–17× fewer across variants
at equal or better front quality.

The one-line adaptation: **under replayed noise the plan determines the trajectory, so
the fitness is deterministic and decomposes into cheap per-asset costs plus a sum of
cached, pattern-keyed travel costs — exactly the contract the paper's evaluator was
written for.** The SAA planner in `agents/ga/` had to *break* that contract (scenario
averaging); the clairvoyant restores it. Consequently ~80 % of `agents/ga/` is reused
as is; the new pieces are the replayed-noise bank (with a markov branch), the
genotype and its operators, the seeds, a memetic DP move, and the harness lifecycle.

Status of the result: a heuristic upper bound on the perfect-information optimum, the
same status as BCD today. The certified lower bound stays the separate LB0/LB-cache
machinery (see §12 for what would make a real floor).

## 1. The paper's algorithm in five lines (for checking the mapping)

1. **Encoding**: one integer gene per project = its start period (`-1` = unplanned,
   only allowed in partial evaluations); one execution per project; horizon of T
   quarters; constraints release/due/cumulative budget/teams handled by a random
   single-violation repair operator.
2. **Objectives** (NSGA-II, pymoo): SL = closed-form binomial late-start hazard ×
   cost (cheap), TTD = Σ_t TSTT(ongoing set at t) − baseline (expensive, one static
   user-equilibrium TAP per distinct ongoing set). Uncertainty is analytic (the
   hazard), so a fitness evaluation is deterministic and done once.
3. **Cache** `S_eval`: `frozenset(ongoing projects) → TSTT`, shared by all periods,
   individuals and generations (200k FIFO). Crippling a link (fft × 1000, capacity
   × 0.1) can only add delay ⇒ TTD is monotone in the closure set.
4. **PLBE** (`LowerBoundEvaluator`): for a feasible offspring build F_lb = [SL exact,
   TTD_lb] with cached exact values where present and a low-quantile (q = 0.05)
   XGBoost estimate clamped at the baseline elsewhere; if F_lb is dominated by the
   cumulative exact Pareto archive → prune with zero simulations; else materialise
   the missing scenario with the largest *summed* estimated contribution, re-check,
   repeat until pruned or fully exact. `ApproximateEvaluator` = one LB pass then exact
   evaluation of survivors (lazy variant).
5. **Operators**: adaptive composites — crossover {none, N-point along the time
   axis, score-weighted "best-of-breed", uniform}, mutation {N-opt shuffle of starts,
   geometric shift, traffic-based (pick a period ∝ its LB traffic, move an ongoing
   project off it), risk-based (one period earlier), MO-based shift} — drawn ∝
   success rate with decayed counters (τ = 0.9), success = strict Pareto improvement
   over the parents; population seeded by the weighted-slack constructive heuristic.

## 2. Mapping: paper → clairvoyant MDP solver

| paper | here | action |
|---|---|---|
| gene = project start period, one execution | asset **cycle list** `C_i = [(s_k, lead_k, rep_k)]`: renovation starts, optional restrict lead, optional repair epoch (§4) | change |
| `-1` = unplanned | empty cycle list (never renovate) is legal | keep |
| SL (binomial hazard) + TTD, Pareto front | single discounted cost `J = maint + risk + travel` (§3) | remove multi-objective |
| analytic uncertainty | replayed exact noise `(u, eps)` per episode → realised failures, realised renovation durations | change |
| period scenario = frozenset of ongoing projects | closure pattern `κ_t ∈ {0,1,2}^N` (0 nominal, 1 restricted, 2 renovating) | keep (ternary) |
| `S_eval` frozenset → TSTT | `PatternTable` + `PatternCostCache` κ → g(κ) exact F3 (`agents/ga/patterns.py`) | exists |
| q = 0.05 XGBoost, clamped at baseline | `max(F1 additive, subset-max)` (training-free); optional quantile-XGBoost on the cache (§6.3) | exists / extension |
| monotone crippling | η_ren = 0.05 / η_load = 0.5 capacity factors; monotonicity and F1 optimism verified empirically (§3.2) | verify |
| prune iff F_lb dominated by the cumulative Pareto archive | prune iff `LB ≥ survival cutoff` (μ-th best settled fitness of parents ∪ settled offspring) | change |
| refine the largest summed-contribution scenario | refine `argmax_κ w(κ)·ĝ(κ)` (`agents/ga/evaluator.py`) | exists |
| release/due/budget/team constraints + repair operator | none; feasibility = env latches, enforced by the decoder (known completions) and by projection at simulation | remove |
| weighted-slack constructive seeds | exact per-asset DP seeds + sequential greedy construction + heuristic rollout (§7) | change |
| NSGA-II rank + crowding survival | (μ+λ) truncation on scalar fitness | change |
| success = strict Pareto improvement | success = strictly cheaper than the better parent | change |
| 24 h wall-clock, resume from pickle | per-episode wall-clock budget (`time_budget_s`), 50 episodes on 16 workers | change |
| one shared pool over runs | pattern cache per worker process, shared across the episodes it runs | keep |

## 3. The problem the clairvoyant GA solves

### 3.1 Objective and decomposition

For an episode with replayed noise `(u, eps, d_init)` and horizon `H = T + tail`
(188 on ana20, 200 on ana40/80/150), a plan is an intent matrix `X ∈ {0,1,2,3}^{H×N}`
(none / repair / renovate / restrict). Simulating `X` with the env's own pure methods
(`simulate_intended` semantics: intent projected onto the realised feasible set)
yields a deterministic trajectory and

```
J(X) = Σ_t γ^t [ Σ_i ( c_ren,i·1[a_it = ren] + c_rep,i·1[a_it = rep]
                        + risk_base·nf_it·L_i·dt·1[failed_it] )      ← mr(X): cheap, exact
              +  g(κ_t(X)) ]                                          ← travel: κ-keyed
     = mr(X) + Σ_κ w_X(κ)·g(κ),      w_X(κ) = Σ_{t : κ_t(X) = κ} γ^t
```

`g(κ)` is the EVH-based travel cost of one closure pattern (`ExactTravel.cost_from_config`),
constant demand ⇒ a pure function of κ ⇒ cacheable globally. This is the paper's
`TTD = Σ_t cost(scenario_t)` with the ternary pattern in the role of the frozenset.

### 3.2 What makes pruning sound

Pruning needs an *optimistic* estimate `ĝ(κ) ≤ g(κ)` for uncached patterns. Two
training-free estimators exist in `agents/ga/patterns.py`:

- **F1 additive**: `Σ_i τ_i(class_i)` with `τ_i` the single-closure marginals
  (`compute_additive_travel_lut`, 2N exact solves once per instance). Optimistic iff
  congestion is super-additive — measured 1.34× super-additive on sf20.
- **Subset-max**: `max{ g(κ') cached : κ' ≤ κ componentwise }`. Sound iff g is
  monotone in closure severity.

Both are heuristic-optimistic (Braess-type anomalies can flip the sign), as in the
paper, which measured 0.19–0.48 % false prunes and accepted them.

**Measured on Anaheim (ana80, 160 random patterns with 2–6 closures, 2026-09-08,
appendix):** congestion is *not* super-additive there. The exact/F1 ratio has median
1.00–1.02 at both TAP gaps, with a symmetric spread: F1 over-estimates 17–40 % of the
patterns, by more than 20 % in only 3–7 %; the 10th percentile of exact/F1 is 0.86–0.99.
Monotonicity in closure severity held in 60/60 single-closure additions at both gaps.
Consequences for the bound: (i) subset-max is usable as is; (ii) F1 enters only with a
safety factor, `c_F1·F1(κ)` with `c_F1 ≈ 0.8` (below the observed 10th percentile at
every closure count); (iii) the travel term is a small share of J on Anaheim (median
pattern cost 3 M per epoch, ≈ 0.6 B per plan against 50–250 B totals), so a ±15 %
per-pattern estimator error moves a plan's bound by well under 1 % of J — false prunes
can only hit near-ties. Sub-additivity on Anaheim is also the reason the travel-free DP
seed is so bad: cost is nearly additive for *spread* closures and explodes when many
coincide, which is exactly the regime the coordination search must avoid.

## 4. Representation

Two layers. The **phenotype** is the intent matrix `X` (what the simulator, the cache
and the harness consume; exists). The **genotype** is the compact cycle list, the
direct generalisation of the paper's start-period gene to assets that cycle several
times through restrict → repair → renovate.

```
genotype G:   G[i] = sorted list of cycles (s, lead, rep) for asset i
              s    ∈ {0..H-1} ∪ {NEVER}      renovation start epoch (NEVER = trailing
                                             cycle without a renovation)
              lead ∈ {0, 1..LEAD_MAX}        restrict this many epochs before s (0 = none)
              rep  ∈ {None} ∪ {0..H-1}       repair epoch inside the cycle (at most one:
                                             the env's r-latch clears only on completion)
```

Decoder (deterministic given the replayed noise, because every renovation's completion
epoch is known in advance — `_renovation_completion` handles the Wiener, deterministic
drift and geometric cases):

```
decode(G, noise) -> X (H, N) uint8, all NONE
  for i in assets:
      t_free = 0                                    # asset is free from this epoch on
      for (s, lead, rep) in G[i]:                   # sorted by s
          if s == NEVER:
              window = [t_free, H)
          else:
              s = max(s, t_free)                    # cannot start while renovating
              if s >= H: break
              window = [t_free, s)
          if rep is not None and rep in window:     X[rep, i] = REPAIR
          if lead > 0 and s != NEVER and s - lead in window: X[s - lead, i] = RESTRICT
          if s != NEVER:
              X[s, i] = RENOVATE
              t_free = completion_epoch(i, s, noise)   # c[s] from _renovation_completion
  return X
encode(X, noise) -> G   # inverse: renovate epochs → starts; preceding restrict/repair →
                        # lead/rep; leftover restrict/repair after the last completion →
                        # a NEVER cycle. Used to import DP / heuristic / BCD plans.
```

The env's projection at simulation time (`renovate while renovating`, second repair,
re-restrict → NONE) remains as a safety net, so any genotype is valid; the decoder just
stops generating no-op genes. Fallback: keep the existing intent-matrix genotype and
its operators (`agents/ga/operators.py`) — zero build cost, coarser moves.

## 5. Evaluation on replayed noise

Reuse `simulate_batch` (B plans × S scenarios, vectorised per epoch) with **S = 1** and
a `ReplayBank` in place of the `ScenarioBank`:

```
ReplayBank(env, phase, episode_idx, base_seed, H):
    u, eps, d_init = replay_episode_noise(env, phase, episode_idx, base_seed, H)
    if dynamics == 'gamma_wiener':
        incr0 = gammaincinv(alpha0*dt, u) / beta            # (H, N), ell = 0
        incr1 = gammaincinv(f*alpha0*dt, u) / beta           # ell = 1
        wiener = -mu_h*dt + sigma_h*sqrt(dt)*eps
    else:  # markov — the increment depends on the current condition, keep u itself
        store u; precompute x_i = (2 - 2^(1-K))·dt/e_fail_i (escalating) or p_i = K·dt/e_fail_i
        renovation: h_delta = -mu_h*dt (all sigma_h == 0)  or  done = ndtr(eps) < mu_h*dt (geometric)
```

Per-epoch update inside the simulator (Gamma branch unchanged; markov branch new):

```
# markov degradation, mirrors env.degradation.markov_degrade_step at det_blend = 0
y   = clip(round(d_post * K), 0, K-1)                 # escalating tier; uniform: constant
p   = (1 - (1-f)*ell_post) * x * 2^y ; p = min(p, 1)
adv = u[t] < p
d_new = min(1, d_post + adv / K) ; snap d_new >= 1 - 1e-9 -> 1
d_new = d_post where h_post > 0                        # frozen under renovation
# renovation
h_new = h_post + h_delta            (deterministic drift)   |   0 if done[t] else h_post (geometric)
completed → d = 0, ell = 0, r = 0 ; nf update as in the env
```

The simulator returns `mr(X)`, the sparse pattern weights `w_X(κ)` and the per-asset
attribution (exact maint + risk per asset; travel attributed per epoch to the closed
assets ∝ their F1 marginal) — the paper's `decomposed=True` LB path, used by the
operators. Faithfulness test: `simulate_batch` on the replay equals `simulate_intended`
to the last digit (the existing regression test extended to markov).

## 6. PLBE for single-objective truncation selection

### 6.1 Bound

```
g_hat(κ) = g(κ)                                        if κ cached (exact, search fidelity)
         = max(c_F1·F1(κ), subsetmax(κ) [, XGBq(κ)])   otherwise   (c_F1 = 1 on sf20, 0.8 on Anaheim, §3.2)
LB(X)    = mr(X) + Σ_κ w_X(κ) · g_hat(κ)               # ≤ J(X) whenever g_hat ≤ g
```

### 6.2 Elimination-pruning evaluator (the paper's `LowerBoundEvaluator`, exists as `PLBEEvaluator`)

```
evaluate_offspring(offspring O, settled parents P, μ):
    pool   = sorted([J(p) for p in P])                       # exact fitnesses
    cutoff = lambda: pool[μ-1]·(1 + margin) if len(pool) ≥ μ else +inf
    for o in O: (mr_o, w_o, attr_o) = simulate(decode(o));  LB_o = bound(mr_o, w_o)
    for o in O ordered by LB_o ascending:                    # most promising first
        while LB_o < cutoff() and ∃ uncached κ with w_o(κ) > 0:
            κ* = argmax_{uncached κ} w_o(κ)·g_hat(κ)          # summed-contribution rule
            g(κ*) ← TAP_exact(κ*);  cache.insert(κ*, g(κ*))  # benefits every later o
            LB_o += w_o(κ*)·(g(κ*) − g_hat(κ*))
        if all κ of o cached and LB_o < cutoff():
            o.fitness = LB_o (now exact); o.settled = True; insort(pool, LB_o)
        else:
            o.fitness = LB_o; o.censored = True                # tournaments may still use it
    survivors = best μ of settled(P ∪ O)
```

Why the cutoff is the right pruning reference: with (μ+λ) truncation, an offspring
enters the next generation iff it is among the μ cheapest settled individuals, so a
candidate whose *optimistic* cost already exceeds the μ-th best cannot influence the
search — the single-objective twin of "dominated by the incumbent front". Processing
offspring best-first makes strong candidates settle early and tighten the cutoff for
the rest, and every exact solve lands in the global cache.

### 6.3 Lazy-evaluation variant (the paper's `ApproximateEvaluator`)

```
for o in O: LB_o as above                     # one bound pass, no refinement
S = the μ offspring with the smallest LB_o    # candidate survivors
settle every o in S exactly (solve all their uncached patterns); censor the rest
```
Cheaper bookkeeping, more exact solves on near-misses. Keep both behind `plbe_mode`.

### 6.4 Estimator upgrade (paper-faithful, optional)

Train a quantile XGBoost (`reg:quantileerror`, q = 0.05) on the cache — features = the
ternary pattern one-hot-encoded as 2N sparse columns, targets = g(κ) — retrained every
+1000 exact solves, prediction clamped below by `max(c_F1·F1, subsetmax)`. Worth it only
if the `settled/censored` counters show the training-free bound pruning too little, or the
false-prune sampler (§6.5) shows `c_F1 = 0.8` pruning too much; the Anaheim measurement
(§3.2) suggests neither is likely.

### 6.5 False-prune measurement

Port the paper's metric-neutral sampler: with probability `p_log` store
`(genome, cutoff)` of a censored offspring without touching cache or counters; a post-hoc
script re-evaluates the sample exactly and reports the false-prune rate with a Wilson CI.
`prune_margin_frac` is the knob if the rate matters.

## 7. Seeds (warm starts)

All seeds are phenotypes converted by `encode`.

```
S0  do-nothing
S1  per-asset exact DP on the replayed noise with self-penalty
    tp[k, t] = [0, τ_i(restrict), τ_i(renovate)]  (F1 marginals, constant over t)
    → under F1 the joint problem separates, so this is the F1-optimal joint plan.
    (Travel-free DP is NOT a useful seed: identical assets renovate in lockstep — ana20_mk
    episode 0: 3,026 B vs 254 B for do-nothing.)
S2  sequential greedy construction — the analogue of the paper's weighted-slack
    heuristic, with the per-asset DP as the placement rule and bounded lookups instead
    of exact partial evaluations:
        order assets by their S1 per-asset cost, descending
        X ← zeros
        for i in order:
            lut[k, t] = g_hat( κ_t(X) with asset i set to class k )    # cache / F1 / subset-max, no TAP
            X[:, i] ← perasset_dp(params_i, d_init_i, u[:, i], eps[:, i], H, γ, lut)
S3  tuned heuristic rolled on the replayed noise (`_heuristic_intended`, valuedensity
    with the instance's ht_best_params.json when present)
S4  mutants of S1–S3 up to μ
Settle S0–S3 exactly (they are few; their patterns seed the cache), then run.
```

## 8. Operators

### 8.1 Site selection (the paper's contribution-weighted picks)

`attr_i = discounted maint+risk of asset i (exact) + discounted travel share` where the
travel share of epoch t is `g_hat(κ_t)` split among the closed assets ∝ `τ_i(class)`.
Assets are drawn ∝ shift-to-positive normalised `attr` (uniform fallback), epochs near
the asset's cost mass. Per-epoch travel `g_hat(κ_t)·γ^t` gives the "costliest periods"
used by the desync move.

### 8.2 Mutations (genotype moves; each returns whether the genome changed)

```
shift_start(i, k):     s_k ← s_k ± Geometric(p_shift); earlier with prob s_k/H       # paper: geometric + traffic-based direction rule
add_cycle(i):          insert a cycle at t* = (epoch the simulated trajectory first has
                       d_i ≥ θ·d_fail after the last completion) − Geometric(2);
                       lead ∈ {0, LEAD_MAX} w.p. ½, rep = None                        # replaces "add non-zero action"
remove_cycle(i, k):    drop cycle k (plans must be able to shrink)
n_opt_shuffle:         pick m = min(1 + Geometric(½), #cycles) cycles across assets and
                       permute their start epochs among themselves                     # paper: N_Opt
toggle_lead(i, k):     lead ← 0 if lead > 0 else 1 + Geometric(½) clipped to LEAD_MAX
move_repair(i, k):     rep ← None if set else a uniform epoch in the cycle window;
                       if set and coin: rep ← rep ± Geometric(½) inside the window
desync:                t* ~ ∝ w-weighted travel g_hat(κ_t)·γ^t over epochs           # paper: TrafficBasedMutation
                       i ~ uniform among assets closed at t*; move the cycle containing
                       t* so its closure interval misses t*: earlier w.p. (position in
                       horizon), magnitude Geometric(1 / overlap length)
risk_based(i):         i ~ ∝ risk attribution; the first cycle after the asset's first
                       failure epoch moves one epoch earlier (or add_cycle if none)    # paper: RiskBasedMutation
dp_best_response(i):   i ~ ∝ attr; lut[k, t] = g_hat(κ_t(X) with i in class k);
                       G[i] ← encode(perasset_dp(params_i, …, lut))                   # NEW memetic move = one BCD
                                                                                      # step priced from the cache, no TAP
```

Number of mutations per offspring: `Geometric(½) − 1`, at least 1 when no crossover
was applied; offspring identical to a parent are redrawn (paper's `eliminate_duplicates`).
The DP move is the expensive one (0.1–0.3 s at H = 200) — cap its draw probability or
give it its own bandit arm so the bandit can throttle it.

### 8.3 Crossovers (two children per pair)

```
asset_uniform(A, B):    each asset's cycle list from A or B w.p. ½ (complement to child 2)   # paper: UniformCrossover, gene = asset
asset_guided(A, B):     take asset i from A w.p. attr_B,i / (attr_A,i + attr_B,i)             # paper: CustomCrossover (best-of-breed)
temporal_window(A, B):  m = min(1 + Geometric(½), H) cut points along the horizon;
                        child 1 takes A's cycles whose start lies in even segments and B's
                        in odd segments (per asset, re-sorted; decoder resolves overlaps) # paper: NOptCrossover on the time axis
none(A, B):             copies (mutation-only reproduction)                              # paper: NoCrossover
```

### 8.4 Adaptive operator selection (the paper's decayed counters, exists as `OperatorBandit`)

```
usage[op], success[op] ← prior (e.g. 50)
draw op ∝ success/usage;  usage[op] += 1
after each generation: usage ← τ·usage + 1; success ← τ·success + 1     (τ = 0.9)
credit success[op] += 1 for every operator that produced a SETTLED offspring with
J(child) < min(J(parent A), J(parent B))                                 # single-objective "strict Pareto improvement"
```

## 9. Main loop

```
solve_clairvoyant_ga(env, phase, episode_idx, base_seed, H, budget_s, cfg):
    bank   = ReplayBank(env, phase, episode_idx, base_seed, H)
    f1     = compute_additive_travel_lut(env)                     # 2N exact solves, once per instance
    cache  = PatternCostCache(table, ExactTravel.from_env(env), F1, subset_max=True)
    ev     = PLBEEvaluator(cache, margin=cfg.prune_margin_frac, mode=cfg.plbe_mode)
    P      = seeds(S0..S4) → settle all exactly
    best, stall, gen = min(P), 0, 0
    while elapsed < budget_s·(1 − polish_frac) and stall < cfg.stall_generations:
        O = []
        while len(O) < λ:
            A, B = tournament(P), tournament(P)                    # k = 2, censored carry their bound
            x  = x_bandit.draw(); children = CROSSOVERS[x](A, B, attr_A, attr_B)
            for c in children: apply Geometric(½)−1 (≥1 if x == none) mutations via m_bandit
            drop parent duplicates; O += children
        ev.evaluate_offspring(O, P, μ)                            # §6.2 / §6.3
        P = best μ of settled(P ∪ O)
        credit / decay bandits;  stall = 0 if J(P[0]) < best − ε else stall + 1;  best = J(P[0])
        gen += 1; log(gen, n_settled, n_censored, cache.n_solves, len(cache), best)
    if cfg.polish and time remains:                               # exact coordinate descent from the GA optimum
        X ← bcd(decode(P[0]), lookups built from cache where cached + exact TAP for the rest,
                incremental: rebuild only epochs whose joint pattern changed)
    else: X ← decode(P[0])
    cost, executed = simulate_intended(env, u, eps, d_init, X, H)  # exact, strict TAP gap
    bounds = _lower_bounds(...)                                    # LB0 / LB-cache, unchanged
    return cost, executed, {gen, solves, patterns, settled, censored, seed_costs, bounds}
```

Budget: the block-D convention (`time_budget_s` per episode; 2–8 h today). With PLBE the
expected use is far below that (§11); stop on `stall_generations` (e.g. 200) so cheap
instances finish early.

## 10. Harness integration and config surface

- `ClairvoyantAgent(solver='plbe_ga', ga=GAConfig-like extras)` — same lifecycle as
  today: `on_episode_start` replays the noise and solves, `act` replays the executed
  plan; `step_metrics` adds `ga_generations, ga_solves, ga_patterns, ga_censored,
  seed_dp_cost, seed_greedy_cost, seed_heur_cost` next to `clairvoyant_cost, lb, gap`.
  No env held between episodes (pickles small for `n_workers=16`).
- The pattern cache lives on the worker process and persists across the episodes it
  runs (patterns recur across episodes of the same instance).
- New extras (validated like `GAConfig.extra_keys()`): `plbe_mode ∈ {ep, le}`,
  `prune_margin_frac`, `use_subset_max_bound`, `use_quantile_surrogate`,
  `pop_size (μ = λ)`, `stall_generations`, `polish_frac`, `genotype ∈ {cycles, intent}`,
  `lead_max`, `seed_set`, `false_prune_log_prob`.
- Registry: the eight `exp3_<inst>_clairvoyant.json` configs gain
  `agent.extra.solver = 'plbe_ga'` (block D re-run keeps its run names; delete the old
  run dirs on Snellius first — the evaluator resumes complete runs).

## 11. Cost model and expected gain over BCD

Per generation (λ = 32, H = 200, N = 150): decode + simulate ≈ 5 ms per individual
(numpy over (1, N) per epoch) ≈ 0.2 s; bounds = one F1 batch + a subset-max scan over
the cached set (chunked broadcast, ≪ sim); exact TAP solves only for PLBE-surviving
uncached patterns at 80–200 ms each. The number of *distinct* patterns a population
visits is what matters: plans have ~3 simultaneous closures, offspring share most of
their structure with their parents, and the cache is global — the paper observed
new-pattern demand collapsing after the first generations (13,000 generations in 24 h on
SF-76 against 153 for the exact control). Expectation here: 10²–10³ solves in the first
generations, ~0 later, i.e. 10³–10⁴ exact solves per episode against 10⁵ per BCD sweep.
The DP-best-response move is the only other non-trivial cost (0.1–0.3 s per draw).

## 12. What the result is, and is not

- The GA optimum (plus optional BCD polish) is a **perfect-information heuristic
  solution** = an upper bound on the clairvoyant optimum, like BCD today, but reachable
  at far lower TAP cost and with an explicit convergence criterion instead of a
  2-sweep budget stop.
- The **certified floor** is unchanged (LB0 / LB-cache, 84–99 % loose). A floor worth
  citing needs a pairwise-interaction travel table plus an LP/MILP relaxation (or the
  paper's branch-and-bound with sound bounds on a per-instance pairwise model) — a
  separate build; PLBE's cache is the natural place to collect the pairwise data.
- Pruning soundness is empirical (F1 optimism, monotonicity); the false-prune
  sampler (§6.5) quantifies it per instance, as the paper did.

## 13. Build plan, reuse map, tests, open decisions

Reuse map (`agents/ga/`): `patterns.py` (cache, bounds) as is; `evaluator.py` as is
(+ `le` mode); `operators.py` bandit and intent-matrix operators as the fallback
genotype; `simulate.py` + `ReplayBank` (S = 1, markov branch); `seed.py`
(`build_dp_seed` with replayed instead of certainty-equivalent noise); `agent.py` loop
minus the re-optimisation schedule. From `agents/clairvoyant.py`: `replay_episode_noise`,
`perasset_dp` (markov-aware), `_renovation_completion`, `simulate_intended`, `_bcd`
(polish), `_lower_bounds`.

Phases:
1. **Clairvoyant mode on the existing intent-matrix genotype** (≈ 1–2 days): `ReplayBank`
   + markov branch in `simulate_batch`; `solver='plbe_ga'` in `ClairvoyantAgent`; seeds
   S0–S3; `dp_best_response` mutation; stall stop; LB reporting; false-prune sampler.
   Acceptance: on ana20 / ana20_mk episode 0 the GA beats 2-sweep BCD at equal or lower
   TAP count, and `simulate_intended` of its plan reproduces the reported cost.
2. **Cycle genotype and its operators** (§4, §8) behind `genotype='cycles'`, A/B against
   phase 1 on the same episodes.
3. **Quantile surrogate estimator** (§6.4) only if the censored fraction is low.
4. Re-run block D with the winner; compare against the R5/CV_T/TS_T rows of
   `results/exp3/summary.csv`.

Tests to write: replay simulator == `simulate_intended` (Gamma and markov, all four
actions, off-grid repairs); decode∘encode identity on DP plans; PLBE prunes without
solving when the bound already exceeds the cutoff and never censors a plan that would
have survived (small instance, brute-force check); floor property on the small markov
env (cost ≤ do-nothing ≤ reactive, plan replays faithfully); determinism at fixed seed.

Open decisions for Robbert: (a) genotype — build the cycle list (phase 2) or stay on the
intent matrix; (b) `plbe_mode` default (`ep` = paper's elimination pruning); (c) budget
policy — keep `time_budget_s` per episode or switch to `stall_generations`; (d) whether
the DP move is a bandit arm or a fixed-probability memetic step; (e) whether the
quantile-XGBoost estimator is worth its retraining cost on Anaheim.

---

Appendix — Anaheim bound check (ana80, N = 80, 160 random closure patterns with
m ∈ {2,3,4,6} closures, 30 % restricted / 70 % renovating; exact = `ExactTravel`
(FastTAP), F1 = `AdditiveTravel` from `compute_additive_travel_lut`; both re-solved at
TAP relative gaps 1e-3 and 1e-4; scratch script `f1_tolerance_check.py`, 2026-09-08).

| gap | m | exact/F1 median | p10 | p90 | frac F1 > exact | frac F1 > 1.2·exact |
|---|---|---|---|---|---|---|
| 1e-3 | 2 | 1.00 | 0.92 | 1.16 | 0.33 | 0.05 |
| 1e-3 | 3 | 1.00 | 0.86 | 1.08 | 0.35 | 0.07 |
| 1e-3 | 4 | 1.00 | 0.88 | 1.12 | 0.40 | 0.10 |
| 1e-3 | 6 | 1.00 | 0.76 | 1.05 | 0.30 | 0.12 |
| 1e-4 | 2 | 1.02 | 0.99 | 1.17 | 0.17 | 0.05 |
| 1e-4 | 3 | 1.00 | 0.93 | 1.09 | 0.20 | 0.03 |
| 1e-4 | 4 | 1.00 | 0.86 | 1.11 | 0.35 | 0.05 |
| 1e-4 | 6 | 1.00 | 0.92 | 1.02 | 0.40 | 0.07 |

Tolerance noise: per-pattern exact g moves 0.4 % (median) / 3.9 % (p90) between the two
gaps; single-closure LUT entries 3.8 % (median). Monotonicity (adding one renovation
closure never lowers g): 0/60 violations at both gaps. Median exact pattern cost 3.1 M
per epoch. Timing: 380 solves in 74 s at 1e-3, 168 s at 1e-4.
