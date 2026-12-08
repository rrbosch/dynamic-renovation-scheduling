# Belief mode — analytic expected-cost evaluation for the receding-horizon GA planner

> **Naming (D25, 2026-10-18):** this evaluation mode is called *analytical* in code and configs (`mode='analytical'`, module `agents/ga/analytical.py`); it was called *belief* until then and the alias is still accepted. In the text below, "belief" denotes the probability distribution over an asset's hidden future condition that the analytical expectation is taken over. No certainty-equivalent path is used anywhere in this mode: the constructive seeds and the coordinate-descent proposals come from the analytical per-asset DP (`analytical_dp.py`).


> **Status (2026-09-15): BUILT** as `agents/ga` `mode='analytical'` (`agents/ga/belief.py`,
> `GAConfig.analytical_repair_bins`, default 16), tests `tests/test_ga.py::test_belief_*`,
> `test_gamma_repair_atoms_*`, `test_agent_belief_mode`. Owned by the static-vs-dynamic
> synthesis paper (`Papers\GA RL synthesis paper\`, decisions D13–D15 there); it is not an
> RL-paper arm and touches no RL-agent code.

## 0. Why

The synthesis paper's static method is the receding-horizon GA of `DESIGN.md`, but its
Section 3 evaluates a fixed schedule under the *belief* over the hidden condition
(POMDP adaptation: analytic belief propagation, no rollouts). The SAA fitness of
`mode='saa'` is a Monte Carlo estimate of the same expectation: noisy near ties (which
selection and the PLBE cutoff live on), an `n` schedule to tune, and — as noted in
`CLAIRVOYANT_DESIGN.md` — a break of the deterministic-fitness contract PLBE was written
for. Belief mode computes the expectation exactly (up to a repair re-binning that is
exact at α = 0), restoring that contract. SAA stays as the validation arm: at
`det_blend = 0` and large `n` the two fitness values must agree (tested against the env's
own dynamics, not against `simulate_batch`, because the latter ignores `det_blend`).

## 1. Precondition and the structural fact that makes it cheap

**Deterministic renovation durations** (every `sigma_h == 0`; synthesis decision D15).
Then, for a fixed intent plan `X ∈ {0,1,2,3}^{H×N}` from a known root state:

* feasibility never depends on `d` (only on the `h`/`ℓ`/`r` latches), so the executed
  actions, the `(h, ℓ, r)` trajectory and the closure pattern `κ_t` are **deterministic**
  — travel is `Σ_t γ^t g(κ_t)` with one pattern per epoch, priced through the global
  pattern cache and PLBE exactly as in clairvoyant mode; construction cost is exact;
* failures never close roads, so **degradation uncertainty enters only the risk term**.
  Assets are independent given the plan.

Consequences: unique traffic patterns per epoch per plan = 1 (identical to SAA — the `n`
scenarios of SAA only ever averaged the risk term); the expected risk is a per-asset
one-dimensional computation. When duration noise is reintroduced later, the per-asset
class marginals become non-degenerate and the travel term needs the product-of-marginals
scenario enumeration of the paper's D5 (roughly 4–16 patterns per epoch at duration CV
0.2); the machinery below is unchanged.

**Random durations (BUILT 2026-10-26, synthesis D29; `agents/ga/analytical_random.py`).**
`simulate_analytical` dispatches to it whenever an effective sigma_h (× (1 − det_blend) on the
Wiener paths) is positive.
- **Why it stays exact.** While an asset renovates, every intent is projected out and its condition is
  frozen, so the completion time has a plan-independent law `f(m)` (`env/renovation.py::progress_pmf`,
  from h = 1 and from the root's h0). A completion resets the asset completely.
- **Per column, entry masses.** The entry mass at each renovate gene and the completion masses `q[s]`
  come from one pass over the genes.
- **Per column, segments.** Each free branch's construction + risk is a segment from a fresh start,
  priced by a kernel refactored from §2's recursion. It is memoised per asset by the offsets of the
  first repair / first restrict and the segment length.
- **Per column, class marginals.** Renovating via survival sums; restricted via difference arrays.
- **Travel.** The joint pattern per epoch is the product of the marginals, enumerated best first to
  covered mass 1 − `analytical_pattern_eps` or `analytical_pattern_cap` patterns, and renormalised
  (weights stay linear).
- **Proposals.** `AnalyticalProposer` runs a DP over renovate-gene epochs with the completion pmf.
  CD / seeds price their LUTs against the other assets' class marginals
  (`seed.asset_penalty_lut_marg`).
- **Tests** (`tests/test_duration_axis.py`): Monte Carlo agreement of cost, class marginals and pattern
  weights; the σ = 0 run of the new path equals the code below to 1e-9.

## 2. The risk term through the failure counter

Env semantics (`InfraEnv.maint_risk_cost`, `stochastic_transition`): risk at pre-decision
epoch `k` is `risk_base·L_i·dt · nf_k · 1{d_k ≥ d_fail} · 1{h_k = 0}`; after the
transition `nf ← nf + 1` if still failed (and free), else `0`. Define

    R_k := E[ nf_k · 1{failed_k} ]          (per asset; the epoch's expected risk / unit)

A **segment** is a maximal stretch during which `d` is not reset: it starts at the root,
at a renovation completion (`d ← 0`, `nf ← 0`), or at a repair (`d ← max(0, d − δ)`).
Within a segment `d` is monotone, so failure is absorbing and

    R_k = Σ_{j=s+1}^{k} P(d_j ≥ d_fail)  +  carry_s,                       (1)

where `s` is the segment's start epoch and the carry is the failure count inherited from
before the reset that survives it:

| segment start | carry |
|---|---|
| observed root | `nf_root · 1{d_root ≥ d_fail, h_root = 0}` (a failed root stays failed) |
| renovation completion | 0 |
| repair at epoch `s` | `R_s · P(failed_{s+1} \| failed_s, repaired)` |

Derivation of the repair row: `nf_{s+1} = nf_s + 1` iff failed after the transition, so
`E[nf_{s+1} 1{failed_{s+1}}] = E[nf_s 1{failed_s} 1{failed_{s+1}}] + P(failed_{s+1})`; for
`d_fail = 1` every failed pre-repair condition is exactly 1 (the env clamps), so the
re-failure event is independent of `nf_s` and the first term is `R_s · P(refail)`. For
`d_fail < 1` the same expression is used with the re-failure probability conditioned on
the failed part of the belief — an approximation that ignores the `nf`–`d` correlation
(irrelevant for the instance suite, where `d_fail = 1`). Under renovation `R = 0`.

Everything therefore reduces to the per-asset **failure probabilities** `P(d_j ≥ d_fail)`
within a segment and the **post-repair law** of `d`.

## 3. Gamma family (with the α blend)

Sufficient statistic (paper D8): within a segment starting at value `x` the condition is
`x + S` with `S = Σ_epochs ΔG`, `ΔG ~ Gamma(α_i(ℓ)·dt, β_i)`; so `S ~ Gamma(A, β)` with
`A = a0·(#unrestricted epochs) + a1·(#restricted epochs)` — the code accumulates `A`
per (individual, asset) as epochs pass, using the post-decision `ℓ`.

Curriculum blend `det_blend = 1 − α` (`env/degradation.py::gamma_step`): the epoch
increment is `α·ΔG + (1−α)·a/β`, so over a segment `S = α·Gamma(A, β) + (1−α)·A/β` and

    P(d_j ≥ d_fail) = Q(A, β·(d_fail − x − (1−α)A/β)/α)     (regularised upper gamma),

`= 1{x + A/β ≥ d_fail}` at α = 0. One `gammaincc` call per (individual, asset, atom,
epoch), evaluated only on atoms with positive mass and assets not under renovation.

**Belief representation.** A segment belief is a set of atoms `(x_q, w_q)` plus the shared
`A`. Normally one atom (point mass at the segment-start value: the observed root, or 0
after a completion). **Repair** (once per cycle, so a re-binned belief is never re-binned
again before the next completion) maps the segment law to `Q = M + 2` atoms:

* point mass at 0: `P(d_pre ≤ δ)`;
* `M` bins on `(0, 1−δ)`: mass `P(edge_m < d_pre − δ ≤ edge_{m+1})` computed exactly from
  the gamma CDF (`gammainc`), located at the bin's **conditional mean**, obtained from the
  identity `E[G; G ≤ z] = (A/β)·F_{A+1}(z)` — so the mixture mean is exact and the α = 0
  case (a step-function CDF) reproduces the exact image `max(0, min(1, x + A/β) − δ)`;
* point mass at `1 − δ`: `P(d_pre ≥ 1)` (the clamp).

The re-failure probability for the carry uses the atoms that originate from a failed
pre-repair state (`x' ≥ d_fail − δ`): `Σ w' · P(one-epoch increment ≥ d_fail − x') / Σ w'`;
for `d_fail = 1` this is the single atom at `1 − δ` and the term is exact.

**Measured cost** (laptop, B = 24 random plans, N = 20, H = 188, `analytical_repair_bins = 16`):
≈ 0.2 s per generation with repairs in the plans, ≈ 0.08 s without — about 8 ms per plan
evaluation, dominated by the `gammaincc` calls over the post-repair atoms and the
per-epoch `np.unique` of closure patterns. The SAA batch simulator at n = 200 scenarios
takes 7–10 s per generation on the same plans (its Gamma inverse-CDF bank included) and
still carries sampling noise; the two agree to 0.04 % (Gamma) / 0.13 % (markov) in mean
cost. Bin-count sensitivity (max relative deviation of the plan cost from 96 bins): 48 →
2e-6, 24 → 8e-6, 16 → 2e-5, 8 → 8e-5; the default 16 keeps the discretisation two orders
below any cost difference selection can act on.

## 4. Markov family (`det_blend = 0`)

> 2026-09-26: the chain is a per-asset hazard table (`env.degradation.markov_hazard_table`;
> hazards uniform / escalating / geometric), and the synthesis paper's Markov α knob is the
> **state count K** at a fixed normalized hazard curve (D18) — so this exact-grid mode covers
> the whole α ladder and the blended-chain caveat below is moot for the experiments.

The belief is a probability vector on the asset's **exact reachable condition set**
(`agents.clairvoyant._markov_grid`: the 1/K grid, the root value, the one-repair images,
closed under the advance-with-snap step). Two transition matrices per asset (`ℓ = 0/1`,
advance probability from `agents.clairvoyant._markov_pc`, mirroring
`env.degradation.markov_degrade_step`), a repair permutation matrix, a zero bin, a failed
mask (`d ≥ d_fail`). Propagation is one `einsum` per epoch over `(B, N, G, G)` with `G ≤
~15`; frozen under renovation; reset to the zero bin at completion. Exact.

The blended chain (`0 < det_blend < 1`) adds fractional, state-dependent deterministic
increments (`p(d)·/K`), so the reachable set is no longer small and path-independent;
`check_analytical_preconditions` raises `NotImplementedError`. Options if the α sweep needs
markov twins between the endpoints: a fine grid (`K·m` bins) with a two-point kernel, or
restricting markov sweeps to α ∈ {0, 1} (α = 0 = deterministic point path, cheap to add).

## 5. Harness integration

Identical to `mode='saa'` (`GAPlannerAgent.act`: lazy first round, re-optimization every
`reopt_every` epochs with the budget schedule of `budget.py`, warm-started elites, the
constructive seeds planned on the certainty-equivalent path). Differences: no
`ScenarioBank` is built, `n_cur = 1`, the `n_min/n_max` schedule is skipped, `Individual.
n_eval = 1` so `fitness = E[maint + risk] + travel`, and `step_metrics['ga_mode'] =
'analytical'`. `on_episode_start` runs `check_analytical_preconditions(env.config)`.

**Root observation.** At every optimization round the belief is initialised at the
*observed* root (`root.d` as a point mass, `root.n_fail` as the counter). The paper's
"no inspections" decision (D2) therefore governs only the open-loop horizon of one plan;
whether the static planner should instead carry its belief across rounds unobserved is
an open question logged in the synthesis paper's `status.md`.

## 6. Validation (tests)

* `test_belief_patterns_match_simulator` — pattern weights bit-equal to the SAA batch
  simulator's (deterministic closure trajectory), both families.
* `test_belief_expected_cost_matches_monte_carlo` — expected maint+risk within 4 standard
  errors of a 1,500-path Monte Carlo through the env's pure methods, for gamma at
  `det_blend ∈ {0, 0.5}` and markov, on a root/genome that exercises the failed-root carry,
  a repair of a failed asset, a mid-cycle repair, projected-out infeasible intents and a
  root under renovation.
* `test_belief_deterministic_blend_is_exact` — at `det_blend = 1` the evaluator reproduces
  the noise-free env path to 1e-9.
* `test_gamma_repair_atoms_mass_and_mean` — re-binning conserves mass and the exact mean
  (quadrature reference), and is an exact image at α = 0.
* `test_belief_preconditions`, `test_agent_belief_mode` — guards, harness protocol,
  re-optimization, bit-reproducibility, both families.

## 7. Open items

1. Markov twins at `0 < det_blend < 1` (§4).
2. `d_fail < 1` carry approximation (§2) — exact for the suite as configured.
3. ~~Evaluation-time `det_blend`~~ — **done 2026-09-20 (composition rule, user-approved):**
   the instance JSON key `det_blend` is the environment's TRUE blend (loader →
   `EnvConfig.det_blend`); the PPO curriculum ladder composes on top of it with rung blends
   `b + (1−b)(1 − i/(r−1))`, from 1 down to `b`, and `PPOTrainer.evaluate` asserts equality
   with `b` instead of 0. Legacy behaviour (b = 0) is unchanged; tests
   `tests/test_det_blend.py::test_ladder_*`, `test_instance_det_blend_*`,
   `test_evaluate_runs_at_instance_blend_*`. This evaluator reads the same field, so it
   propagates the true blend automatically.
4. Duration uncertainty (σ_h > 0): per-asset class marginals + product enumeration with a
   cap on the travel side; the risk machinery here is unaffected. BUILT 2026-10-26 (§1, D29).

## Validation on the evaluation harness (syn1, 2026-10-12)

The static arm's open-loop plan (identical executed actions in all 50 shared-CRN episodes)
re-evaluated with `simulate_analytical` + exact travel at the env's strict TAP tolerance matches the
realized 50-episode mean: maint+risk +0.3 / +0.1 / +0.5 % (gamma cv50, markov cv50, gamma cv05;
inside the sampling error), travel exact. The search-time fitness uses `search_tap_rel_gap`
(0.01), which overstates travel by 5–7 % on ana20 — a common offset for all candidates, so
the ranking is unaffected, but planned costs are not comparable with realized ones.

## Coordinate descent on the belief (2026-10-14)

`coord.coordinate_descent` uses `simulate_analytical` as the acceptance oracle: a candidate column
(a CE per-asset DP solution) is accepted only if the plan's expected cost under the belief,
with exact travel for its closure patterns, decreases. The DP's own objective is certainty-
equivalent (one quantile path), so proposals can be late at high CV; several `cd_quantiles`
widen the proposal set and the belief acceptance keeps the step monotone.
