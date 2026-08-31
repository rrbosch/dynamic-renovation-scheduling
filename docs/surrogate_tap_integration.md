# Integrating a Traffic Surrogate into the RL Agents — Brainstorm & Design Report

*2026-07-13. Companion to the prior surrogate paper: Bosch, van Heeswijk, Rogetzer, Mes,
"Machine Learning Predictions for Traffic Equilibria in Road Renovation Scheduling"
(arXiv:2506.05933) — XGBoost surrogate predicting network-wide congestion from closure
one-hots + engineered features, trained under an online-learning regime, ~11% MAPE.*

---

## 0. TL;DR

The surrogate is best framed **not** as classic model-based RL (the dynamics here are cheap
and known) but as **multi-fidelity metamodeling of one expensive, deterministic cost
component**: `C_travel(s_post) = g(κ(s_post))`, where `κ` maps the post-decision state to a
**ternary per-asset closure configuration** (nominal / restricted / renovating). That framing
gives clean, defensible integration patterns per algorithm:

| Algorithm | Where TAP hurts | Surrogate integration | Literature anchor |
|---|---|---|---|
| **ADP / DQN** | `travel_cost()` per candidate in the local search (~10²–10³ TAP calls/decision) | surrogate-in-search + **exact-commit** (env.step stays exact); batched surrogate predict per sweep; surrogate congestion **features into the VFA** | surrogate-assisted optimization / model management (Jin); basis functions in ADP (Powell); successor features (Barreto et al.) |
| **DCL / MC-rollout** | `immediate_cost()` per rollout step in the oracle (~10⁴–10⁶ TAP calls/decision) | surrogate rollouts + **multi-fidelity Sequential Halving** (cheap rounds → exact finals); **two-level control-variate (MLMC) Q estimator**; CRN pairing makes common surrogate bias cancel | multi-fidelity best-arm identification (Poiani et al.); MLMC (Giles); rollout (Bertsekas); DCL (Temizöz et al.) |
| **PPO** | TAP once per env.step during training (mild on Sioux Falls, dominant on Amsterdam-scale) | surrogate as **training-time reward model** slotted into the existing curriculum: additive-LUT → surrogate → exact fine-tune; on-policy online refresh | multi-fidelity simulators (Cutler et al.); MBPO-style model bias control (Janner et al.); the prior paper's own online-learning framing |
| **All** | value functions must rediscover the congestion map from raw 5N state (issue 2) | ĝ(κ) + additive-LUT sum + concurrency counts as **engineered value/critic features**; quantile surrogate for the heavy congestion tail | cost-function decomposition, distributional features |

**Adopted design decisions** (§4.0, §8): the surrogate is trained **on-policy** — no
train-then-deploy split; it refits every so often on all F3-level labels accumulated so far.
First implementation wave (roadmap step 2): ADP surrogate-in-search + exact-commit (no
pre-commit F3 verification), the PPO F3-warmstart → F2-train → F3-finetune curriculum, and
DCL surrogate rollouts with much larger simulation budgets. DQN and MC-rollout are parked;
everything else in this report is a step-3 refinement or step-4 scaling work.

Three honest caveats shape the whole design (§7): on Sioux Falls FastTAP costs ~0.14 ms/solve
with an LRU cache, so a *per-call* XGBoost surrogate is **not** faster there — the SF-scale wins
are **batching** (one predict for hundreds of candidates), **rollout volume** (DCL), and
**value-function features**; the raw wall-clock story is the **Amsterdam-scale** argument.
Ranking quality, not MAPE, is the metric that matters. And any surrogate inside the decision
loop invites **model exploitation**, so every design keeps an exact-fidelity anchor.

---

## 1. Starting point

### 1.1 What the prior paper provides

- **Predictor**: XGBoost (beat linear/probabilistic/neural alternatives) mapping
  *which roads are simultaneously closed/renovated* → *network-wide congestion*.
- **Inputs**: one-hot closure encodings + engineered traffic features + heuristic
  approximations (i.e., cheap additive/marginal estimates fed as features).
- **Training regime**: online learning — data arrives progressively as simulations run.
- **Accuracy**: ~11% MAPE on congestion; quantile (Pinball) losses evaluated → the model
  family supports **quantile prediction**, not just the mean.

This maps almost one-to-one onto this codebase's need. Crucially, the paper predicts the
**scalar network-wide congestion**, not per-edge flows — see design axis A (§2.2).

### 1.2 Where TAP actually burns compute here

Every TAP call flows through `env.tap_fn.solve(caps)`; `caps` is fully determined by the
ternary closure config `κ(s_post) ∈ {nominal, restricted (η_load), renovating (η_ren)}^N`
(renovation dominates restriction on overlap). Call sites, per training run:

| # | Call site | Volume | Fidelity need |
|---|---|---|---|
| C1 | `env.step()` — committed transition | 1 / epoch | **exact** (realized costs, logging, eval) |
| C2 | `env.travel_cost(s_post)` inside `LocalSearchGenerator._batch_q` / `SequentialGenerator` | ~3N candidates × sweeps / decision → 10²–10³ / decision | ranking-preserving |
| C3 | `env.immediate_cost()` inside `MonteCarloRolloutAgent._single_rollout` (DCL oracle, MC-rollout) | candidates × rollouts × horizon → **10⁴–10⁶ / decision** | ranking-preserving, paired |
| C4 | PPO / heuristic episode collection (via C1) | T+tail / episode | distribution-preserving |
| C5 | Clairvoyant travel LUTs | offline, bounded | exact (keep) |

The `_BoundedCache` (10k LRU) absorbs repeats, but the reachable config space is 3^N
(N=20 → 3.5·10⁹), and rollouts under varying closure timings churn through fresh configs.
**C3 ≫ C2 ≫ C4** is the pain ordering — which is exactly the order in which the surrogate
should be deployed.

### 1.3 What already exists in the code (anchor points)

- **`env/surrogate.py — SurrogateTAP`**: XGBoost stub implementing the `TAPSolver` protocol,
  but predicting **per-edge flows** from *binary* closure masks (renovation only), with an
  exact-solution cache and the sensible rule "never cache predictions as truth". Needs
  upgrading (ternary input, scalar output — §2.2), but the drop-in slot exists.
- **`env.mdp._additive_travel`** + `compute_additive_travel_lut`: the naive-additive travel
  mode (sum of single-closure marginals; PPO curriculum item 4). This is *precisely* the
  "heuristic approximation" feature class from the prior paper → reuse it as a **surrogate
  input feature** and as fidelity level 1 in the curriculum.
- **`NullTAP`** (fidelity level 0), `tap_backend` config switch, bounded caches.
- **Stateless phase-keyed noise / CRN** (`rollout_noise`, paired evaluation): rollout noise
  keys do not involve the TAP backend, so the *same exogenous scenario* can be replayed at
  *either fidelity* — the enabler for paired multi-fidelity estimators (§3.4).
- **`agents/rollout.py`** already has Sequential Halving + Wilcoxon adaptive budgeting —
  the natural skeleton for multi-fidelity budget allocation.

A natural fidelity ladder emerges:

```
F0  NullTAP            (free, zero signal)
F1  additive LUT       (O(N) sum, no synergy)
F2  XGBoost surrogate  (batched ~µs/row, learns the super-additive synergy)
F3  FastTAP            (exact; ~0.14 ms on Sioux Falls, seconds+ on Amsterdam-scale)
```

---

## 2. Theoretical framing

### 2.1 What kind of "model" is this?

In the MDP, everything except `C_travel` is analytically cheap: Gamma degradation, Wiener
renovation, `c_maint`, `c_risk` are closed-form. The expensive object is a **known,
deterministic, action-dependent function** `g: κ → extra vehicle-hours` evaluated by an
equilibrium solver. So this is **not** the Dyna/MBPO setting of learning unknown stochastic
dynamics (Sutton 1990; Janner et al. 2019). It is **simulation metamodeling** (Kleijnen 2009;
Barton & Meckesheimer 2006) / **surrogate-assisted optimization** (Jin 2011) / **multi-fidelity
model management** (Peherstorfer, Willcox & Gunzburger 2018) *embedded inside* RL loops.

This distinction is worth making explicitly in the paper, because it buys three things:

1. **Determinism** — the surrogate replaces a deterministic map, so it consumes no
   randomness: CRN pairing, phase-keyed noise, seeded reproducibility are all untouched.
2. **Verifiability** — any surrogate evaluation can be spot-checked against F3 at known cost;
   "exact-commit" anchors (§4) bound the damage of surrogate error.
3. **Compositionality** — because cost is additive (`C = c_maint + c_risk + c_travel`) and
   only the travel term is approximated, error analysis localizes: the surrogate can only
   mis-rank candidates whose *travel-cost difference* is smaller than its *action-sensitive*
   error (state-common bias cancels in comparisons — §3.4).

Yet once the agent optimizes against the surrogate, it inherits the classic MBRL failure
mode: **model exploitation** — the policy drifts to closure patterns where the surrogate
happens to underpredict congestion (Janner et al. 2019). All designs below therefore keep an
exact anchor in the loop and refresh the surrogate on-policy (DAgger-flavoured; Ross et al.
2011 — and literally the online-learning regime of the prior paper).

### 2.2 Design axis A — what the surrogate predicts

**Default (A2): scalar congestion** (the prior paper's choice): predict total system
travel time `Σ f·τ` (or directly the extra vehicle-hours over `B_travel`). One output,
matches the only quantity the MDP consumes, avoids BPR error amplification (see A1),
trivially batched, and reuses the published model design. Implement as a *travel-cost model*
hook (generalizing `_additive_travel`) rather than a `TAPSolver`, since it cannot return
flows. (Flow-consuming heuristics — `NetConcurrencyAgent` etc. — keep the exact solver.)

Optional extras on top of the A2 default:

**(A1) Per-edge flows** (current `SurrogateTAP` stub): drop-in `TAPSolver`, everything
downstream (BPR times, extra-vehicle-hours) recomputed exactly. *Problem*: `C_travel` pushes
flow errors through BPR with ν = 4 — near capacity, `τ ∝ (f/c)⁴`, so an 11% flow error can
become a ≫11% cost error, precisely on the congested links that carry the synergy signal.
Only worth revisiting if flow-consuming components must also run at F2.

**(A3) Residual on the additive LUT**: predict
`g(κ) − Σᵢ marginal(κᵢ)` — the **super-additive synergy correction** — with the additive sum
supplied as an input feature. The base captures the trivial part; XGBoost spends its capacity
on the interaction structure, which is exactly what makes this instance interesting
(memory: the clairvoyant↔reactive gap is *driven by synergy*). This is the "heuristic
approximation as feature" idea from the prior paper, sharpened into residual learning.

**(A4) Quantile heads** (from the paper's Pinball-loss evaluation): predict e.g.
{q10, q50, q90} of congestion across demand scenarios, or simply keep quantile ensembles as
an uncertainty proxy. Two uses: pessimistic screening (§3.4) and heavy-tail-aware value
features (§2.5). Note that in the current MDP, TAP given κ is deterministic — quantiles are
only meaningful once OD demand becomes scenario-based; flag as an extension.

**Input featurization** for all variants: ternary one-hot per asset (2N binary columns
suffice: `under_ren`, `under_restrict∧¬ren`), plus engineered features — additive-LUT sum,
count of concurrent closures, sum of closed-link baseline volumes/capacities, max single
marginal, cut-proximity features if desired. Small, discrete, permutation-structured input —
the regime where XGBoost won in the prior paper.

**Pre-RL feature-set optimization.** Before any RL agent touches the surrogate, run a short
offline feature-selection study *on this featurization*: define nested feature groups
(G0 ternary one-hots only; G1 +additive-LUT sum / A3 residual base; G2 +concurrency &
volume/capacity aggregates; G3 +network-topology extras), fit each on the same label budget,
and select by **pairwise ranking accuracy on held-out search-distribution candidate sets**
(the metric that matters — §2.5), not MAPE/r². This needs only TAP labels and no RL runs, so
it is cheap, and it fixes the surrogate design once before the (expensive) per-algorithm
experiments — mirroring the model-comparison methodology of the prior paper. It is the first
gate in the roadmap (§8, Phase A).

### 2.3 Design axis B — where the surrogate sits (integration points)

- **I1 Search**: replace `travel_cost` inside action generators (C2). Decision-time only.
- **I2 Rollout oracle**: replace `immediate_cost`'s travel term inside `_single_rollout` (C3).
- **I3 Training-time reward**: replace TAP in `env.step` during *training* episodes (C4),
  keeping exact TAP for evaluation.
- **I4 Value-function features**: feed surrogate outputs into `ValueFn` / critics — no TAP
  replaced; attacks issue 2 directly. *Implementation caveat*: this has no config-switch
  path today — `State.features()`, `ValueFn` inputs and `build_policy_input` consume only
  the raw 5N state (+t); no traffic-simulation output is plumbed into any network. I4 is
  therefore a (small but real) code change: a feature-augmentation layer between the state
  and the function approximators, fed by the F2 surrogate (cheap enough for the hot path,
  which F3 would not be — this is *why* I4 only becomes possible once the surrogate exists).
- **I5 Offline structure extraction** (explained in §2.6): approximate the fitted surrogate
  by an explicit *sum of per-asset terms plus pairwise interaction terms*, so that the
  travel part of the action-selection problem gets an algebraic form that combinatorial
  optimizers can exploit — attacks issue 3.

The paper's contribution can be exactly this taxonomy plus its per-algorithm instantiation.

### 2.4 Issue 1 (expensive transitions) → multi-fidelity management patterns

1. **Screen cheap, verify expensive** (I1): evaluate all candidates at F2, re-rank the top-k
   at F3, commit; env.step stays F3. This is "individual-based model management" from
   surrogate-assisted evolutionary computation (Jin 2011) and, statistically, a racing
   procedure (Hoeffding races; Maron & Moore 1994). Regret is bounded by the probability that
   the true best falls outside the surrogate's top-k — measurable offline from logged
   candidate sets.
2. **Two-level control-variate / MLMC estimation** (I2): for rollout Q estimates,
   `E[Q_F3] = E[Q_F2] + E[Q_F3 − Q_F2]`; estimate the first term with many cheap rollouts and
   the correction with a few CRN-paired exact rollouts (Giles 2008; Peherstorfer et al. 2016).
   The existing CRN keying gives *exactly paired* trajectories at both fidelities for free.
3. **Multi-fidelity bandits** (I2): run early Sequential-Halving rounds at F2, final
   round(s) at F3 — multi-fidelity best-arm identification (Poiani et al. 2022; conceptually
   Hyperband, Li et al. 2018; MF bandits, Kandasamy et al. 2016). Minimal code change: the
   fidelity becomes part of the round schedule in `sequential_halving`.
4. **Wholesale substitution with exact fine-tune** (I3): PPO trains on F2 rewards, final
   phase and all evaluation on F3 (multi-fidelity simulator chains; Cutler, Walsh & How 2015;
   recent surrogate-pretraining for RL, arXiv 2605.27556).

### 2.5 Issue 2 (hard-to-approximate future costs) → structure, not just speed

The reason V' struggles (0B screening post-mortems: ADP/PPO collapse; ranking, not r², is
the bottleneck) is that the map from raw 5N state to congestion cost is a sharp, combinatorial,
heavy-tailed function: most states carry near-zero extra travel; concurrent closures on
synergy links produce rare, enormous spikes. A generic MLP/XGBoost VFA must *rediscover the
whole congestion map* from state features before it can even start learning temporal
structure. The surrogate hands it that map:

- **Feature augmentation (I4)** — append to the VFA/critic input, in two tiers:
  - *Static tier* — `ĝ(κ(s))` (current predicted congestion), the additive sum, the residual
    synergy `ĝ − additive`, concurrency counts. One batched surrogate call, ~µs per decision.
  - *Lookahead tier* — **simulated future congestion** `ĝ_{t+1}, …, ĝ_{t+K}`: propagate the
    state forward K epochs under a simple base policy (e.g. the perasset warmstart heuristic)
    and evaluate ĝ at each step — only affordable because propagation runs entirely at F2.
    Two variants: (i) **deterministic drift** — advance `h` by `μ_h·Δt` and `d` by its mean
    increment `Δt/e_fail`, no noise, a single trajectory: cheap enough for the search hot
    path and fully deterministic by construction (the hot-path-safe default); (ii) a small
    **MC average** over a few short F2 rollouts with a dedicated phase-keyed noise stream
    (e.g. phase `"vf_feature"`), reproducible but multiplying per-candidate cost by
    K × n_rollouts — reserve for the VFA *fit* (once per buffer state) rather than for every
    search candidate. These features tell the value function *when* currently-committed
    renovations will overlap — the exact temporal-synergy signal it currently has to infer
    from raw `h` values.

  In ADP terms all of these are **engineered basis functions** (Powell 2011; Bertsekas &
  Tsitsiklis 1996); the VFA then learns mostly *temporal aggregation* of a signal it can
  already see, instead of the signal itself. The static tier is the cheapest, lowest-risk,
  highest-expected-value integration in the whole report; the lookahead tier is its natural
  second step and doubles as a mini-ablation (K = 0, 2, 4, …).
- **Value decomposition / successor-feature view** — write per-step cost as
  `C = w·φ(s,a)` with `φ = (c_maint, c_risk, ĝ(κ(s_post)))` and learn the expected
  discounted feature sums ψ (successor features; Barreto et al. 2017). V splits into an
  interpretable maintenance / risk / congestion decomposition; the congestion head trains on
  a dense, surrogate-computable signal. Also gives the paper a clean ablation axis
  ("which component of cost-to-go is hard?").
- **Heavy tails**: with quantile surrogate heads (A4), feed tail features (q90 − q50) so the
  value function sees *tail risk* of the current closure pattern, not just its mean — a
  distributional-RL-flavoured fix without changing the learning target.
- **Bias cancellation in comparisons**: for *paired* candidate comparisons (Wilcoxon path,
  SH, local search at a fixed root state), any surrogate error component that is common
  across candidates cancels in the difference. Only *action-sensitive* error can flip a
  ranking. Combined with CRN this is a strong argument that 11% MAPE overstates the
  decision-relevant error — and it suggests the right offline metric: **pairwise ranking
  accuracy / Kendall τ on logged candidate sets from the actual search distribution**.

### 2.6 Issue 3 (4^N actions) → indirect and structural

The surrogate does not shrink the action space, but:

- **Indirectly**: at F2, candidate evaluation is ~free and *batched*, so the search can
  afford more sweeps, restarts, larger SH arm sets, and richer neighbourhoods (pairwise
  moves — swap two assets' actions — become affordable, escaping single-asset local optima).
- **Structurally (I5, speculative but paper-worthy)**. In plain terms: an XGBoost surrogate
  is still a black box — to compare two joint actions you must *evaluate* it twice. I5 says:
  approximate the travel cost by an explicit formula,

  `g(κ) ≈ Σᵢ aᵢ(κᵢ) + Σᵢ<ⱼ bᵢⱼ(κᵢ, κⱼ)`,

  where `aᵢ(κᵢ)` is asset *i*'s standalone closure cost (≈ the existing additive LUT) and
  `bᵢⱼ` is the **extra** congestion when *i* and *j* are closed *simultaneously*, beyond the
  sum of their standalone costs — a pairwise synergy table. The coefficients come either from
  fitting this form directly on TAP labels (a regression with 3N + 9·N(N−1)/2 cells, cheap at
  N = 20) or from a functional-ANOVA decomposition of the fitted surrogate (Hooker 2007).
  Why bother: with an explicit linear-plus-pairwise objective, "which subset of assets do I
  renovate this epoch" stops being a black-box search and becomes a **quadratic
  pseudo-Boolean optimization** (Boros & Hammer 2002) — a problem class with strong exact and
  heuristic solvers — so the per-epoch argmin over the 4^N action space can be attacked
  directly instead of by single-asset coordinate descent. Two caveats: the value-function
  term V'(s_post) in Q stays a black box (so I5 helps the *travel* part of the objective, or
  a travel-only pre-screening step), and truncating at pairwise interactions is itself an
  approximation (test triple-closure residuals before trusting it). Even if never used for
  optimization, the fitted `bᵢⱼ` matrix is an interpretable "synergy map" for the paper's
  analysis sections and the `link_synergy.py` narrative.

---

## 3. Per-algorithm integration designs

### 3.1 ADP (`ADPAgent` + LocalSearch/SequentialGenerator + XGBoost/Neural VFA)

**Mechanisms** (1 = adopted step-2 arm; 2–3 = step-3 refinements):

1. **I1 — surrogate-in-search, exact-commit.** In `_batch_q`, compute all candidates'
   `c_travel` with ONE batched surrogate predict (mirroring the existing batched
   `value_fn.predict` — the current per-candidate `env.travel_cost` is the last un-batched
   piece of the Q evaluation). **The adopted step-2 arm commits the F2 argmin directly — no
   F3 verification before committing.** `env.step` remains exact, so buffer transitions, MC
   returns, and logged costs stay ground truth — the surrogate *never contaminates training
   targets* in this design, only the argmin — and the committed solve feeds the on-policy
   label store (§4.0), so exactly the configs the policy favours get relabeled each refit.

   **Step-3 refinement — pre-commit verification.** Cheapest variant: re-rank the top-k
   (k≈3–5) F2 candidates with FastTAP before committing. Adaptive variant — a
   **statistical stopping rule**: rather than always
   verifying k candidates exactly, spend exact calls only until the current best is *probably*
   the true best. Setup: the incumbent a\* is evaluated at F3 (its travel term exact); each
   rival j only at F2, so its true Q differs from Q̂(j) by the surrogate residual
   `e_j = g(κ_j) − ĝ(κ_j)`. Calibrate the residual distribution offline on held-out labels
   (empirical quantiles, or **conformal prediction** for a distribution-free guarantee;
   Angelopoulos & Bates 2023) — ideally *conditionally*, binned by concurrency level, since
   errors are plausibly larger for heavily-closed configs. Then:

   1. Eliminate every rival j with `Q̂(j) − Q_F3(a*) > q_{1−δ/m}(e)` — i.e. even a
      (1−δ/m)-quantile favourable residual couldn't make j beat the incumbent (Bonferroni
      over the m surviving rivals; a one-sided z-test if residuals are ≈ Gaussian with
      validation σ).
   2. If rivals survive, verify the most promising one at F3 (one exact call), swap
      incumbents if it wins, and repeat from 1.
   3. Stop when no rivals survive → `P(selected = true argmin) ≥ 1 − δ` under calibration.

   Two refinements from the ranking-&-selection literature: an **indifference zone** δ_IZ
   (only treat j as a genuine rival if it could beat a\* by more than δ_IZ euros — small
   Q differences are decision-irrelevant here and pruning them slashes exact calls; Kim &
   Nelson 2001), and **OCBA**-style budget allocation if one wants a fixed exact-call budget
   per decision instead of a fixed confidence (Chen et al. 2000). Framed this way, the
   procedure is classical *ranking & selection with unequal-fidelity observations*: F2 gives
   noisy-but-free "observations" (noise = calibrated model error), F3 gives exact ones at a
   price. Expected behaviour: most decisions terminate with 1–2 exact calls (clear winners),
   and the exact budget concentrates automatically on the genuinely close races — exactly
   where surrogate ranking errors would otherwise bite.
2. **I4 — surrogate features into `ValueFn`** (step 3; attacks issue 2, the observed 0B
   failure mode). Extend the feature vector from 5N (+t) with the block from §2.5. Both
   `XGBoostValueFn` and `NeuralValueFn` benefit; the advantage-baseline machinery is
   orthogonal and unchanged.
3. **I5 — pairwise-factored travel model** as an upgraded action generator (step-3+
   research extension).

**Literature frame**: ADP with engineered basis functions (Powell 2011); surrogate-assisted
combinatorial optimization for the embedded argmin (Jin 2011); racing/top-k verification
(Maron & Moore 1994). Framed for the paper: *"the value function learns time, the surrogate
knows space."*

**Code touch points**: `agents/action_gen.py::_batch_q` (batched travel), `agents/fn/value_fn.py`
(feature block, behind a flag `agent.extra.surrogate_features`), `experiments/configs.py`
(wiring + surrogate artifact path), new `env/travel_model.py` (§4).

### 3.2 DQN (`DQNAgent`, shared action generators) — parked (roadmap step 2 skips it)

Everything in §3.1 items 1–2 applies verbatim (the action generators are shared), so DQN
inherits the ADP integration for free whenever it is revived. One
DQN-specific subtlety: the TD target `cost + γ·V(s_next; θ_prev)` uses the *realized* cost
from `env.step` — exact under exact-commit — so the surrogate again only affects action
selection and features, not targets. DQN's known weakness here (bootstrapping through a
weak V on pre-decision states) makes the I4 feature block, if anything, more important than
for ADP.

### 3.3 PPO (`agents/ppo.py` + PPOTrainer)

**Mechanism — I3 as a curriculum fidelity rung** (adopted step-2 arm):

```
Phase 0: heuristic warmstart at F3   (heuristic episodes on the exact env: seed the
                                      on-policy label store with on-distribution F3 labels —
                                      the surrogate's first refit — and behaviour-clone the
                                      actor from the same episodes)
Phase 1: PPO trains normally at F2   (surrogate reward; fresh F3 labels come from the
                                      demand-driven exact-labeling rule of §4.0 — the
                                      surrogate tracks its most-requested configs and a
                                      deterministic x/y/z rule labels them at F3 — so the
                                      refit loop keeps tracking the policy)
Phase 2: F3 exact fine-tune          (short; corrects residual model bias)
Eval:    always F3, post-mortem      (paired CRN eval untouched — the surrogate is
                                      deterministic and consumes no noise; eval solves never
                                      enter the label store, §4 rule 1)
```

**Implementation status**: the curriculum machinery already exists —
`training/ppo_trainer.py` implements Phase 0 heuristic **behavioral cloning** of the actor
(`curriculum_phase0_mode: "bc"`, `PPOAgent.update_bc`; a weaker PPO-on-heuristic-trajectories
imitation mode also exists), Phase 1 on a `curriculum_env` with plateau-based dynamic exit
plus force-graduation caps, and Phase 2 on the real env. Adapting it to this design needs
two changes only: (1) Phase 0 currently collects its rollouts on the *simplified*
`curriculum_env` — it must collect on the **exact** env so its solves seed the label store
(for BC itself the fidelity is almost irrelevant, since the heuristic's actions depend on
the state, not on travel costs — but the labels are the point); (2) the Phase-1
`curriculum_env` gets the F2 `SurrogateTravel` model instead of NullTAP/additive. The
existing F1-additive rung (curriculum item 4) becomes an *optional* pre-Phase-1 stage — F2
supersedes it once the label store passes the ranking-accuracy gate, since the surrogate
adds precisely the super-additive synergy signal the additive mode deliberately drops.

- **Critic feature augmentation (I4)** applies to the critic (and optionally the per-asset
  policy features: asset marginal + current predicted network congestion as global context
  — two extra columns in `build_policy_input`).
- **Model-exploitation control**: refresh the surrogate every K PPO iterations on the exact
  TAP solves that Phase-2-style spot checks / periodic exact episodes produce (on-policy
  label harvesting — §4). Monitor the **exploit gap**: mean(ĝ − g) on the visited closure
  configs; a drift negative means PPO found the surrogate's blind spots.
- Honest accounting: on Sioux Falls, TAP is ~0.14 ms × ~T+tail per episode — PPO is *not*
  TAP-bound there; the F2 rung matters (a) to smooth the F1→F3 jump in the curriculum
  (reward-shape continuity), (b) as the *only* viable training reward on Amsterdam-scale
  networks where F3 per-step cost would dominate the entire run.

**Literature frame**: multi-fidelity simulator chains for RL (Cutler et al. 2015), learned
reward/transition models with short-horizon bias control (MBPO; Janner et al. 2019),
surrogate pretraining then high-fidelity fine-tuning (arXiv 2605.27556), curriculum learning.
The online refresh is the prior paper's online-learning regime closed into the RL loop.

### 3.4 DCL and MC-rollout (`agents/dcl.py`, `agents/rollout.py`)

This is where the surrogate is transformative, because the oracle's cost is
`candidates × rollouts × horizon` TAP calls (C3) and *all* of it is inside paired
comparisons. Roadmap status: mechanism 1 (with much larger budgets) is the adopted step-2
DCL arm; mechanisms 2–3 are step-3 refinements. Standalone MC-rollout agents are parked —
they share this machinery and are subsumed by DCL's oracle.

**Mechanism 1 — I2, surrogate rollouts (adopted step-2 arm).** Swap the travel term inside `_single_rollout` to
F2 (batched across the rollout's steps, or better: across all rollouts of a candidate).
Q estimates get ~free; budgets (`n_rollouts`, SH per-arm budgets, Wilcoxon max_rollouts) can
grow 10–100×, which *also* attacks issue 2's statistical face: more samples through the
heavy-tailed congestion distribution.

**Mechanism 2 — multi-fidelity Sequential Halving (step 3).** SH rounds r = 1..R−1 at F2, round R
(2–4 surviving arms) at F3 with CRN-paired rollouts. Because `rollout_noise` keys on
(seed, root state, epoch, rollout index) — *not* on the backend — the exact same exogenous
scenarios replay at both fidelities. Frame as multi-fidelity best-arm identification
(Poiani et al. 2022) instantiated on Karnin et al.'s SH, which the code already implements.

**Mechanism 3 — control-variate / two-level estimator (step 3;** alternative to 2, or combined):
`Q̂(a) = mean_{r≤M}(Q_F2,r) + mean_{r≤m}(Q_F3,r − Q_F2,r)`, m ≪ M, pairs matched by rollout
index. Classic MLMC/MFMC (Giles 2008; Peherstorfer et al. 2016). Variance drops by the
squared correlation between fidelities, which should be very high (the surrogate explains
most congestion, and both see identical degradation/renovation noise).

**Why paired comparisons forgive surrogate bias.** The Wilcoxon and SH decisions consume
*differences* `Q(a) − Q(a′)` at a fixed root state under shared CRN. Any error component of
ĝ that depends on the trajectory-state but not on the (small) action-induced divergence of
closure patterns cancels exactly. What remains is the error *differential* between two
similar closure configs — plausibly far below 11% MAPE. This claim is testable offline
(paired ranking accuracy on logged arm sets) and is a nice self-contained result for the
paper.

**DCL specifics**: the classifier itself is untouched (it never sees costs, only
(state, improved-action) labels); the oracle quality → label quality → policy quality chain
means the surrogate's effect on DCL is measurable as label-flip rate vs the exact oracle on a
common state sample. DCL's optional truncated-rollout VFA bootstrap composes with I4
(surrogate-featured VFA at the truncation epoch).

**Literature frame**: rollout / approximate policy iteration (Bertsekas), DCL (Temizöz et
al. 2025), best-arm identification under fidelity budgets, MLMC. Together: *"a
multi-fidelity simulation oracle for policy-iteration-by-classification."*

---

## 4. Fidelity management, correctness anchors & engineering plan

### 4.0 Fundamental design decision: the surrogate is trained on-policy

**Decision (adopted):** there is **no train-then-deploy split**. The surrogate starts from
whatever F3 labels the warmstart / Phase-0 heuristic episodes produce, and is **refit every
so often on ALL F3-level data accumulated up to that point** (training-phase solves only,
rule 1 below). It is a living model that grows with the run.

Mechanics:

- **Label store**: every F3 solve during training phases appends (κ, extra-veh-hours) —
  the store is append-only and grows monotonically; refits use the full store (XGBoost
  refit-from-scratch is cheap at these data sizes).
- **Refit schedule**: at deterministic episode indices (or label-count thresholds), with a
  seeded fit → runs remain a pure function of the config seed. The store + fitted model are
  checkpointed with the agent (resume-safe).
- **Cold start**: until the store reaches a minimum size / passes the ranking-accuracy gate,
  the consumer falls back to F3 (or F1 additive) — in practice the warmstart heuristic
  episodes (value-based agents) and PPO's Phase 0 run at F3 anyway, so the first refit has a
  natural on-distribution batch before any F2 consumer switches on.
- **Demand-driven exact labeling** (adopted; for phases where the agent generates no F3
  solves of its own — PPO Phase 1, and useful for DCL's F2 rollout oracle too):
  `SurrogateTravel` counts requests per input config κ (a hashable ternary vector — the
  request log is essentially free). A deterministic rule converts demand into labels:
  **every x episodes, solve the y most-requested still-unlabeled configs at F3**, and/or
  **promote any config to exact evaluation once it has been requested z times**. Rationale:
  the surrogate's contribution to accumulated cost bias is `Σ_κ n(κ)·error(κ)` over its
  query stream, so labeling by request count attacks the largest bias terms first —
  density-weighted active learning with the policy's own queries as the density. The
  counters are a deterministic function of the run, so reproducibility is unaffected; the
  x/y/z knobs trade F3 budget for surrogate freshness, and the request log doubles as the
  exploit-gap probe set (compare ĝ vs g on exactly the configs the policy leans on).
- **Feature set vs weights**: the §2.2 feature-set optimization fixes the *feature set*
  offline (replaying logged label streams, exactly the prior paper's online evaluation
  protocol); the *weights* are always the on-policy refit. Design frozen, parameters live.

Why this is the right call, beyond engineering taste:

1. **Distribution tracking becomes the mechanism, not a mitigation.** The improving policy
   drags the closure-config distribution; on-policy refits keep the surrogate accurate
   exactly where the agent currently searches (the DAgger insight, Ross et al. 2011 — here
   applied to a cost model). Model-exploitation blind spots get labeled and corrected on the
   next refit because exact-commit (rule 2) keeps producing F3 solves *at the configs the
   policy actually chooses*.
2. **It closes the loop with the prior paper**: arXiv:2506.05933 evaluates the surrogate
   under progressive data arrival; this paper makes the decision process itself the data
   generator. One coherent narrative instead of a pretrained-artifact hand-off.
3. **Compute fairness is automatic**: the surrogate only ever learns from F3 calls the
   training run paid for (and rule 1 keeps evaluation solves out), so the fidelity-frontier
   comparison is clean by construction.

Consequence for the experiment arms (§6): there is no separate pretraining budget; every F3
training solve is simultaneously a cost signal for the agent and a label for the surrogate.

**Architecture.** Introduce a `TravelCostModel` abstraction (generalizing the ad-hoc
`_additive_travel` hook) with implementations `ExactTravel(tap_fn)`, `AdditiveTravel(lut)`,
`SurrogateTravel(model)` — each exposing `travel_cost(s_post)` **and** `travel_cost_batch(list[s_post])`.
`EnvConfig`/`build_experiment` wire *two* independent choices:

- `env.travel_model` — used by `env.step` / realized costs (default: exact; F2 only for
  PPO Phase-1 training envs);
- `search.travel_model` — used by action generators and rollout oracles (F2 in the new
  configs), plus `search.exact_topk` (0 = off).

Rules that keep the science clean:

1. **Evaluation is always exact (F3) and strictly post-mortem.** Reported costs never touch
   the surrogate; paired CRN eval is unaffected (deterministic surrogate, no noise
   consumption). Crucially, the information flow is **one-way**: exact solves performed
   during evaluation episodes (including the periodic `eval_interval_seconds` evals during
   training) must **never** enter the surrogate's label store. Otherwise the surrogate
   receives labels it did not "earn" through training compute — evaluating more often would
   literally make the agent better — contaminating both the compute-fairness comparison and
   the online-learning narrative. Implementation: key label harvesting on the episode's
   phase tag (`"training"`/`"warmstart"` only; never `"evaluation"`), which the phase-keyed
   RNG architecture already threads through every episode.
2. **Exact-commit for value-based agents** — training targets (MC returns, TD costs) come
   from exact env.step; the surrogate only steers the argmin and the features.
3. **Label harvesting for free (training phases only)** — every exact solve already lands in
   FastTAP's cache; persist (κ, extra-veh-hours) pairs from C1/C5 into the run-local label
   store, filtered by phase tag per rule 1. Per §4.0 the first fit uses the warmstart /
   Phase-0 heuristic episodes' labels (random masks à la the current `SurrogateTAP.train`
   are an optional coverage augmentation, counted against the training budget), and all
   later refits use the full accumulated store at deterministic episode indices.
4. **Determinism & checkpointing** — seeded XGBoost fit; refresh schedule keyed on episode
   count; surrogate saved/loaded with the agent checkpoint (its `save`/`load` exist).
5. **Diagnostics logged per run** — (a) pairwise ranking accuracy of F2 vs F3 on subsampled
   logged candidate sets; (b) exploit gap `mean(ĝ − g)` on visited configs; (c) exact-TAP
   call count (the headline efficiency metric); (d) chosen-action agreement rate between
   F2-search and F3-search on probe states.

---

## 5. Positioning in the literature

- **Prajapati & Guler 2025** (*Surrogate-Modeling for Pavement Maintenance Scheduling*,
  Data Science for Transportation): XGBoost surrogate replacing a traffic simulator, but
  inside a **genetic algorithm** on a **deterministic** schedule problem — no sequential
  stochastic control, no value functions, no fidelity management beyond substitution.
  Closest neighbour; the differentiator is the MDP/RL embedding and the multi-fidelity
  estimator layer.
- **Yao et al. 2024** (CACAIE): MARL for interdependent pavement networks under traffic
  equilibrium — models the interdependence this project cares about, but computes equilibrium
  exactly inside the loop (small instances) rather than learning a surrogate.
- **Synergetic-informed DRL for transportation networks with large action spaces**
  (Automation in Construction 2024): tackles issue 3 for the same domain — position I5 and
  the widened-search argument against it.
- **Surrogate/multi-fidelity RL** in general (Cutler et al. 2015; recent surrogate-pretraining
  work, arXiv 2605.27556): fidelity of the *whole simulator*; here the decomposed-cost setting
  gives sharper guarantees (only one deterministic cost term is approximated).
- **The prior surrogate paper (arXiv 2506.05933)** supplies the predictor and the
  online-learning regime; this paper contributes the **closed loop**: the surrogate is
  consumed by, and retrained from, the decision process itself.

**Candidate contribution statement**: *a multi-fidelity framework for RL-based network
maintenance scheduling in which a learned congestion surrogate is deployed at three
integration points (candidate search, simulation oracle, training reward) with exactness
anchors (exact-commit, exact evaluation, CRN-paired bias cancellation, control-variate
correction), instantiated and ablated across four algorithm families (ADP, DQN, PPO, DCL).*

---

## 6. Experimental design (paper-ready ablations)

Per algorithm, on sf20 (and later Amsterdam):

| Arm | Search/oracle | env.step (train) | VFA features | Eval |
|---|---|---|---|---|
| E0 baseline | F3 | F3 | 5N | F3 |
| E1 features-only | F3 | F3 | 5N + surrogate block | F3 |
| E2 surrogate-search | F2 (+top-k F3) | F3 | 5N + block | F3 |
| E3 surrogate-everything | F2 | F2 (PPO) / — | 5N + block | F3 |
| E4 (DCL) MF-SH / MLMC | F2→F3 schedule | F3 | — | F3 |

Metrics: eval cost (paired CRN, vs perasset-heuristic anchor and clairvoyant LB), exact-TAP
call count & wall-clock per decision/episode, ranking-accuracy diagnostics (§4.5), and the
**fidelity frontier** plot: achieved eval cost vs exact-TAP budget — the paper's money figure.
The exact-TAP budget counts **training-phase solves only** (evaluation solves are excluded
per §4 rule 1 — they are post-mortem measurement, not compute the agent gets to learn from).
Secondary: surrogate sample-efficiency curve (ranking accuracy vs #labels) reusing the prior
paper's online-learning evaluation style; label-flip rate of the DCL oracle; exploit-gap
traces for PPO.

Hypotheses worth registering up front:
- H1: E1 (features only) already improves ADP/DQN action ranking — issue 2 is partly a
  representation problem, not only a sample problem.
- H2: E2 matches E0's decision quality within noise at ≥10× fewer exact TAP calls in search.
- H3 (DCL): MF-SH matches the exact oracle's labels on ≥95% of decisions at ~10× fewer exact
  rollout-steps; downstream policy cost statistically indistinguishable.
- H4 (PPO): F1→F2→F3 curriculum reaches Phase-2 performance with a fraction of exact steps,
  and beats F1→F3 (the synergy gap between additive and exact is too large to jump in one
  curriculum step).

---

## 7. Risks & honest caveats

1. **Sioux Falls wall-clock parity**: FastTAP ≈ 0.14 ms/solve + LRU cache; a single-row
   XGBoost predict is the same order. Per-call substitution wins nothing on SF. The honest
   SF-scale claims are: batched candidate evaluation, rollout-volume economics (C3),
   representation benefits (I4), and *decision-quality preservation* as the validation
   result — with the wall-clock claim made analytically/empirically for Amsterdam-scale
   networks (F3 there: seconds per solve; F2: unchanged µs — 3–5 orders of magnitude).
2. **Model exploitation / distribution shift**: policies concentrate on specific closure
   patterns and will find the surrogate's blind spots there. The §4.0 on-policy training
   decision makes the primary mitigation structural (exact-commit keeps labeling exactly the
   configs the policy chooses; refits correct the blind spots); residual risk lives *between*
   refits and in F2-only phases (PPO Phase 1) — covered by exploit-gap monitoring, the
   demand-driven exact-labeling rule (§4.0), optional pre-commit verification (step 3), and
   the exact fine-tune phase.
3. **Ranking sensitivity near ties**: single-asset deviations often differ by small travel
   deltas; formalize with the paired-differential argument (§3.4) and measure, don't assume.
4. **Nonstationarity from refresh**: refreshing ĝ mid-training changes the effective reward
   (PPO) or the argmin landscape (ADP). Keep refresh epochs sparse and deterministic;
   checkpoint the surrogate.
5. **Scope discipline**: I5 (factored/pseudo-Boolean action optimization) and A4 (quantile
   heads) are research extensions — park them behind flags; the core paper story stands on
   I1–I4.

---

## 8. Roadmap (adopted)

1. **Foundation — `TravelCostModel`.** The abstraction of §4 with the three implementations
   (`ExactTravel`, `AdditiveTravel`, `SurrogateTravel` — A2 scalar default), batched
   interface, the **on-policy label store + periodic refit loop** (§4.0, phase-tag-filtered
   per rule 1), seeding/checkpointing, and the ranking-accuracy diagnostic. Includes the
   §2.2 feature-set optimization on replayed label streams (fixes the feature *set*; weights
   stay on-policy). *Go/no-go gate*: ≥95% pairwise ranking accuracy on search-distribution
   candidate pairs with the winning feature set.

   **Status: IMPLEMENTED (2026-07-13)** — `env/travel_model.py` (abstraction keyed on
   `cost_from_config(κ)`, since every fidelity is a function of κ alone; `closure_config`,
   `capacities_from_config`, `make_label_sink`, `pairwise_ranking_accuracy`) +
   `InfraEnv.set_travel_model` / `set_travel_label_sink` (env delegates all travel cost,
   skips its own TAP when a model is plugged; exact solves are harvested with the episode's
   phase tag; default path bit-identical to before). Tests: `tests/test_travel_model.py`
   (20 tests; full suite 131 green). Empirical findings from the SF N=20 smoke run
   (sparse ~15%/10% closure patterns, engineered features + additive LUT):
   - **Target transform is critical**: raw extra-veh-hours are heavy-tailed and fit poorly
     (rank acc 0.89 / MAPE 79% at 3000 labels); a **symlog** target (`sign·log1p`, the
     module default; signed to stay safe under Braess-negative extra travel) reaches
     rank acc **0.913 at 300 labels** (already above the additive baseline 0.896) and
     **0.948 / MAPE 17% at 3000** — the ≥0.95 gate is within reach, and the on-policy
     query distribution (narrower than random masks) should help further.
   - **Speed**: fresh (cache-miss) FastTAP solves cost ~12 ms/config on SF N=20 — the
     0.14 ms figure holds only for warm/cached solves — so the batched surrogate
     (~0.05 ms/config) is ~**250× faster** than fresh exact solves *already on Sioux
     Falls*, strengthening the §7.1 caveat in the surrogate's favour.
2. **Most promising implementation per algorithm class** (one arm each, minimal knobs):
   - **ADP**: I1 surrogate-in-search + exact-commit, batched — and **no F3 verification
     before committing** (the F2 argmin commits directly; env.step's exact solve both prices
     the decision and feeds the label store). Top-k / statistical verification is step 3.
   - **PPO (curriculum)**: Phase 0 — heuristic warmstart episodes at **F3** with actor
     behavioral cloning (already implemented: `ppo_trainer.py` `curriculum_phase0_mode="bc"`;
     switch Phase-0 collection from the curriculum env to the exact env so it seeds the
     label store) → Phase 1 — PPO trains normally at **F2**, kept current via §4.0's
     **demand-driven exact labeling** (label the most-requested configs by a deterministic
     x/y/z rule) → Phase 2 — fine-tune at **F3**. Evaluation always F3, post-mortem. (The
     F1-additive rung of the old curriculum becomes optional — F2 supersedes it once the
     store passes the gate.)
   - **DCL**: I2 surrogate rollouts with **much larger simulation budgets** (n_rollouts /
     SH per-arm budgets / Wilcoxon caps scaled up 10–100×). Exact env.step keeps labeling;
     the demand-driven rule additionally covers the rollout oracle's F2 query stream.
   - **DQN and MC-rollout: parked** for now (DQN inherits the ADP action-gen win for free if
     ever revived; MC-rollout is subsumed by DCL's oracle).

   **Status: IMPLEMENTED (2026-07-13).** Enabled per config via one block:
   ```json
   "training": { "travel_surrogate": {
       "enabled": true,
       "min_labels": 100, "refit_every": 100,        // refit gating (§4.0)
       "label_every_episodes": 10, "label_top_y": 5, // x/y demand rule
       "promote_after": 0,                            // z rule (0 = off)
       "fallback": "additive",                        // pre-fit consumer: additive|exact|none
       "feature_set": "engineered", "target_transform": "symlog",
       "use_in_search": true                          // adp/dqn only
   } }
   ```
   Wiring (`experiments/configs.py`): builds ExactTravel + SurrogateTravel (additive-LUT
   feature; the LUT's 2N single-closure solves seed the label store), attaches the
   phase-filtered label sink to the exact env, and threads a `DemandLabelingSchedule`
   into the trainer. Consumption: `ValueBasedAgent.search_travel_model` → batched
   surrogate travel in `_batch_q`/`SequentialGenerator` (one `travel_cost_batch` per
   sweep); `MonteCarloRolloutAgent`/`SequentialMCRolloutAgent` `travel_model=` (threaded
   through DCL's `make_oracle`; refit at round boundaries); PPOTrainer Phase 0 on the
   real env (`curriculum_phase0_on_real_env`, default on with surrogate) → first refit
   at the Phase-0→1 boundary → Phase-1 curriculum env carries the surrogate, per-episode
   x/y labeling. Checkpointing: surrogate (store+model) saved/loaded with Trainer and
   DCLTrainer checkpoints. Agent types restricted to adp/dqn/ppo/dcl. **Plumbing invariant
   (tested)**: `ExactTravel` passed as the travel model is bit-identical to the default
   path — the surrogate arms differ from baseline only by the model plugged in.
   Tests: `tests/test_travel_surrogate_integration.py` (16; full suite 147 green) +
   end-to-end tiny-budget smoke of all three arms on sf20/FastTAP (ADP search demanded
   ~24k distinct configs in 3 episodes — the C2 volume as predicted). Budget scaling for
   the DCL arm (n_rollouts etc. 10–100×) is left to the experiment configs.

   **Parallelism (`n_workers > 1`) — supported (2026-07-13, Snellius-ready).** The
   surrogate follows the VFA's parallel-collection semantics: **frozen within a batch,
   updated between batches**. Spawn workers receive a prediction-only snapshot
   (`SurrogateTravel.__getstate__` strips the exact solver, resets demand counters, caps
   model predict threads to 1) and rebind an `ExactTravel` on their own env/TAP
   (`attach_exact`); each training/collection worker returns its **delta** (labels
   harvested from its env's exact solves + its demand counts), which the parent merges
   **in episode order** (`merge_worker_delta`; ordered pool.map / imap) before running
   the labeling/refit schedule at the batch/round boundary. Consequences: runs are
   deterministic given the config and **invariant across n_workers > 1** (the episode
   partition = `update_interval` / round size, independent of worker count); the
   `n_workers = 1` sequential path streams labels live instead (fresher within a batch —
   not bit-identical to the parallel path, mirroring the fact that only refit boundaries
   are synchronized). Evaluation: workers get the snapshot with `track_requests` off, and
   the sequential eval paths pause tracking too (`pause_tracking`) — **eval queries never
   count as demand and can never trigger exact promotions**, in either mode (sharpens §4
   rule 1). The label sink is a picklable class (`LabelSink`), so agents/envs carrying it
   pickle for spawn. Note: with n_workers > 1 the z-rule (`promote_after`) compares
   against worker-local counts (parent totals still merge correctly). Verified: spawn
   tests for parallel ADP training (worker-delta merge + refit) and parallel eval
   (surrogate untouched), plus a DCL parallel-collection smoke (2 workers, deltas merged).

   **Local speed test (2026-07-13, 20 logical cores, Windows spawn; indicative — laptop
   load varied between runs, within-run rankings were consistent):**
   | task (8 episodes, sf20) | w=1 | w=4 | w=8 |
   |---|---|---|---|
   | DCL collection round | 425 s | 175 s (**2.4×**) | 97 s (**4.4×**) |
   | ADP training (surrogate search) | 46 s | 0.5–0.7× | 0.5–0.8× |
   | ADP evaluation | 69 s | ~1× | ~1× |

   **Interpretation & recommendation.** DCL's oracle work is serial Python/numba per
   episode → near-linear scaling; **run the DCL surrogate arm with n_workers = #cores**.
   Surrogate-ADP episodes are dominated by batched XGBoost predicts that already use all
   cores in sequential mode (n_jobs = −1), so episode-level parallelism adds only
   spawn/pickle overhead — **run the ADP surrogate arm with n_workers = 1** (which also
   gives the fresher live-streaming label semantics). This is a *surrogate-induced
   reversal*: exact-ADP episodes were dominated by single-threaded TAP solves and did
   benefit from worker parallelism. Side fix landed during the benchmark: Trainer's pools
   now pin worker BLAS/xgboost threads (`_init_worker`, mirroring DCLTrainer) — without
   it, parallel ADP was 2× slower than sequential from 8 × 20-thread predict
   oversubscription; this also protects the existing non-surrogate parallel configs.

   **Batch-size follow-up** (paired grid, 16 episodes, same learning semantics per pair):
   at the tuned `update_interval` (fitted-VFA regime) parallel ADP stays ≤ 0.9×; with ONE
   pool per update (`update_interval = 16`) parallel wins 2.6× — but that cell's episodes
   ran with an unfitted VFA (cheap, serial work), so the win reflects the workload mix,
   not just spawn amortization. `update_interval` is a learning hyperparameter, not a free
   performance knob; the `adp_surr_par` config (below) carries that caveat explicitly.

   **PPO parallel collection (2026-07-13).** `PPOTrainer` now supports batched episode
   collection in Phases 1+2: `training.update_interval` (k) episodes are collected under
   FROZEN policy weights and merged into ONE `update_ppo` batch
   (`RolloutBuffer.merge`; GAE per episode, advantage normalization over the whole
   batch — standard PPO batching, `old_log_probs` from the collection policy). With
   `n_workers > 1` the k episodes run in thread-pinned spawn workers
   (`_run_ppo_episode`): Phase-1 workers reconstruct the curriculum env (surrogate
   snapshot as travel model, or the legacy additive LUT) and return demand-count deltas;
   Phase-2 workers reconstruct the exact env with a label sink and return label deltas —
   both merged in episode order, exactly like ADP. Episode noise stays keyed on
   (phase, seed, global episode) → collected data is parallelism-invariant; k > 1 changes
   the update cadence (a learning hyperparameter, as for ADP).

   **Experiment configs generated** (`configs/gen_sf20_surrogate_configs.py` →
   `configs/sf20surr_*.json` + `hpc/registries/sf20_surrogate.json`): paired arms
   `dcl` / `dcl_surr` (n_workers 16), `adp` / `adp_surr_seq` (n_workers 1) /
   `adp_surr_par` (n_workers 16; update_interval stays at the base's 50, so seq vs par
   differ ONLY in parallelization), `ppo` / `ppo_surr` (n_workers 16,
   update_interval 16). All seven build-validated.
3. **Refinements and variants** (each an ablation against its step-2 arm): the §3.1
   statistical stopping rule / top-k exact verification; I4 value-function feature tiers
   (static, then lookahead); multi-fidelity Sequential Halving and the MLMC control-variate
   estimator for DCL (§3.4); A3 residual-on-additive and A4 quantile heads; I5 factored
   synergy model.
4. **Scale**: bigger instances — SF with N ≥ 20 asset links, then Amsterdam
   (`load_amsterdam`), where the wall-clock claim becomes the headline and F3-per-step
   training is no longer viable at all.

---

## 9. First Snellius experiment — results (2026-07-15, exp0_surr, sf20)

Final policies, 50 shared-CRN exact eval episodes (paired across ALL rows, incl. the
Exp-0 heuristic anchors; discounted, seed 42):

| run | mean ± std | run status |
|---|---|---|
| **ppo_surr** | **3171M ± 269M** | full budget (ep ~71k) |
| valuedensity heuristic (anchor) | 4012M ± 1386M | — |
| ppo (plain, additive curriculum) | 4359M ± 513M | full budget (ep ~169k) |
| perasset heuristic | 4956M ± 1412M | — |
| dcl_surr | 5863M ± 2359M | **round 0 only** (27.4ks) |
| dcl | 7890M ± 2012M | **round 0 only** (36.1ks) |
| adp_surr_seq | 9711M ± 3802M | **OOM-killed** at ep 2710 (21.7ks) |
| adp (exact) | 10719M ± 4548M | complete (early stop, ep 4850, 54.1ks) |
| adp_surr_par | 12157M ± 3022M | **OOM-killed** at ep 2750 (11.5ks) |

**Headline: PPO+surrogate beats the tuned heuristic by 21% with 5× lower std — the first
RL-above-heuristic result in the campaign** (the sf15/sf20 0B verdict had been "no RL agent
beats the heuristic"). Plain PPO stays below the heuristic; the surrogate curriculum
(Phase-0 BC on the exact env + F2 Phase 1 instead of additive) is what flipped it.
*Caveat*: the pair confounds two changes — phase-0-on-real-env AND the F2 phase 1; an
ablation (phase0-real + additive phase1) would isolate them.

Secondary observations: (a) DCL-surr beat DCL-exact (5.9B vs 7.9B) *and* ran 1.3× faster,
but both completed only round 0 of 100 — the round budget (samples_per_round 5000 ×
n_rollouts 40 × full-horizon) costs ~10 h/round and must shrink ~10× for policy iteration
to actually iterate; the surrogate's oracle speedup is capped by FastTAP's LRU cache
(~0.14 ms cached) vs single-row surrogate predicts (~0.5 ms) — the batched-rollout
step-3 item is the unlock. (b) All ADP arms remain far above the heuristic (the known
issue-2 collapse; fidelity was not the binding constraint), with surr_seq slightly better
than exact despite training only ~30% as long. (c) **Incident**: both surrogate-ADP runs
were OOM-killed at ~2700 eps by the unbounded demand tracker — 24M request keys vs 590k
labels (2.2 GB pickled; the fatal write also truncated the newest checkpoint, recovered
from the retained previous one). **Fixes IMPLEMENTED (2026-07-15):** the tracker is now ONE
compact dict `κ.tobytes() → (count << 40 | first_request_order)` (κ decoded from the key;
the redundant per-key ndarray and the two extra dicts are gone — 343 → 127 B/entry), only
UNLABELED configs are tracked (labeled queries short-circuit before counting; labeling
removes the entry), and the dict is **capped** via `travel_surrogate.max_tracked_requests`
(default 200k; 0 = unbounded) with a deterministic prune to the top half by (count desc,
first-request order asc) — justified by the measured head concentration (top 1% of configs
= 87% of requests). Measured: 28 MB steady-state at the default cap, bounded for any run
length. The now-small tracker **stays in checkpoints**, preserving bit-identical resume of
the x/y and z demand rules (the earlier idea of dropping it from checkpoints would have
broken that); legacy three-dict checkpoints convert on load (labeled keys dropped, cap
enforced). Suite: 150 green.

**Also implemented (2026-07-15): refit cadence + batched rollouts.**
- *Refit cadence*: `maybe_refit` now gates on
  `max(refit_every, refit_growth · labels_at_last_fit)` new labels
  (`travel_surrogate.refit_growth`, default 0.1) — refits become log-spaced as the store
  grows, so total refit cost is amortized linear instead of quadratic (the exp0_surr runs
  refit a ~600k-label store every 10 episodes).
- *Batched rollout evaluation* (the step-3 unlock): with a travel model,
  `MonteCarloRolloutAgent._single_rollout` runs the DYNAMICS first (costs are pure
  observers of the trajectory) and evaluates all steps' κ travel costs in ONE
  `cost_from_config_batch` call, replacing max_steps single-row predicts (~0.5 ms fixed
  overhead each). Summation order and per-row tracker updates reproduce the scalar path
  exactly → Q values bit-identical (regression-covered by the ExactTravel-as-model rollout
  tests, which now exercise the batched path). Measured on a sf20 DCL-style oracle decision
  (SequentialMCRollout, 10 rollouts × 40-step horizon): exact 36.8 s vs batched surrogate
  15.7 s — **2.3×** (was 1.3× with scalar predicts); the residual is the Python dynamics
  loop, not travel evaluation. Suite: 151 green.

**Pre-resubmission hardening (2026-07-15, suite 151 green):**
- *Atomic checkpoint writes*: `SurrogateTravel.save` and Trainer's
  `_write_primary_and_backup` write temp-then-rename — an interrupted write can no longer
  leave a truncated primary + truncated backup (the exp0_surr failure mode; the 600 MB
  buffer.pkl was equally exposed).
- *Label-store compaction*: the store is one growing uint8 matrix + float array instead of
  a list of tiny ndarrays; the κ→row index dict is rebuilt on unpickle instead of shipped.
  Worker snapshots: ~28 B/label pickled (500k labels → 14 MB, was ~150 MB) — removes the
  next memory-pressure vector for full-24h parallel runs (16 workers × snapshot).
- *Snapshot completeness*: `Trainer._save_snapshot` now saves the surrogate alongside the
  agent, and `evaluate_checkpoints.py` loads it per snapshot — post-mortem eval curves for
  surrogate arms evaluate the TRAINED policy (F2 search with the fitted surrogate), not a
  fresh fallback-serving one. (The exp0_surr surrogate-ADP snapshots lack the file — their
  curves would need the checkpoint-loading workaround used for the final-policy numbers.)

Checked and fine for re-run: FastTAP cache bounded (10k LRU); replay buffer bounded (200k);
XGBoost fit cost at ~2M labels ≈ 1–3 min on 16 cores at log-spaced cadence; PPO arms
completed cleanly as-is. Deliberately deferred (user decision): the **DCL round budget** —
re-running unchanged to measure what batched rollouts alone recover.

**Re-run outcome (submitted 2026-07-15; results/rl_exp0_surr/, logs
hpc log/rl_sf20_surrogate_16_7/; new code + configs confirmed deployed):**
1. **PPO replication under the new batched regime** — with 16-episode batched parallel
   collection and Phase 0 on the real env (16,915 labels harvested, boundary refit),
   the result reproduced: **ppo_surr 3170.7M ± 266M vs ppo 4359.3M ± 507M** on the same
   50-episode CRN eval. The surrogate-curriculum win is robust to the update-cadence
   change — strengthens the headline result considerably.
2. adp (exact): already complete → the task ran the post-mortem snapshot evaluations
   (per-snapshot eval summaries now available for the cost-vs-wallclock curve).
3. **adp_surr_seq / adp_surr_par: never trained** — auto-resume picked the newest (OLD,
   truncated) checkpoint and `load_checkpoint` raised; the resume path has no fallback to
   the previous intact `ep_*` directory. Remedies: clear the two stale run dirs on Snellius
   for a fresh start, and add checkpoint-directory fallback to the resume path (general
   robustness — the truncation scenario is exactly when the previous dir survives).
**Run-3 preparation (2026-07-17, suite 153 green):**
- *inplace_predict fast path* in `_XGBEstimator.predict` (+ booster nthread sync in
  `set_predict_threads`). Honest measurement: only **1.0–1.3×** on single rows — at 300
  estimators × 4 classes the ~3–5 ms/row is genuine tree traversal, not wrapper overhead.
  The horizon cut is the real lever; if rounds are still too slow, the next options are
  lockstep-vectorized rollouts (batch policy predicts across the n_rollouts trajectories)
  or a smaller classifier (the new accuracy logging will show what 300 trees buy).
- *Truncated-horizon DCL configs*: `sf20surr_dcl[_surr]_h{80,40,20}` (T/2, T/4, T/8;
  rollout_horizon also switches on the VFA tail bootstrap). Registry now 13 configs
  (`hpc/registries/sf20_surrogate.json`), full-horizon arms kept.
- *Wallclock*: `submit_array.sh` 28h → **48h** (round-granular budget checks let a slow
  round overshoot the 24h time_budget substantially).
- *Accuracy logging on every retrain, all agents*:
  DCL — per round, `clf_oos_acc`/`clf_oos_balanced_acc` (previous round's classifier
  scored on the fresh on-policy rows — true generalization by construction) +
  `clf_train_acc`/`clf_train_balanced_acc` + rows and non-none label fraction, printed and
  written to training_log.csv even under defer_eval (balanced accuracy is the metric that
  matters given the do-nothing label majority); the truncated-horizon VFA's prmse/rank
  error join the same row. ADP/DQN — `ValueFn.last_fit_metrics` (prmse + rank error;
  NeuralValueFn now computes them too) merged into every Trainer log_step as `vfa_*`.
  PPO — `critic_ev` (explained variance of collection-time value predictions vs realized
  GAE returns, raw €) added to update_ppo/update_bc stats → training_log.csv.

4. **DCL: the next bottleneck is the classifier-as-rollout-policy, not travel.** Both DCL
   arms resumed into round 1 and completed **0 of 27** collection episodes in ~28 h (SLURM
   kill). Round 0 (heuristic rollout policy) did 27 episodes in 10 h; round 1 swaps the
   trained classifier into the rollouts — for the sequential decomposition that is ~N
   sequential single-row XGBoost predicts per simulated step → ≥75× slower, dwarfing the
   batched-travel gain. Fix candidates: an `inplace_predict` fast path in `_XGBEstimator`
   (single-row `predict()` pays large DMatrix/config overhead), truncated
   `rollout_horizon` + VFA tail bootstrap (the machinery and configs exist:
   `sf20_dcl_seq_xgb_vfa`), and/or smaller round budgets.

## 9b. Run 3 — full 17-arm batch (evaluated 2026-07-21)

All 17 arms completed; **no OOMs** (bounded tracker held); ADP arms all early-stopped
cleanly (adp_surr_seq ep 8042 @ 12.5h; adp_surr_par ep 19,200 @ 5.6h). Final policies, 50
shared-CRN episodes (anchors: valuedensity 4012M, perasset 4956M):

| arm | mean | p90 | note |
|---|---|---|---|
| **ppo_surr** | **2936M** (±318M) | — | 3rd replication, improved again |
| valuedensity heuristic | 4012M | — | anchor |
| ppo (plain) | 5527M (±2079M) | — | degraded vs 4359M run-2 — plain PPO has HIGH run-to-run variance (unseeded torch/shuffles); surr arm is stable |
| dcl_surr_h80 (r0) | 5856M | 8994M | |
| dcl_surr (full h, r0) | 5863M | 8835M | = run-1 bit-for-bit (determinism ✓) |
| dcl_surr_h40 (r0) | 6118M | 9040M | |
| **dcl_h20 (ROUND 1)** | **6817M** | 9806M | first-ever completed policy iteration; improved vs every plain r0 arm |
| dcl_h40 (r0) | 7566M | 9527M | |
| dcl (full h, r0) | 7890M | 10179M | = run-1 (determinism ✓) |
| **dcl_surr_h20 (ROUND 1)** | **8090M** | 11911M | round 1 DEGRADED the surrogate arm (5.9→8.1G) |
| dcl_h80 (r0) | 9504M | 17123M | |
| adp_nn_abon_ns4_surr | 8624M | 12223M | best ADP cell |
| adp_nn_abon_ns4 | 9556M | 13417M | |
| adp_surr_seq | 9611M | 14116M | full run, no OOM |
| adp (exact base) | 10444M | 13958M | ≈ run-1 (10719M) |
| adp_surr_par | 13163M | 19367M | |
| adp_xgb_abon_nsfull | 21877M | 27134M | full-MC target catastrophic |
| adp_xgb_abon_nsfull_surr | 34223M | 40477M | |

**Classifier/VFA accuracy (the run's diagnostic question; decoded from the h20 logs after
fixing a CSV header-misalignment bug in RunLogger.log_step — now schema-safe):** round-1
classifiers fit their labels WELL (train balanced acc 0.985–0.992), the VFAs fit cleanly
(rank error ~0.003), and the round-0 classifier agrees with only ~40% (balanced) of the
round-1 oracle's minority-action labels — a large genuine policy change per round.
**DCL's learning quality is fine; compute was the only barrier** (round 1 took 30–40h even
at h20; full-horizon/h80/h40 arms never finished round 1 in 48h).

**Findings:**
1. **PPO+surrogate is the campaign result**: 2936M, 27% under the heuristic, replicated
   3× (3171/3171/2936) while plain PPO swung 4359→5527 — the surrogate curriculum both
   lifts AND stabilizes PPO.
2. **Surrogate-DCL round 0 is strong and horizon-robust** (5856–6118M across h40–full vs
   7566–9504M plain — 20–38% better, on top of 1.3–2.3× faster oracles). The F2 oracle's
   labels are also more learnable (train balanced 0.999 vs 0.99, fewer non-none).
3. **Round 1 diverged by fidelity**: plain h20 improved (→6817M, best DCL cell); surrogate
   h20 degraded (→8090M). Prime suspect: **distribution shift** — the round-1 oracle rolls
   out the round-0 CLASSIFIER at F2, visiting configs the surrogate never saw (labels come
   from round-0-policy collection); refits happen only at round boundaries. Candidate
   fixes: within-round demand labeling for DCL, exploit-gap monitoring per round, or an
   exact-verification step on the oracle's chosen labels.
4. **ADP stays collapsed everywhere** (best 8624M): across VF families (xgb/nn), targets
   (ns4/nsfull — nsfull is catastrophic, confirming n-step as the biggest lever), and
   fidelities. The surrogate helps the NN pair (9556→8624) and seq-vs-exact slightly
   (10444→9611) but cannot rescue the class. Batched-update par arm is worse (13163M).
5. Determinism across submissions confirmed: both round-0 DCL evals reproduced run-1's
   numbers bit-for-bit.

## 9c. Run 4 — arms 17–32 (evaluated 2026-07-27)

Final policies, 50 shared-CRN episodes (anchors: valuedensity 4012M; ppo_surr 2936M):

| arm | mean | p90 | rounds/note |
|---|---|---|---|
| **dcl_h5** | **3375M** | 4505M | 3 rounds, exact oracle — **BEATS the heuristic by 16%: the second RL win, and DCL's first** |
| dcl_surr_mb_h20 | 4182M | 6103M | 3 rounds |
| dcl_surr_h10 | 4205M | 6147M | 2 rounds |
| ppo_phase0real | 4716M | — | **isolation: ≈ plain PPO ⇒ the F2 curriculum, NOT the warmstart, drives ppo_surr** |
| dcl_mb_h10 | 4714M | 7154M | 4 rounds |
| dcl_surr_h5 | 4816M | 7188M | 3 rounds |
| dcl_mb_h5 / dcl_surr_mb_h10 / dcl_surr_mb_h5 | 5055 / 5057 / 5231M | | 6 / 4 / 6 rounds |
| dcl_h10 | 5230M | 7897M | 2 rounds |
| dcl_mb_h20 | 6348M | 9017M | 3 rounds |
| ppo_surr_wide | 3476M | — | [256,256] flat actor < [64,64] base |
| ppo_surr_perasset | 23318M | — | per-asset shared actor FAILS — pooled context cannot coordinate joint closures |
| adp_surr_sfeat | 8962M | 11960M | (a) static I4 features: 9611 → 8962M |
| **adp_surr_look** | **7912M** | 10449M | (b) lookahead features: best classic-ADP cell ever, still ~2× heuristic |
| adp_surr_hbase | 20086M | 24774M | (c) heuristic-state baseline BACKFIRED (see below) |

**Findings:**
1. **Truncated-horizon policy iteration is DCL's unlock**: h5 (3 monolithic rounds, exact
   oracle, VFA tail bootstrap) → 3375M. The horizon cut does double duty — cheap rounds
   AND a better estimator (short paired rollouts + VFA bootstrap instead of full-horizon
   MC variance). OOS balanced accuracy rose round-over-round (h5 arms 0.51→0.60): the
   iteration converges.
2. **Within-round demand labeling fixed the surrogate round-degradation** — no surr arm
   collapsed (run 3: 8090M; now worst surr arm 5231M, best 4182M). But at short horizons
   plain-exact DCL beats surrogate DCL: with h=5–10, few travel evals per Q + heavy VFA
   weight + high TAP-cache hit rates shrink the surrogate's edge below its noise cost.
   The surrogate's DCL value lives at LONG horizons (run-3 round-0: 5.9G vs 7.9G).
3. **Mini-batch rounds: more iterations ≠ better final policy at equal budget** (mb_h5,
   6 rounds, 5055M vs monolithic h5, 3 rounds, 3375M). The FIFO's stale-policy labels
   dilute the fit; the OOS convergence was real but toward a weaker fixed point. Candidate
   refinements: recency weighting, smaller capacity, or CPI-style blending.
4. **ADP**: lookahead features are the best classic-ADP improvement yet (base 9611 →
   7912M) — representation does move the needle — but the class stays ~2× the heuristic.
   The heuristic-state baseline backfired (20.1G): the first batch is warmstart data with
   explore-flip perturbations, so b_h(s) is NOT the heuristic's value surface, and the
   residual target degenerates. To retry it needs b_h fit on pure-heuristic returns
   (no-flip warmstart or a dedicated heuristic-eval pass).
5. **PPO mechanism isolated** (phase0real 4716M ≈ plain PPO): the F2 surrogate Phase 1 is
   the causal ingredient of the 2936M result. Architecture: small flat joint actor is
   best; per-asset weight sharing with pooled context fails (23.3G) — joint closure
   coordination needs joint observability.

**Campaign scoreboard (best per class, identical 50 CRN episodes):**
ppo_surr **2936M** > dcl_h5 **3375M** > heuristic 4012M > best DCL-surr 4182M >
plain PPO ~4.4–5.5G > best ADP 7912M. Two RL agents now beat the tuned heuristic,
both enabled by this campaign's machinery (F2 curriculum; truncated-rollout policy
iteration with the batched oracle).

## 9d. Round 3 — arms 33–49 (implemented 2026-07-28, evaluated 2026-07-31)

17 new single-change ablations targeting the run-4 findings; registry appended
(`configs/gen_sf20_surrogate_round3.py`, dispatch array **33–49**). All build-validated;
new machinery unit-tested (`tests/test_dcl.py` round-3 block, `tests/test_decomposed_qmc.py`)
and trainer-smoked end-to-end. **Results: see the table + findings at the end of this
section.**

**DCL (finding 3 — stale mini-batch labels / policy oscillation):**

| arm | change | mechanism |
|---|---|---|
| dcl_h5_cpi | `cpi_alpha: 0.5` on the h5 winner | CPI mixture (Kakade & Langford 2002): act by the new classifier w.p. α, by the previous round's policy w.p. 1−α — deterministic per-state coin via `keyed_philox("cpi", seed, t, state)`; `snapshot_prev()` freezes π_old before each refit |
| dcl_mb_h5_decay | `buffer_recency_decay: 0.7` | buffered fit weights each state `decay^(rounds old)` — the direct fix for stale-label dilution (weighted CE / xgboost sample_weight, class×row weights renormed) |
| dcl_mb_h5_balanced | `label_buffer_policy: balanced` | evict fewest-non-none-label states first (oldest among ties) — protects the rare acting states |
| dcl_mb_h5_reservoir | `label_buffer_policy: reservoir` | deterministic uniform sample over the whole label stream (long memory) |

**ADP VFA representation/target arms (adp_surr_seq base; finding 4):**

| arm | change |
|---|---|
| adp_surr_symlog | `value_target_transform: symlog` — sign·log1p targets (the surrogate's measured 0.89→0.95 ranking win), inverted on predict; composes after the baseline subtraction; persisted in checkpoints |
| adp_surr_rank | `value_fn: ranking` — LambdaRank VFA; isotonic calibrator now composes with baseline + transform (predict inverts the transform and adds b(t) back → valid euro Q) |
| adp_surr_decomp | `value_fn: decomposed` — two XGBoost heads V'_mr + V'_tv on component targets (`Transition.cost_travel` / `mc_return_travel`, n-step bootstraps per head); per-head `vfa_mr_*`/`vfa_tv_*` metrics show WHICH surface the VFA fails on |
| adp_surr_hbase2 | (c) re-run after the fix: b_h(s) now frozen on a **pure-heuristic pre-pass** (`training.hbase_episodes`, phase `hbase_baseline`, explore-flip unwrapped) instead of the contaminated first batch that produced 20.1G |
| adp_surr_buf_fifo / _buf_lowerr | buffer-strategy ablation around the knockout base |
| adp_surr_ns2 / ns8 / ns16 | n-step sweep around the base n=4 |

**DQN / state-action Q (does seeing the action beat the post-decision encoding?):**

| arm | change |
|---|---|
| dqn / dqn_surr | first sf20 DQN runs (TD(0) on s_next; ± surrogate-in-search). `truncation_mode: none` — env `done` stays True through the tail, so horizon_rollout would zero the TD bootstrap on every tail transition. DQN now fits via `fit_targets` (baseline/transform-composable) |
| qmc / qmc_symlog | `agent_type: qmc` — MC fitted-Q on [state ⊕ 4N action one-hot] (`agents/dqn.py QMCAgent`), full-MC targets; steepest-descent flip search scored by Q directly, **zero env cost/TAP calls in the search**; `value_fn = self` Trainer shim |

### Round-3 results (final policies, 50 shared-CRN episodes; anchors: valuedensity 4012M, ppo_surr 2936M, dcl_h5 3375M)

| arm | mean | p90 | travel/maint/risk % | note |
|---|---|---|---|---|
| dcl_h5_cpi | 4924M | 7687M | 57/32/11 | CPI mixture (α=0.5, 4 rounds) HURT vs dcl_h5 3375M |
| dcl_mb_h5_balanced / _reservoir | 5055M | 7622M | 59/30/11 | = FIFO **bit-for-bit** (policy.bin hash-identical): buffer never filled (3384 < 5000 after 6 rounds) → retention policy never triggered. Clean determinism replication; mechanism untested |
| **dqn** | **5377M** | 6119M | 30/53/17 | **best value-based cell ever** — plain TD(0), zero tuning, 5150 eps |
| dcl_mb_h5_decay | 5663M | 8578M | 57/26/17 | decay 0.7 hurt vs FIFO 5055M (shrinks effective data toward the 564 fresh states) |
| dqn_surr | 5743M | 7018M | 36/47/17 | surrogate-in-search slightly negative for DQN |
| **adp_surr_ns2** | **6898M** | 8356M | 59/41/0 | **new best ADP** (prev: look 7912M) |
| adp_surr_rank | 8291M | 11804M | 73/27/0 | mild gain vs base ~9611M |
| adp_surr_decomp | 9774M | 12187M | 66/34/0 | ≈ base; per-head split no unlock |
| adp_surr_symlog | 10610M | 14880M | 77/23/0 | hurt |
| adp_surr_buf_fifo | 12872M | 19009M | 74/26/0 | knockout base > fifo |
| adp_surr_hbase2 | 14861M | 20910M | 71/29/0 | (c) still backfires after the pure-heuristic fix (was 20.1G broken) |
| adp_surr_ns8 | 15151M | 19223M | 71/29/0 | |
| adp_surr_buf_lowerr | 17159M | 21290M | 74/26/0 | starved: 1698 eps in 11h (per-add argmin over 200k buffer) |
| adp_surr_ns16 | 22727M | 28999M | 78/22/0 | |
| qmc_symlog / qmc | 44974M / 56076M | | 90/9/0 | **catastrophic** — state-action Q argmin exploits OOD errors → over-acts (maint alone > heuristic total) |

**Findings:**
1. **Bootstrap horizon is THE value-based lever.** The n-step sweep is cleanly monotone:
   n=2 6898M < n=4 ~9611M < n=8 15151M < n=16 22727M — and DQN's TD(0) (the shortest
   possible bootstrap) is the best value-based cell at 5377M. The shorter the target looks
   ahead, the less the VFA's ranking errors compound. n=1 ADP is the obvious untested
   limit. DQN's cost profile also differs qualitatively (travel 30% vs ADP's 59–78%): it
   maintains proactively instead of over-preserving travel.
2. **Representation-side fixes don't unlock ADP.** Ranking VFA helps mildly (8291M),
   decomposed heads are neutral, symlog hurts, and the heuristic-state baseline still
   backfires even fit on pure-heuristic returns (14.9G — b_h likely absorbs real signal;
   a low-capacity b_h is the remaining variant). Target horizon dominates representation.
3. **QMC's collapse is an off-policy argmin pathology**, not an implementation bug: the
   flip search proposes action combinations the buffer never contains and the argmin
   exploits Q's OOD optimism → chronic over-acting (travel ~90%, maint alone exceeds the
   heuristic's total). Any retry needs a trust region (≤K flips off the seed action) or
   ensemble pessimism.
4. **CPI at fixed α=0.5 hurt DCL** (4924M vs 3375M): the deployed mixture keeps ~half the
   decisions on the previous round's policy, and labels are collected on-mixture.
   **Deploy-pure re-eval (local, 2026-07-31): the SAME snapshot with the mixture disabled
   scores 4690M** — disabling the deployment mixture recovers only ~5%, so the damage is
   in TRAINING (on-mixture labels anchored to the old policy), not deployment. The plain
   h5 iteration needs no conservatism at this scale; no CPI arm in round 4.
5. **The mini-batch retention arms never engaged** — capacity 5000 was unreachable in 6
   rounds (564 states/round), so balanced/reservoir = FIFO bit-for-bit and only decay
   differed (and hurt at 0.7). Retention experiments need capacity ≈ 2–3 rounds (~1500).
   Silver lining: the hash-identical policies across three independent Snellius jobs are
   a strong end-to-end determinism replication.
6. **ADP buffer strategy:** stochastic-knockout (base) > fifo (12.9G) > lowest_error
   (17.2G, but starved by O(n) per-add eviction — needs batched lazy eviction for a fair
   test).
7. **Scoreboard unchanged:** ppo_surr 2936M > dcl_h5 3375M > heuristic 4012M. Round 3
   produced no new champion but mapped the value-based design space: short-bootstrap TD
   is the only direction that closes on the heuristic from the value side.

## 9e. Round 4 — arms 50–65 (implemented 2026-07-31, awaiting dispatch)

16 arms off the round-3 findings; registry appended
(`configs/gen_sf20_surrogate_round4.py`, dispatch array **50–65**). Build-validated;
machinery unit-tested (`tests/test_round4_features.py`) and smoke-run end-to-end.
**Results land under `results/exp0_surr_round4/`** (the exp0_surr dir reached ~10 GB
over rounds 1–3; shared-CRN evaluation keys only on (phase, seed, episode), so
cross-folder comparisons stay exact). The continuation arm still READS its checkpoint
from the old `results/exp0_surr/sf20surr_dcl_h5/checkpoints/ep_2`.

**Exploit the winners:**

| arm | design |
|---|---|
| dcl_h5_cont | CONTINUATION of the dcl_h5 winner from its ep_2 checkpoint via the new `training.resume_from` (bypasses the hash match + complete flag; auto-detect of an interrupted continuation still wins). Budget raised to 250 000 s total; same run dir → continuous snapshot curve. **Snellius prerequisite: the original `results/exp0_surr/sf20surr_dcl_h5` dir (with `checkpoints/`) must still be present.** |
| dcl_ppo0 | DCL policy iteration seeded FROM the PPO champion: `heuristic_policy` = the new **`agent_type: 'pretrained'`** spec (rebuilds the agent from a source config's agent block + loads its artifacts; `PPOAgent.load` added). Round-0 rollout base = ppo_surr (2936M). |
| seqroll_ppo / seqroll_dclh5 | **Rollout-at-eval** upper-bound probes: `sequential_rollout` (adaptive Wilcoxon, full-horizon, CRN) wrapped around the frozen ppo_surr policy / dcl_h5 classifier. Eval-only (non-learner → run.py's final 50-episode CRN eval). Answers "how much does DCL lose by deploying the classifier instead of the rollout-improved policy?" — quality-first per the round-4 directive. **Prerequisite: upload `pretrained/` (staged locally: ppo_surr ~110 KB, dcl_h5 policy ~9 MB).** |

**Short-bootstrap sweep (the round-3 headline):** adp_surr_ns1 / ns3 (the untested limit
n=1); dqn_ns2 (**n-step TD implemented**: collection-time `Transition.tdn_*` annotations
via `_assign_nstep_td` — the buffer is sampled unordered so chains can't be rebuilt at
update time; n=1 reproduces TD(0) exactly, old pickles fall back per row); dqn_initpol
(search seeded from the warmstart heuristic); dqn_look (analytic-lookahead surrogate
features on the DQN's pre-decision representation); dqn_ui10 (update_interval 10 —
fresher targets).

**Mechanism re-arms:** adp_surr_hbase3 (weak b_h: depth 3 / 100 trees via
`agent.extra.hbase_xgb` → `set_state_baseline_params`); adp_surr_buf_lowerr2 (new
`'lowest_error_lazy'` buffer strategy — batched argpartition eviction; the round-3 arm was
starved by per-add O(n) argmin. New name; `'lowest_error'` semantics unchanged for old
runs); dcl_mb_h5_decay9 (milder 0.9); dcl_mb_h5_decayfull (decay 0.9 applied ONLY at
capacity, capacity 1500 ≈ 2.7 rounds so it can actually fill —
`DCLConfig.decay_only_when_full`); qmc_tr1 / qmc_tr1_symlog (trust region: `max_sweeps: 1`
= at most ONE flip off the heuristic seed action, directly attacking the OOD-argmin
pathology).

### Round-4 results (evaluated locally 2026-08-03; final snapshots, 50 shared-CRN episodes unless noted; anchors: valuedensity 4012M, ppo_surr 2936M, dcl_h5 3375M)

Eval protocol: post-hoc `evaluate_checkpoints.py --only-final` on the downloaded
snapshots (50 CRN episodes, 8 workers, laptop). seqroll_ppo is scored from its own
online `eval_episodes.csv` (30 of 50 episodes fit the 24 h wall — ~45 min/episode at
~764 adaptive full-horizon rollout sims per decision). **seqroll_dclh5 never ran**
(run dir has only config.json — the `pretrained/sf20surr_dcl_h5` upload
evidently wasn't on Snellius); the classifier-vs-teacher question stays open.
ppo_surr anchor re-verified locally from its archived per-episode CSV: 2936M exact.

| arm | mean | p90 | CV | travel/maint/risk % | note |
|---|---|---|---|---|---|
| **seqroll_ppo** (30 ep) | **2733M** | 2828M | 0.03 | 26/72/2 | **new best policy overall** — rollout-at-eval on frozen ppo_surr; paired on the same 30 CRN episodes: 2887M → 2733M, **+5.3%, wins 25/30, Wilcoxon p=6e-6** |
| dcl_ppo0 | 4346M | 7130M | 0.48 | 56/37/7 | DCL iteration FROM the PPO champion **collapsed it** (2936M → 4346M in 2 rounds) |
| dcl_h5_cont | 4661M | 7679M | 0.43 | 57/32/11 | continuing the dcl_h5 winner (rounds 3–5) **degraded it** (3375M → 4661M); OOS bal-acc plateaued ~0.53–0.55 |
| dcl_mb_h5_decay9 | 4879M | 7007M | 0.34 | 55/31/14 | mild gain vs round-3 mini-batch FIFO 5055M |
| **dqn_look** | **5139M** | 5693M | 0.10 | 35/51/13 | **new best value-based cell** (beats round-3 dqn 5377M): analytic-lookahead surrogate features on the pre-decision state |
| dqn_ns2 | 5670M | 6587M | 0.10 | 34/52/13 | 2-step TD ≤ TD(0): the bootstrap can't get shorter than TD(0) and n=2 already hurts |
| dqn_ui10 | 5678M | 6185M | 0.13 | 36/53/11 | fresher targets ≈ neutral |
| dcl_mb_h5_decayfull | 5968M | 9757M | 0.39 | 49/24/27 | decay-at-capacity produced the BEST label bal-acc of any DCL arm (0.62) and a WORSE policy |
| adp_surr_ns1 | 7914M | 10239M | 0.24 | 68/32/0 | n=1 breaks the monotone trend — **U-shape, n=2 is the ADP optimum** |
| adp_surr_ns3 | 9396M | 17954M | 0.50 | 66/34/0 | ≈ n=4 base (9611M) |
| qmc_tr1 | 9970M | 14905M | 0.47 | 76/24/0 | trust region contains the round-3 catastrophe (56G → 10G) but doesn't rescue QMC |
| dqn_initpol | 10296M | 14724M | 0.32 | 67/33/0 | policy-seeded search badly hurts DQN (5377M → 10296M) |
| qmc_tr1_symlog | 10670M | 20732M | 0.52 | 77/22/0 | |
| adp_surr_hbase3 | 13374M | 15951M | 0.21 | 70/30/0 | weak b_h still backfires (round-3 hbase2: 14861M) — the (c) heuristic-state baseline is dead |
| adp_surr_buf_lowerr2 | 13660M | 16462M | 0.21 | 70/30/0 | lazy eviction fixed the starvation (5689 eps vs 1698) and the mechanism is STILL bad: error-based retention curates against fresh on-policy states |

**Findings:**

1. **Rollout-at-eval is the round's headline: +5.3% on top of the strongest policy.**
   seqroll_ppo (sequential MC rollout, adaptive Wilcoxon, full horizon, CRN) improves the
   frozen ppo_surr champion 2887M → 2733M paired (25/30, p=6e-6) with a dramatic variance
   cut (CV 0.32 → 0.03). This is the classic rollout policy-improvement guarantee showing
   up empirically — but at ~45 min/episode it is an *eval-time construction*, not a
   deployable policy. The obvious follow-ups: amortize it back into the actor (expert
   iteration), and cheapen it (short-horizon + VFA tail, tighter budgets).
2. **Approximate policy iteration around a strong base is NOT monotone here.** Both
   "exploit the winner" arms went backwards: dcl_h5_cont 3375M → 4661M (3 extra rounds),
   dcl_ppo0 2936M → 4346M (2 rounds from the PPO seed). Mechanism: each DCL round
   re-imitates from scratch with the XGBoost per-asset classifier — the imitation gap
   (bal-acc ~0.55 on acting classes) exceeds the rollout improvement, and iterating
   compounds drift. dcl_h5's 3375M increasingly looks like a fortunate early stop, not a
   converged fixed point. Any further DCL work needs per-round policy evaluation +
   best-round deployment (checkpoint selection), not blind iteration.
3. **The label-quality ≠ policy-quality dissociation is now explicit:** decayfull achieved
   the campaign's best OOS balanced accuracy (0.62) and a worse policy (5968M) than
   decay9's 0.56/4879M. Optimizing the classifier's fit to its (biased, on-policy) label
   set does not optimize closed-loop cost.
4. **DQN: representation is the live lever, target tweaks are exhausted.** The lookahead
   surrogate features give the first clean representation win (5377M → 5139M, and the
   tightest tail of any learner: p90 5693M, CV 0.10); n-step (5670M), update freshness
   (5678M) are neutral-to-negative, and heuristic-seeded search is disastrous (10296M —
   the search anchors into the heuristic's high-travel basin it can't escape: travel 67%).
5. **The ADP n-step U-curve closes that thread: n=2 is the optimum** (ns1 7914M > ns2
   6898M < ns3 9396M < n=4 ~9611M < ns8 15151M). At n=1 the advantage signal drowns in
   single-epoch cost noise; beyond n≈2 VFA ranking errors compound. Even the optimum sits
   72% above the heuristic — the ADP-with-local-search family is mapped and closed.
6. **Both mechanism re-arms failed on the mechanism, not the plumbing** (hbase3 13374M,
   buf_lowerr2 13660M with healthy throughput). b_h baselines and error-based retention
   are dead ends for this problem.
7. **QMC trust region works as containment** (56G → 10G with max_sweeps=1) yet the ranking
   inside the trusted set is still wrong (travel 76%) — state-action Q on this feature
   space doesn't order single flips correctly. Retire.
8. **Scoreboard: seqroll_ppo 2733M > ppo_surr 2936M > dcl_h5 3375M (3-round snapshot — do
   not continue it) > heuristic 4012M > best value-based (dqn_look 5139M).** The
   surrogate keeps paying twice: it made ppo_surr possible (curriculum) and its lookahead
   features are the only thing that ever improved a value-based cell.

**Curve addenda (snapshot trajectories, evaluated post-hoc):**

- **dcl_h5_cont round-by-round** (50 CRN eps): round 3 = 4903M, round 4 = 4631M,
  round 5 = 4661M. The damage vs the 3375M round-2 policy is a **single immediate drop
  at round 3 followed by a flat plateau** — not gradual drift, and no recovery.
  Best-round selection over the continuation would simply return round 2; the
  "iterate the winner further" direction is definitively closed.
- **dqn_look full curve** (17 snapshots × 20 CRN eps, paired across snapshots): the mean
  never converges — it oscillates 4.5–6.9G with no trend after ~ep 2000. Best snapshot
  ep 5181 = **4520M (CV 0.08)** vs final 5199M on the same paired episodes: policy
  quality swings ~13% between consecutive VFA refits. Two implications: (i) even
  best-snapshot DQN (~4.5G) stays above the 4012M heuristic; (ii) the instability is
  the VFA itself, so a longer budget won't help — retire-with-control confirmed, though
  any reported DQN number should use snapshot selection on a validation block to avoid
  the final-snapshot lottery.

## 9f. Round-5 candidates (PROPOSED 2026-08-03 — not dispatched)

Ranked off the round-4 findings. Theme: **the rollout-improvement operator is the only
thing that beats strong policies here — make it deployable (amortize / cheapen), and
consolidate what the paper needs.**

**A. Expert iteration — amortize seqroll into the PPO actor (top priority).**
dcl_ppo0 failed because each round re-imitates from scratch with an XGBoost classifier
whose imitation gap (bal-acc ~0.55) exceeds the rollout improvement. The PPO actor does
not have that gap — it IS the base policy. So run the ExIt loop (Anthony, Tian & Barber
2017, *Thinking Fast and Slow with Deep Learning and Tree Search*, NeurIPS; Silver et
al. 2017, AlphaGo Zero) with the rollout wrapper as expert and the actor as apprentice:
collect rollout-improved (s, a) labels on training-phase episodes (short-horizon
rollouts for cheapness), BC-fine-tune the actor toward them (machinery =
`curriculum_phase0_mode: 'bc'`), evaluate each iteration on a small CRN block, deploy
the best iterate (finding 2: iteration is not monotone — selection is mandatory).
Moderate glue code; highest expected payoff (2733M exists as the target to amortize).

**B. Cheapen rollout-at-eval: horizon ladder (config-only).** seqroll_ppo with
`rollout_horizon` 5/10/20 (vs round-4 full ~188) ± tighter adaptive budget
(max_rollouts 40, p_threshold 0.05). dcl_h5's oracle already showed h=5 rollouts carry
signal. Answers: how much of the +5.3% survives at 10–40× less eval compute — i.e. the
deployable operating point of the planner. Also fixes the 30/50-episode truncation.

**C. seqroll_dclh5 re-dispatch (config exists).** The round-4 no-show. Upload
`pretrained/sf20surr_dcl_h5` first; verifies the classifier-vs-teacher gap that
finding 2 infers indirectly.

**D. DCL best-round deployment (eval-side only).** Evaluate EVERY round snapshot of the
existing dcl_h5 / dcl_ppo0 / decay9 runs on a selection block of CRN episodes, deploy
argmin round, report on a disjoint episode block (no new training; guards selection
bias). Turns finding 2's "lucky early stop" into a method. Candidate quick win: some
intermediate dcl_ppo0/dcl_h5_cont round may already sit between 2936M and 3375M.

**E. PPO consolidation.** (1) `ppo_look`: the K-step analytic-lookahead congestion
features (the one representation win, finding 4) appended to the PPO observation.
(2) 3-seed replication of ppo_surr (paper error bars over *training* seeds — currently a
single training run replicated only across eval episodes).

**F. Learned heuristic selection (machinery just landed).** `action_gen: 'portfolio'`
(PortfolioGenerator, `configs/sf20surr_adp_portfolio.json`): V' only ranks K expert
proposals — incl. `pretrained` ppo_surr as a member — instead of constructing actions
by local search. Tests whether the VFA that fails at 4^N construction suffices for
K-way selection (parallel-rollout dominance, Chang, Givan & Chong 2004); the
`portfolio_choice` log shows *where* the members disagree, which is paper-grade
analysis of what RL adds over heuristics.

**G. True DAgger for the imitation loop (user-added 2026-08-03).** DCL refits each
round predominantly on fresh labels, so the apprentice drifts onto its own mistakes —
the round-4 degradation signature. True DAgger (Ross, Gordon & Bagnell 2011, *A
Reduction of Imitation Learning and Structured Prediction to No-Regret Online
Learning*, AISTATS): aggregate ALL rounds' labels without eviction, with each round
labeling states visited by the CURRENT policy; refit on the aggregate. No-regret
guarantee directly targets the observed instability. Composes with A (ExIt apprentice)
and D (best-round deployment); optional refinement: weight labels by the oracle's
Wilcoxon confidence so noisy "improvements" don't get imitated at full strength.

**H. Decoupled acting/learning + gated promotion + warm-start boosting for ADP/DQN
(user-added 2026-08-03).** Attack the refit-churn oscillation (dqn_look swings 4.5–6.9G
between consecutive refits) with three composable pieces: (i) **decouple**: act with a
frozen VFA while the learner fits candidates in the background; (ii) **gate**: promote
the candidate only if it beats the incumbent on a small paired-CRN validation block
(10–20 eps — cheap and low-variance under shared CRN). A rejected refit is NOT wasted
budget: its collected transitions stay in the buffer and feed the next candidate, and
repeated rejections are the plateau signal for early stopping; (iii) **warm-start
boosting**: instead of from-scratch XGBoost refits, continue boosting onto the
incumbent model (`xgb_model=` continuation) with few trees per refit, and drop the
oldest X% of trees each refit (booster slicing) so total model size stays bounded — a
sliding window over boosting rounds that turns each refit into a small step on a
persistent model rather than a full function resample.

**I. Architecture gaps (see §9f-Q below): monotone-constrained XGBoost VFA
(config-cheap) and a graph-structured (GAT/GNN) value fn or actor (the structural
bet; `BDQGenerator(use_gat=True)` is the existing stub).**

**Retire** (mapped, closed): ADP local-search n-step/baseline/buffer variants, QMC,
DQN target tweaks (ns2/ui10/initpol), DCL blind continuation, CPI. Keep dqn_look as
the value-based control; its snapshot curve shows oscillation without trend, so no
budget extension — but report it with validation-block snapshot selection (see §9e
curve addenda).

## 9g. Round 5 — arms 66–81 (IMPLEMENTED 2026-08-03, dispatched 2026-08-04, evaluated 2026-08-06 — results below)

15 arms off §9f, registry appended (`configs/gen_sf20_surrogate_round5.py`, dispatch
array **66–80**). All build-canaried; machinery unit-tested
(`tests/test_round5_features.py`, 15 tests) and the full suite passes (201).
Results land under `results/exp0_surr_round5/`.

**Snellius prerequisites:** upload `pretrained/` — BOTH
`sf20surr_ppo_surr` (exit + portfolio + seqroll arms) AND `sf20surr_dcl_h5`
(the seqroll_dclh5 re-dispatch; its round-4 no-show was exactly this missing upload).

| arm | design | machinery |
|---|---|---|
| exit_ppo | **Expert iteration** (§9f-A): seqroll expert (h=10, adaptive) around the CURRENT actor → true-DAgger label aggregate → `PPOAgent.bc_fit` (actor-only CE) → paired-CRN gate, promote-iff-better. 6 iterations, 16 label eps each | `training/exit_trainer.py`, `PPOAgent.bc_fit` |
| seqroll_ppo_h5/h10/h20 | rollout-horizon ladder on the 2733M winner (§9f-B): deployable operating point | config-only |
| seqroll_dclh5 | re-dispatch of the round-4 no-show (§9f-C) | config-only |
| dcl_h5_dagger | true DAgger (§9f-G): FIFO label buffer with unreachable capacity ⇒ unbounded aggregation, refit on ALL rounds' labels; 6 rounds, 250 ks | config-only (fifo + cap 1e9) |
| dqn_look_gated / adp_ns2_gated | gated VFA promotion (§9f-H): acting VF frozen; candidate promoted iff it beats the incumbent's cached score on a 16-ep paired-CRN "gate" block (phase disjoint from training + reporting eval) | `training.gated_updates` / `gate_episodes`, `Trainer._gated_update` |
| dqn_look_warm | warm-start boosting (§9f-H iii): 200 trees/refit onto the incumbent booster, 2000-tree cap, oldest-first slicing (repair-by-continuation within the same fit) | `agent.extra.vf_warm_refit` |
| adp_ns2_mono / dqn_look_mono | monotone-constrained XGB V' (§9f-I): non-decreasing in every d_i, n_fail_i | `agent.extra.monotone_vf` |
| adp_ns2_sep | SeparableValueFn (§9f-I): per-asset additive ridge basis + global concurrency coupling (Powell-style; variance-vs-structure probe) | `value_fn: 'separable'` |
| dqn_gnn | GNNValueFn (§9f-I): 2-layer GAT over the 38-link graph (assets + non-asset links), sum-pooled asset embeddings; first architecture that sees topology | `value_fn: 'gnn'`, `agents/fn/gnn_value_fn.py` |
| adp_portfolio_ppo | learned heuristic selection (§9f-F): PortfolioGenerator over {valuedensity, reactive, worstfirst, leadtime, **pretrained ppo_surr**}, n=2 targets, gated | `action_gen: 'portfolio'` |
| ppo_surr_s43 / s44 | champion training-seed replication (§9f-E) | config-only |
| dqn_look_thin (arm 81) | **lasso-thinned VFA** (local `lasso_thinning` library — sibling project `Lasso_ensemble_thinning/`, its RL case study was built on THIS project's episodes): warm boost-on pool (200 trees/refit, cap 2000) + LARS-path thinning with the episode-GROUPED no-loss certificate (tolerance 0, cv) after every refit; predict served by the COMPILED pruned booster (~10-60 trees, native speed in the action-search hot path), full-pool fallback when the certificate fails. Library findings baked in: grouping+boosting only pay off together; min_trees beats best_loss on episodic data. dqn_look_warm = the warm-only control isolating the thinning effect. **Snellius prerequisite: `pip install -e` the Lasso_ensemble_thinning repo.** | `agent.extra.vf_thinning`, `Transition.episode` provenance, `ValueFn.set_fit_groups` |

Gate/DAgger notes: DCL's canonical mode fits each round ONLY on fresh labels
(the round-4 degradation mechanism); 'dagger' = the existing FIFO buffer with a
capacity that never evicts. The rejected-fit concern (see chat 2026-08-03): a
gate rejection discards only the fit — its collected transitions stay in the
buffer/aggregate for the next candidate, and consecutive rejections are the
plateau/stop signal.

### Round-5 results (evaluated locally 2026-08-06; final snapshots, 50 shared-CRN episodes; anchors: clairvoyant 1653M, valuedensity 4012M, ppo_surr 2936M, dcl_h5 3375M, round-4 seqroll_ppo 2733M on 30 eps)

Protocol = round 4: post-hoc `evaluate_checkpoints.py --only-final --n-episodes 50
--workers 8` on the downloaded snapshots (laptop); PPO replicates + seqroll ladder scored
from their online `eval_episodes.csv` (all completed 50/50 episodes), discounted at
γ_pe = 0.97^0.5 with `utils.metrics.cost_summary`. Pipeline validated by reproducing the
ppo_surr anchor to the digit (2936M, n=50). ⚠️ Code state behind these numbers is still
uncommitted (record the hash before any paper use). Mirror of this table + paired stats:
paper workspace `notes\round5-results-2026-08-06.md`.

| # | arm | mean | p50 | p90 | cvar10 | CV | note |
|---|---|---|---|---|---|---|---|
| 1 | **adp_portfolio_ppo** | **2450M** | 2339M | 2587M | 3469M | 0.22 | **new best overall — deployable (~2 s/ep)** |
| 2 | seqroll_ppo_h20 | 2512M | 2485M | 2637M | 2725M | 0.04 | best tail everywhere; 50/50 wins vs champion |
| 3 | seqroll_ppo_h10 | 2536M | 2529M | 2719M | 2776M | 0.05 | |
| 4 | seqroll_ppo_h5 | 2656M | 2620M | 2944M | 3105M | 0.08 | |
| 5 | exit_ppo | 2936M | 2886M | 3183M | 3580M | 0.11 | ≈ its seed champion (p=0.28); ran only ~3 h of 24 h (6 snapshots, last t=10837s) — under-trained, re-run before verdict |
| 6 | ppo_surr_s43 | 2973M | 2916M | 3323M | 3570M | 0.09 | seed replicate, re-scored 2026-08-14 on the SHARED seed-42 scenarios (see correction below): tie with s42 (p=0.31) |
| 7 | ppo_surr_s44 | 3003M | 2939M | 3201M | 3616M | 0.09 | seed replicate, re-scored: +2.3% vs s42, wins 17/50 (p=0.028) — small but nominally significant |
| 8 | dcl_h5_dagger | 3458M | 3257M | 4923M | 5386M | 0.26 | stable across rounds (no round-4-style collapse) but ≈ dcl_h5 3375M |
| 9 | dqn_look_gated | 5600M | 5369M | 7023M | 7632M | 0.18 | gate does not rescue: worse than plain dqn_look 5139M |
| 10 | dqn_look_mono | 8548M | 8022M | 11461M | 13456M | 0.25 | monotone constraint hurts badly |
| 11 | adp_ns2_gated | 8561M | 8210M | 11808M | 14301M | 0.32 | |
| 12 | adp_ns2_mono | 9004M | 8567M | 11694M | 15306M | 0.29 | |
| 13 | adp_ns2_sep | 9954M | 9927M | 12557M | 14464M | 0.23 | separable structure loses too much |
| 14 | dqn_look_warm | 15204M | 15090M | 18931M | 21021M | 0.19 | warm-start boosting backfires |
| 15 | dqn_look_thin | 151387M | 150426M | 164390M | 171349M | 0.08 | **catastrophic** (QMC-scale blow-up) |
| — | dqn_gnn | — | — | — | — | — | **no result**: died ~57 min in; single checkpoint (ep 924) with 0-byte `agent/theta_prev.pkl` (crash mid-checkpoint-write), no snapshots — diagnose Snellius job log |
| — | seqroll_dclh5 | — | — | — | — | — | **no run dir in the returned tarball — second consecutive no-show** despite the pretrained upload note above; check dispatch/registry on Snellius |

Paired (shared-CRN, Wilcoxon; values CORRECTED 2026-08-14, see below): portfolio vs
ppo_surr **−16.5%** (47/50, p=2.8e-10); portfolio vs seqroll_h20 **−2.5%** (42/50,
p=6.7e-6); h20/h10/h5 vs ppo_surr −14.4%/−13.6%/−9.5% (50/50, 49/50, 47/50; p ≤ 6.3e-11);
h20/h10/h5 vs round-4 full-horizon seqroll on its 30 eps −8.4%/−8.0%/−3.9% (29/30, 27/30,
22/30); s43 vs s42: tie (p=0.31); s44 vs s42: +2.3% (p=0.028).

**Correction (2026-08-14).** Two evaluation-protocol bugs were found while designing Exp 1
and are fixed in code (see EXPERIMENTS.md W1 + `tests/test_eval_seed.py`): (a) evaluation
scenarios were keyed on the run's own seed, so the original s43/s44 "paired" stats compared
DIFFERENT scenario sets (their own-scenario means, 2915M/2958M, were valid but unpaired);
(b) the parallel eval path returned episodes in completion order, so snapshot-arm
`eval_summary.csv` episode indices were only approximately CRN-aligned. All snapshot arms
were re-evaluated with corrected indexing (all means reproduced exactly) and s43/s44 were
re-scored on the shared seed-42 scenarios via `evaluate_checkpoints.py --agent-dir`.
The table and paired lines above show the corrected values; every qualitative conclusion
survives, with one nuance — on shared scenarios the seed spread is 2936/2973/3003M and s44
is nominally (not just noisily) slightly worse than s42.

Findings:
1. **New champion: adp_portfolio_ppo (2450M), and it is deployable.** Learned selection over
   expert proposals beats both the frozen champion and the best eval-time rollout
   construction — at ~2 s/episode. Tail caveat: cvar10 3469M / CV 0.22 vs h20's 2725M / 0.04
   — **mean-champion and tail-champion are now different methods** (risk/cost trade-off).
2. **Short-horizon + VFA tail strictly dominates full-horizon rollout** (§9f-B confirmed):
   every h-variant beats the round-4 full-horizon run on its own episodes while finishing
   50/50 within the same wall; monotone in h with diminishing returns (h10→h20: −0.9%).
3. **The champion is seed-robust** — on shared scenarios (corrected 2026-08-14):
   2936/2973/3003M for s42/s43/s44, a ≤2.3% spread; s42 is nominally best (s44 worse at
   p=0.028) but the effect is small — round-3's headline is not a lucky seed.
4. **ExIt: null so far, but under-trained** — the actor changed (per-episode deltas up to
   17.6%) with zero net effect (p=0.68); only ~3 h of budget consumed. Re-run before
   declaring §9f-A dead.
5. **True DAgger fixes DCL's iteration instability** (3458M flat vs round-4's 4661M collapse)
   **but does not advance it** — the imitation gap, not label staleness, is the binding
   constraint now.
6. **All five VFA rescue mechanisms failed** (gated ×2, monotone ×2, separable, warm-boost,
   lasso-thin catastrophic). With §9d's horizon result this closes the value-based family:
   dqn_look 5139M is its ceiling on sf20.
7. Exp-0 screening is hereby CLOSED. Champion set for the multi-seed confirmatory
   experiment: portfolio, seqroll_h20, ppo_surr, dcl_h5, valuedensity, clairvoyant (+ dqn_look
   as the value-based representative if page budget allows).

### §9f-Q. Architecture inventory — tried vs. missing (2026-08-03)

**Tried (value side, ADP/DQN/QMC):** flat-XGBoost V' (base), NeuralValueFn MLP
(normalized; wanders, never converged), RankingValueFn (LambdaRank+isotonic; mild
gain), DecomposedValueFn (mr/travel two-head; neutral), QMC state-action XGBoost
(collapsed; trust region contains but doesn't fix), plus representation add-ons:
surrogate static/lookahead features (lookahead = the one win), epoch/heuristic-state
advantage baselines, symlog transforms. **Tried (policy side):** DCL per-asset
classifier {xgboost, nn} × 3 action-search decompositions; PPO actor {flat,
per_asset}; PortfolioGenerator (K-way heuristic selection; built 2026-08-03, untested).

**Missing — ranked:**

1. **Graph-structured VF/actor (GAT/GNN over the road network).** Every current
   architecture is flat or per-asset-with-global-means: NO model sees the network
   topology, yet congestion synergy between links sharing routes IS the coupling that
   drives ~79% of cost and the entire anticipation gap (sf20 was *designed* around
   synergy). `BDQGenerator(use_gat=True)` is already stubbed. Literature: Veličković
   et al. 2018 (GAT); Khalil/Dai et al. 2017 (structure2vec for combinatorial opt);
   Bengio, Lodi & Prouvost 2021 (ML-for-CO survey). The structural bet.
2. **Monotonicity-constrained XGBoost V'** (`monotone_constraints`: cost-to-go
   non-decreasing in each d_i and n_fail_i). Near-zero cost, directly attacks the
   act-vs-wait ranking errors — a wrong sign on ∂V'/∂d_i is exactly an over-preserve
   decision. Untried anywhere in the campaign.
3. **Pessimistic ensemble VFA** (min/quantile over a small bootstrap ensemble) —
   flagged in round 3 for QMC's OOD-argmin pathology, never run; also damps refit
   churn (composes with H).
4. **Distributional/quantile value head** (episode cost CV 0.2–0.5, heavy tails; XGBoost
   quantile objective exists) — enables CVaR-aware action ranking, ties to the paper's
   risk-reduction finding on the noisy instance.
5. **Permutation-equivariant attention (set-transformer) actor/VF** — between per-asset
   and GNN; transfers across N (Amsterdam later) without retraining input dims.
6. **Separable per-asset spline/linear V' + explicit travel coupling term** — the
   classic interpretable ADP decomposition (Powell); the decomposed VF split by cost
   component, never by asset.

## 10. Annotated bibliography (anchors; verify exact venues before citing)

- Bosch, van Heeswijk, Rogetzer, Mes (2025). *Machine Learning Predictions for Traffic
  Equilibria in Road Renovation Scheduling.* arXiv:2506.05933. — The surrogate itself.
- Temizöz, Imdahl, Dijkman, Lamghari-Idrissi, van Jaarsveld (2025). *Deep Controlled
  Learning.* EJOR / arXiv:2011.15122. — DCL.
- Janner, Fu, Zhang, Levine (2019). *When to Trust Your Model: Model-Based Policy
  Optimization.* NeurIPS / arXiv:1906.08253. — Model bias & exploitation control.
- Sutton (1990). *Dyna.* — Classic learned-model RL, contrast case.
- Jin (2011). *Surrogate-assisted evolutionary computation.* Swarm & Evol. Comp. — Model
  management, screen-and-verify.
- Peherstorfer, Willcox, Gunzburger (2018). *Survey of multifidelity methods.* SIAM Review.
  — Fidelity-management taxonomy.
- Giles (2008). *Multilevel Monte Carlo path simulation.* Oper. Res. — Two-level estimators.
- Peherstorfer, Willcox, Gunzburger (2016). *Optimal model management for multifidelity
  Monte Carlo.* SIAM J. Sci. Comput. — Control-variate fidelity weighting.
- Karnin, Koren, Somekh (2013). *Almost optimal exploration in multi-armed bandits.* ICML.
  — Sequential Halving (already in the code).
- Poiani, Metelli, Restelli (2022). *Multi-Fidelity Best-Arm Identification.* NeurIPS. —
  MF-SH justification.
- Li, Jamieson, DeSalvo, Rostamizadeh, Talwalkar (2018). *Hyperband.* JMLR /
  arXiv:1603.06560. — Budgeted successive halving.
- Kandasamy et al. (2016). *Multi-fidelity multi-armed bandits / MF-GP-UCB.* NeurIPS.
- Maron & Moore (1994). *Hoeffding races.* NeurIPS. — Racing/verification.
- Kim & Nelson (2001). *A fully sequential procedure for indifference-zone selection in
  simulation.* ACM TOMACS. — Ranking & selection / indifference zone (§3.1 stopping rule).
- Chen, Lin, Yücesan, Chick (2000). *Simulation budget allocation for further enhancing the
  efficiency of ordinal optimization.* J. DEDS. — OCBA (budgeted variant of §3.1).
- Angelopoulos & Bates (2023). *Conformal prediction: A gentle introduction.* Found. Trends
  ML / arXiv:2107.07511. — Distribution-free residual calibration for the §3.1 test.
- Barreto et al. (2017). *Successor features for transfer.* NeurIPS / arXiv:1606.05312. —
  Cost-component value decomposition.
- Powell (2011). *Approximate Dynamic Programming.* — Basis functions, post-decision states.
- Bertsekas & Tsitsiklis (1996). *Neuro-Dynamic Programming.* — VFA foundations; rollout.
- Ross, Gordon, Bagnell (2011). *DAgger.* AISTATS / arXiv:1011.0686. — On-policy label
  harvesting analogy for surrogate refresh.
- Cutler, Walsh, How (2015). *Real-world RL via multifidelity simulators.* IEEE T-RO. —
  Fidelity-chain policy transfer (PPO curriculum framing).
- Kleijnen (2009). *Kriging metamodeling in simulation.* EJOR; Barton & Meckesheimer (2006).
  *Metamodel-based simulation optimization.* — Metamodeling tradition.
- Hooker (2007). *Generalized functional ANOVA.* JCGS — factored surrogate (I5).
- Boros & Hammer (2002). *Pseudo-Boolean optimization.* Discrete Appl. Math. — I5 solver
  structure.
- Prajapati & Guler (2025). *Surrogate-Modeling for Pavement Maintenance Scheduling.* Data
  Science for Transportation. — Closest related work (GA + XGBoost surrogate).
- Yao et al. (2024). *MARL for interdependent highway pavement networks.* CACAIE 39. —
  Exact-equilibrium MARL contrast.
- *Accelerating RL Training Using Simulation Surrogate Models* (2026). arXiv:2605.27556. —
  Recent surrogate-pretraining for RL.
