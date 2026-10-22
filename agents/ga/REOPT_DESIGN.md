# Re-optimization of a fixed schedule in a live MDP — literature and design options for the GA planner

> Status 2026-09-28: PROPOSAL; **decisions taken the same day (synthesis `decisions.md` D20):** warm start always (no cold re-optimization; M2 'repair' is the zero-budget limit, not a separate method; M3 freeze not pursued for now); periodic k ∈ {1, 2, 5, 10, 20}; equal AND proportional per-round budgets; event trigger = a free asset at/above θ crossing a 1/K condition band (K = the Markov twin's state count at that CV level); 48 h per episode, 50/50 initial/re-opt. Nothing built yet. Companion to `DESIGN.md` (receding-horizon
> planner), `ANALYTICAL_DESIGN.md` (analytic fitness) and the synthesis paper's `decisions.md`
> (D13–D19). The paper's static method is "a fixed schedule, re-optimized as information
> arrives"; this note fixes what "re-optimized" means, grounded in the rescheduling and
> rolling-horizon literature, and lists the implementation options in `agents/ga/`.

## 1. What the literature calls this

**One object, five research communities.** Planning a full schedule now and revising it as the
state is revealed is, depending on the community:

| community | name | key references |
|---|---|---|
| optimal control / DP | open-loop feedback control (OLFC): re-solve an open-loop problem from the observed state, apply the first action | Bertsekas, *Dynamic Programming and Optimal Control* vol. I, §6.2 (OLFC ≥ open-loop by construction); Bertsekas & Tsitsiklis 1996 (rollout as a one-step variant) |
| control | model predictive / receding-horizon control (MPC): finite-horizon re-solve each step, apply first move | Ernst et al. 2009 (RL vs. MPC in a common framework: MPC = model-based re-optimization, RL = learned closed-loop policy — the exact static/dynamic contrast of this paper) |
| operations management | rolling-horizon decision making; forecast / solution horizons; frozen intervals | Sethi & Sorger 1991 (why re-planning is rational when forecasting is costly); Chand, Hsu & Sethi 2002 (classified bibliography, >200 papers); Sridharan, Berry & Udayabhanu 1987 (freezing part of the schedule: stability vs. cost, *schedule nervousness*) |
| scheduling / manufacturing | rescheduling: **strategies** (predictive-reactive vs. dynamic), **policies** (periodic / event-driven / hybrid), **methods** (schedule repair vs. complete regeneration) | Vieira, Herrmann & Lin 2003 (the framework everyone cites); Bierwirth & Mattfeld 1999 (GA rescheduling on a rolling basis); Branke & Mattfeld 2005 (anticipation: optimize the *flexibility* of the current plan for future re-planning) |
| project scheduling | proactive (robust baseline) + reactive (repair / re-optimize) scheduling; robustness measures | Herroelen & Leus 2005 (survey); Satic, Jacko & Kirkbride 2022 (policies for the dynamic *stochastic* RCMPSP evaluated as MDP policies — closest cousin of our setting; DB id 76) |
| dynamic vehicle routing | periodic vs. continuous re-optimization; multiple scenario approach (MSA) with consensus; route plans as the decision object of an MDP | Pillac et al. 2013 (review; periodic/continuous re-optimization taxonomy); Bent & Van Hentenryck 2004 (MSA); Ulmer, Goodson, Mattfeld & Thomas 2020 ("route-based MDP": the plan is part of the state, re-planning is the action — our intent matrix is exactly that) |
| stochastic optimization (unifying) | *direct lookahead policies* (deterministic DLA / stochastic SLA) vs. *policy function approximations* (PFA) vs. VFA / CFA | Powell 2019 (four policy classes); Kleywegt, Shapiro & Homem-de-Mello 2002 (SAA — what `mode='saa'` implements) |
| infrastructure maintenance | rolling-horizon risk-based maintenance planning | Consilvio, Di Febbraro & Sacco 2020 (rail: stochastic degradation, rolling horizon absorbing new information and delays — the nearest domain precedent) |
| ML + optimization | offline plan + online repair integration | De Filippo, Lombardi & Milano 2021 (JAIR: when and how offline optimization and online decisions should be integrated) |

**How to frame it in the paper (Powell's taxonomy).** The static GA with re-optimization is a
*stochastic direct-lookahead policy* — at each decision epoch it solves an approximate
lookahead model (an open-loop plan evaluated in expectation under the belief, `ANALYTICAL_DESIGN.md`)
and executes its first row; PPO is a *policy function approximation*; the clairvoyant is the
perfect-information bound. The static/dynamic contrast is then not "optimization vs. learning" but
"re-solve a lookahead model online vs. learn a closed-loop policy offline", which is precisely
Ernst et al.'s MPC-vs-RL question transplanted to a combinatorial maintenance MDP. Re-optimization
*frequency* interpolates between the pure static plan (never re-solve) and full receding-horizon
control (re-solve every epoch).

**What the literature says about the knobs we will vary.**
- *Frequency.* Periodic re-optimization trades cost for stability (Vieira 2003; Sridharan 1987);
  more frequent re-planning never hurts expected cost in the OLFC sense but raises nervousness
  and compute. Event-driven policies re-plan only when a disruption exceeds a threshold; hybrids
  are the practical norm (Vieira 2003; Pillac 2013).
- *Repair vs. regenerate.* Repair (minimal perturbation: shift/insert the affected activity)
  preserves stability and is cheap; regeneration finds better schedules but destabilizes
  commitments (Vieira 2003; Herroelen & Leus 2005).
- *Frozen / commitment horizon.* Freezing the first part of the schedule models lead times and
  bounds nervousness at a measurable cost (Sridharan 1987 and the MPS literature).
- *Anticipation.* A plan optimized only for expected cost may be brittle to re-planning; Branke &
  Mattfeld 2005 add a flexibility term so that later re-optimizations start from a good
  neighbourhood. Our belief fitness already optimizes expected cost; anticipation would be a
  secondary term (not proposed for the first experiments).
- *Scenario consensus vs. expectation.* MSA (Bent & Van Hentenryck 2004) re-plans by consensus
  among scenario-optimal plans; with an analytic expectation (belief mode) that machinery is
  unnecessary — a point worth one sentence in §4.

## 2. What exists in `agents/ga/` today

- **Policy:** periodic, `reopt_every` epochs; the first round at t = 0 (`init_frac` of the
  budget), later rounds get budget ∝ remaining horizon (`budget.py`); rounds allotted less than
  `min_round_budget_s` are skipped with carry-over.
- **Method:** complete regeneration, warm-started from the shifted elite genomes of the previous
  round plus the constructive seeds and a targeted *repair* seed (`force_renovate_failed`: any
  currently-failed asset the plan does not renovate within `reseed_lead_epochs` gets
  renovate-now) — i.e. repair is already one candidate in the regeneration population.
- **Lookahead model:** `mode='analytical'` (expected cost, exact) or `'saa'`; observed root at every
  round (D16).
- **Not present:** event-driven triggers, a frozen window, repair-only re-planning, stability
  metrics, a "never re-optimize" switch (`reopt_every` ≥ horizon gives it implicitly).

## 3. Proposed implementation (all inside `agents/ga/`)

### 3.1 Re-optimization policies (`GAConfig.reopt_policy`)

| id | policy | knob | trigger / cadence |
|---|---|---|---|
| **P0** | `'never'` | — | one plan at t = 0, executed open-loop (the proactive endpoint; `reopt_every = ∞`) |
| **P1** | `'periodic'` (exists) | `reopt_every` k | re-solve at t = k, 2k, … (k = 2 is annual, k = 1 every epoch) |
| **P2** | `'event'` | `reopt_trigger_rel` δ, `reopt_on_failure` | re-solve when (a) an asset is observed failed that the plan did not expect (planning-time $P^{\mathrm{emerg}}$ below a threshold, or simply: failed and not renovated within `reseed_lead_epochs`), or (b) the **staleness test** fires: the current plan's expected remaining cost, re-evaluated from the observed state with the belief evaluator (one `simulate_analytical` call, patterns from the cache), exceeds the value predicted for this epoch at planning time by more than δ (relative). (b) is a value-of-information proxy in the spirit of Sethi & Sorger. |
| **P3** | `'hybrid'` | k and δ | periodic floor plus event triggers (Vieira's hybrid; the practical recommendation) |

The staleness test is cheap because the belief evaluation of one plan is milliseconds and the
travel term is fully cached (deterministic closure trajectory).

**Trigger-rate formula (2026-09-28, validated against simulation).** Under a reactive policy
(renovate at failure), with the event "a free asset at condition $\ge\theta$ crosses a band of
width $1/K$" and $K$ the Markov twin's state count at the CV level, each asset produces
$n_\theta = K - \lceil \theta K \rceil$ crossings per cycle (one per state left above $\theta$,
the transition into failure included) over a cycle of $\bar L + \bar D$ epochs
($\bar L = e^{\mathrm{fail}}/\Delta t$, $\bar D$ = mean renovation duration in epochs). Assets are
independent, so

$$P(\text{trigger in an epoch}) \;\approx\; 1 - \exp\!\Big(-\,N\,\frac{K - \lceil \theta K\rceil}{\bar L + \bar D}\Big),
\qquad E[\#\text{rounds}] \approx H \cdot P.$$

Checked on the ana20 ladder ($N=20$, $\bar L = 28$, $\bar D = 6.9$): formula vs. simulation
within 0.05 for every (CV, $\theta$) cell except the Gamma twin at CV 0.5, $\theta=0.9$
(formula 0.00, simulated 0.21: with $K=5$ no state lies at or above 0.9, but the continuous
condition can, and its large increments then jump straight to failure). For a non-reactive
policy that renovates at condition $\theta_{\mathrm{ren}} < 1$ replace $K - \lceil\theta K\rceil$
by $\max(0, \lceil\theta_{\mathrm{ren}} K\rceil - \lceil\theta K\rceil)$ and $\bar L$ by the
mean time to reach $\theta_{\mathrm{ren}}$ — the reactive rate is an upper bound. In the
event-driven policy the expected number of *future* rounds at epoch $t$ is
$(H - t)\,\hat p$ with $\hat p$ the formula's $P$ shrunk toward the empirical rate observed so
far; that count is what the budget rule below divides the remaining pool by.

**Budget accounting (BUILT 2026-09-28, `budget.py`).** Two pools (initial / re-optimization,
`init_frac`). Every re-optimization round is budgeted from the pool's *remaining* seconds over
the rounds still to come, this one included: `'equal'` gives remaining / #future, `'proportional'`
gives remaining × (L − t) / Σ (L − t′). The round's actual wall-clock (including the overrun of
its last generation) is charged back, so errors never compound; rounds below
`min_round_budget_s` are skipped and their share flows forward. Event-driven rounds pass their
expected future rounds to `round_budget(t, future=...)`. Tests: `tests/test_ga.py::test_budget_*`.

**Event policy (BUILT 2026-09-29, `agents/ga/reopt.py`, `GAConfig.reopt_policy`
∈ {periodic, event, hybrid}).** Trigger = a free asset with condition ≥ `reopt_event_threshold`
crosses a band of width `reopt_event_band` (0 → 1/K of the env config; Gamma instances set the
twin's 1/K) between two consecutive observed states; reaching failure counts;
`reopt_event_lead` = m > 0 suppresses assets the current plan renovates within m epochs. Event
rounds are budgeted from the remaining pool over the expected future rounds
`(H − t)·p̂`, p̂ = formula shrunk toward the observed rate (`reopt_event_prior_epochs`).
Hybrid = periodic rounds (they take precedence at scheduled epochs) plus event rounds; the
periodic future is merged into the divisor. Metrics: `ga_reopt_count`, `ga_reopt_trigger`,
`ga_trigger_epochs`, `ga_trigger_prior_p`, `ga_nervousness_last/mean` (window
`nervousness_window`). Tests: `tests/test_ga.py::test_event_*`, `test_trigger_rate_*`,
`test_nervousness_*`, `test_agent_event_and_hybrid_policies`.

**Threshold ladder (2026-09-29).** With band 1/K the trigger probability is quantized by the
number n = K − ⌈θK⌉ of bands above θ; θ_n = (K − n)/K − ε selects the top n states. Predicted P
per epoch at N = 20: reactive cycle (34.9 epochs) n = 1/2/3 → 0.44/0.68/0.82; a clairvoyant-like
cycle (53 epochs: 71 renovations per episode) → 0.31/0.53/0.68. P ≈ 0.1 is not reachable by θ
alone (it needs ≈ 0.2 crossings per asset-cycle); use `reopt_event_lead` to suppress crossings
the plan already handles, and measure the realized rate from `ga_trigger_epochs`.

**Dry run (2026-09-29; `results/_dry_event/dry_run_event_2026-09-29.csv`).** ana20 ladder, all
ten instances × top-1/2/3 thresholds, lead 0, belief mode, event policy, 60 s budget 50/50, null
TAP, one episode each. Realized trigger probability per epoch:

| family | top 1 | top 2 | top 3 |
|---|---|---|---|
| Gamma (CV 0.05 … 0.5) | 0.08–0.14 | 0.22–0.34 | 0.38–0.51 |
| Markov (CV 0.05 … 0.5) | 0.26–0.39 | 0.34–0.67 | 0.44–0.79 |

Gamma lands on the requested 0.1 / 0.3 / 0.5 ladder with lead 0: the planner renovates before
most assets reach the top bands, so only overshoots fire (the reactive formula's 0.44 / 0.68 /
0.82 is an upper bound, as expected). Markov fires 2–3× more often at top-1 — its top states have
advance probabilities near 1, and the discrete chain cannot be renovated "just before" a state
change — so matching realized rates across families needs family-specific rungs (Markov top-1 ≈
Gamma top-2). Nervousness: Gamma 0.04–0.24, Markov 0.14–0.75 (budget-starved rounds).
**Budget caveat:** 60 s starves the exact-TAP planner (base instance, exact TAP: 7 rounds,
28.2 B = 1.35 constr + 26.5 risk + 0.36 travel; same planner with the null TAP and 37 rounds:
2.1 B). Dry-run costs are therefore not policy quality; only the trigger statistics are.

### 3.2 Re-optimization methods (`GAConfig.reopt_method`)

| id | method | what it does |
|---|---|---|
| **M1** | `'regenerate'` (exists) | GA round warm-started from shifted elites + seeds |
| **M2** | `'repair'` | no search: keep the plan, apply the minimal repair — renovate-now for observed failures (`force_renovate_failed`), drop intents made infeasible by the realized state. Zero budget, maximal stability. |
| **M3** | `'regenerate'` + `freeze_epochs` f | rows `[0, f)` of the plan are frozen (committed): offspring inherit them verbatim (projection after crossover/mutation, one line in `_make_offspring`), the belief evaluation treats them as fixed. Models contractor lead times; the Sridharan freeze. f = 0 recovers M1. |

M2 is also the natural *baseline for the value of re-optimization*: any regeneration should beat
repair-only, and the margin is the value of the search.

### 3.3 Budget allocation (`GAConfig.budget_mode` extension)

- `'proportional'` (exists): ∝ remaining horizon.
- `'equal'`: same seconds per round — isolates the frequency effect from the budget effect
  (with proportional allocation, more frequent rounds each get less time).
- Event-driven rounds draw from a reserve (`event_budget_frac` of the total), so P2/P3 cannot
  spend more total compute than P1 at the same `total_budget_s` — a fair-comparison rule.

### 3.4 Metrics to log (`step_metrics`)

- `ga_reopt_count`, `ga_reopt_trigger` (periodic / failure / staleness), `ga_reopt_seconds`.
- **Nervousness** (Sridharan): fraction of planned non-`none` actions in the next `H_n` epochs
  that changed between consecutive plans; and the count of renovation starts moved.
- `ga_staleness` at each epoch (the test statistic), so the δ threshold can be calibrated post hoc.

### 3.5 Experimental use in the paper

Primary axis: lifespan CV ladder (D19). Secondary axis for the static side: re-optimization
frequency k ∈ {∞, 20, 4, 2, 1} epochs with M1 (proportional budget), plus P3 with a calibrated δ
and M2 as the floor. Report cost, regret to the clairvoyant, and nervousness. Expected pattern
(Vieira; Ernst): cost decreases with frequency with diminishing returns; the crossover CV* at
which PPO overtakes the static planner shifts right (toward higher uncertainty) as k decreases —
the pitch's stated hypothesis, now with a literature spine.

### 3.6 Effort estimate

P0/P1/M1 exist. P2/P3 ≈ 80 lines (trigger evaluation in `act`, config, metrics). M2 ≈ 30 lines
(reuse `force_renovate_failed`; feasibility projection already exists). M3 ≈ 20 lines (row
projection + belief evaluation unchanged). Equal budget + reserve ≈ 30 lines in `budget.py`.
Tests: trigger fires on a staged failure; frozen rows are never changed; repair-only never exceeds
regenerate's expected cost at t = 0 on a fixed root; nervousness = 0 for P0.

## 4. References (full entries in the paper folder's `literature.md`)

Bent & Van Hentenryck 2004 (Oper. Res.); Bertsekas DP&OC vol. I; Bertsekas & Tsitsiklis 1996;
Bierwirth & Mattfeld 1999 (Evol. Comput.); Branke & Mattfeld 2005 (IJPR); Chand, Hsu & Sethi
2002 (M&SOM); Consilvio, Di Febbraro & Sacco 2020 (IEEE Trans. Reliab.); De Filippo, Lombardi &
Milano 2021 (JAIR); Ernst, Glavic, Capitanescu & Wehenkel 2009 (IEEE TSMC-B); Herroelen & Leus
2005 (EJOR); Kleywegt, Shapiro & Homem-de-Mello 2002 (SIAM J. Optim.); Pillac, Gendreau, Guéret &
Medaglia 2013 (EJOR); Powell 2019 (EJOR); Satic, Jacko & Kirkbride 2022 (IJPR); Sethi & Sorger
1991 (Ann. Oper. Res.); Sridharan, Berry & Udayabhanu 1987 (Manag. Sci.); Ulmer, Goodson,
Mattfeld & Thomas 2020 (EURO J. Transp. Logist.); Vieira, Herrmann & Lin 2003 (J. Sched.).

## Observed in syn1 (2026-10-12)

With `stall_generations = 300` every re-optimization round ends on the stall long before its
budget share (markov cv50 P20: 9 rounds, 0.7 h of the 24 h pool), so `budget_alloc` 'equal' and
'proportional' produce identical runs (same seed, same plans). The allocation rule only matters
when the share per round is shorter than the time-to-stall (P1/P2 at ~7–15 min per round).
Either disable the stall for re-opt rounds (budget-bound, ~25× the compute) or drop the eq/pr
axis and treat the 48 h as a cap. P20 vs S on markov cv50: −5.6 % (paired t −7.9, 15/16 wins),
nervousness 0.65.

## Coordinate-descent rounds (2026-10-14)

`reopt_method='cd'` replaces the GA generations of a re-optimization round by the per-asset DP
coordinate descent of `coord.py` (see DESIGN.md): the incumbent plan is shifted to the round's
epoch, re-evaluated from the observed root, and improved column by column. Seconds per round
rather than minutes, so it is the natural every-epoch arm; `mut_dp` puts the same single-column move
inside the GA as a bandit-selected mutation and `memetic` alternates GA generations with descent
phases on the best distinct plans (DESIGN.md); `cd_polish` adds the same step
after GA rounds. The budget rules (`budget.py`) apply unchanged (the descent polls the round
budget before every asset).
