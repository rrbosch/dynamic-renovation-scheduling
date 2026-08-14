# EXPERIMENTS.md — Experiment Strategy & Status

Living document tracking the overarching experimental plan and where each piece stands.
Companion to [.claude/CLAUDE.md](.claude/CLAUDE.md) (design/spec; the root `CLAUDE.md` is a
pointer + the canonical notation table) and [hpc/experiment_setup.md](hpc/experiment_setup.md)
(compute budget). This file is authoritative for the *overall plan*; for the **surrogate
campaign** the authoritative round-by-round log is
[docs/surrogate_tap_integration.md](docs/surrogate_tap_integration.md) §9–§9g — the section
below only summarizes it.

> **Division of labour with the paper workspace** (`...\Papers\RL Paper\`): `PAPER_PLAN.md`
> there owns the *paper-side* roadmap (story, literature, writing, submission — phases
> P0–P7, gates G1/G2, decision log). **This file owns the *coding/compute* side**: the
> workstreams in [ROADMAP](#roadmap--codingcompute-workstreams-2026-08-07-) below are the
> concrete implementation of PAPER_PLAN's "Track A". Status of a workstream changes HERE;
> its paper consequences are logged THERE.

---

## 0. Overall Goal

Show, **through experiments, which RL approach is most suitable** for this infrastructure-maintenance
MDP. Strategy: **start small, then scale up**, across three experiments:

| Experiment | Instance | Scope | Replication |
|---|---|---|---|
| **Exp 0 — Exploration** | `instance_10p` (N=10) | Wide screen of *all* algorithm variants; cheap, just to see what works | **1 per config** |
| **Exp 1 — Wide selection, larger instance** | ~N=30 (likely Sioux Falls, ~30 projects) | The subset of approaches that worked in Exp 0, run for real | 5 seeds (stats) |
| **Exp 2 — Scale-up case study** | Large case study (TBD) | Only the best algorithms from Exp 1 | 5 seeds (stats) |

Exp 0 is exploratory: a single replication per config is enough to spot which variants are viable and
prune the grid. Statistical claims (rliable bootstrap CIs) come from Exp 1 onward, where replication
matters. Each step is small enough to be tractable before committing compute to the next.

---

## CURRENT — Surrogate campaign on `instance_sf20` (2026-07 →)

> **Authoritative log: [docs/surrogate_tap_integration.md](docs/surrogate_tap_integration.md)
> §9–§9g** (design: §2–§8). This is the summary.

The 0A/0B grid below completed in early July; its verdict — **no 0B learner beat the tuned
heuristic** (valuedensity, 4012M held-out; clairvoyant floor 1653M) — motivated the surrogate
campaign: a multi-fidelity travel model (F1 additive LUT / F2 on-policy XGBoost surrogate /
F3 exact TAP, `env/travel_model.py`) threaded through the agents, then five rounds of
single-change ablations on top. All numbers are 50 shared-CRN episodes, paired across arms.

| Round (doc §) | Arms | Evaluated | Headline |
|---|---|---|---|
| Runs 1–2 (§9) | exp0_surr | 2026-07-15 | **ppo_surr 3171M — first RL result below the heuristic** (F2-curriculum PPO, −21%); OOM/tracker + checkpoint-atomicity fixes; batched rollout evaluation (2.3×) |
| Run 3 (§9b) | 17 arms | 2026-07-21 | **ppo_surr 2936M**, replicated 3×; surrogate-DCL round-0 strong + horizon-robust; ADP collapsed across all cells |
| Run 4 (§9c) | 17–32 | 2026-07-27 | **dcl_h5 3375M — second RL win** (truncated-horizon policy iteration); PPO mechanism isolated: the F2 Phase-1 curriculum is causal |
| Round 3 (§9d) | 33–49 | 2026-07-31 | Bootstrap horizon is THE value-based lever (ADP n=2 6898M; DQN TD(0) 5377M); QMC catastrophic; CPI hurt |
| Round 4 (§9e) | 50–65 | 2026-08-03 | **seqroll_ppo 2733M — best policy overall** (rollout-at-eval on frozen ppo_surr, +5.3% paired, CV 0.03); policy iteration around a strong base is NOT monotone (dcl_h5_cont and dcl_ppo0 both degraded); dqn_look 5139M best value-based |
| Round 5 (§9g) | 66–81 | 2026-08-06 | **adp_portfolio_ppo 2450M — new best overall, deployable** (learned selection over expert proposals); seqroll horizon ladder: **h20 2512M**, beats full-horizon (−8.4%) AND the champion (50/50 paired); ppo_surr seed-robust (2915/2936/2958M); ExIt null but under-trained (~3 h); DAgger stabilizes DCL without advancing it; all five VFA rescue mechanisms failed (thin catastrophic, 151G); dqn_gnn crashed; seqroll_dclh5 second no-show. **Exp-0 screening CLOSED** |

**Scoreboard (identical CRN episodes, 2026-08-06):** portfolio **2450M** > seqroll_h20
**2512M** (best tail: cvar10 2725M, CV 0.04) > ppo_surr **2936M** > dcl_h5 **3375M** >
valuedensity heuristic 4012M > best value-based (dqn_look) 5139M. Floor: clairvoyant 1653M.
Full table + paired stats: §9g "Round-5 results" in the campaign log.

Registry: [hpc/registries/sf20_surrogate.json](hpc/registries/sf20_surrogate.json) (82 arms,
0–81). Results: `results/exp0_surr/` (rounds 1–3), `results/exp0_surr_round4/`,
`results/exp0_surr_round5/`.

---

## Experiment 0 on `instance_sf20` — 0A/0B grid (COMPLETED — superseded by the surrogate campaign above)

> The Exp-0 subject is now **`instance_sf20`** (N=20; ~3-yr renovations, ~14-yr lifespans; ~5 renovation
> cycles/asset in-horizon). It is the **item-1 redesign** of sf15 — sf15's 22.7-yr renovations gave only
> ~1 cycle/episode and an effectively-infinite tail, which structurally hurt learning. sf20 keeps the
> anticipation gap (travel fraction 79%, clairvoyant floor **1653M** vs tuned reactive **4806M → gap
> 61%**) while making renovations realistic. Full rationale + the 8-item diagnosis:
> [docs/rl_underperformance_action_plan.md](docs/rl_underperformance_action_plan.md); instance details:
> [[instance_sf20_redesign]] and `instances/instance_sf20.json`.

**Configs are generated, not hand-written** — [configs/gen_sf20_configs.py](configs/gen_sf20_configs.py)
writes all 8 (0A) + 27 (0B) configs and both registries. It bakes the 0A per-asset winner into every 0B
consumer block, so the pipeline is **0A → regenerate → 0B**:

```
# 1. Tune the 8 heuristics (0A). Writes results/exp0/sf20_optuna_<h>/best_params.json.
bash hpc/submit.sh hpc/registries/sf20_0a.json 0-7          # job rl_sf20_0a

# 2. Re-run the generator so 0B seeds from the 0A WINNER (lowest held-out cost across
#    all 8 heuristics — sf20 tends to favour netconcurrency/holding, not per-asset).
#    --base <h> forces a specific heuristic; --only-0b skips 0A. Falls back to the
#    laptop per-asset tune until 0A results exist.
python configs/gen_sf20_configs.py --only-0b        # reads results/exp0/sf20_optuna_*

# 3. Run the 27 learners (0B).
bash hpc/submit.sh hpc/registries/sf20_0b.json 0-26         # job rl_sf20_0b

# 4. Post-mortem evaluation (item 6): ADP + DCL run with defer_eval + hourly snapshots, so their
#    authoritative 50-ep CRN eval runs OFFLINE (never competing with the training budget):
python experiments/evaluate_checkpoints.py --config configs/sf20_adp2_xgb_abon_ns4.json   # per run
#    → writes results/exp0/sf20_.../eval_curve.csv (mean + P50/P90/CVaR vs wall-clock).
```

**0B registry index map** (`hpc/registries/sf20_0b.json`, 27 entries): ppo=0 · rollout=1-4
(`rollout_{empty,policy}`, `seq_rollout_{empty,policy}`) · ADP=5-16 (adp2 12-cell grid) · DCL=17-26.

**Infra changes reflected in the configs** (see the action-plan doc):
- **item 4** — PPO curriculum: `curriculum_additive_travel=true` (per-asset marginal travel, no synergy;
  Phase 2 adds it) + `curriculum_phase_budget_frac=0.5` (force-graduate → Phase 2 always runs) +
  `curriculum_phase0_mode="bc"` (Phase 0 = behavioral-cloning actor + normal critic regression, warming
  both heads on the additive-travel curriculum). Fixes the sf15 "stuck in Phase 1 forever on a 0-travel
  env" failure and the "never starts near the heuristic" symptom.
- **item 6** — ADP + DCL set `defer_eval=true` + `snapshot_interval_seconds=3600`; eval is post-mortem.
  Rollout stays eval-only (no training to protect; its 50-ep eval is resumable via checkpoints).
- **item 5** — ADP cells carry a cheap patience early-stop (`early_stop_patience=4`, min 4h floor).
- **item 7** — reporting only: `comparison_dashboard.py` + `evaluate_checkpoints.py` now surface P90/CVaR.

Baselines to compare against: `configs/sf20_clairvoyant.json` (perfect-info floor) and the 8 0A heuristics.

### 0A — DONE (Snellius, 24h/heuristic). Winner = valuedensity; 0B seeded from it.
Held-out frontier (50 CRN eps, disc γ_pe=0.9849, vs clairvoyant floor **1653M**):

| heuristic | mean | gap | | heuristic | mean | gap |
|---|---|---|---|---|---|---|
| **valuedensity** ✅ | **4012M** | 59% | | perasset | 4956M | 67% |
| holding | 4020M | 59% | | reactive | 5190M | 68% |
| netconcurrency | 4071M | 59% | | leadtime | 5841M | 72% |
| worstfirst | 4164M | 60% | | paced | 7358M | 78% |

**Key result — sf20 favours network/value-aware heuristics; per-asset does NOT win** (5th, 4956M even
with the full tune), a decisive contrast with sf15 (where per-asset was the runaway winner). The top four
are a **statistical tie** (within ~4%). `gen_sf20_configs.py --only-0b` seeded all 0B blocks from the
winner **valuedensity** (`--base <h>` to force another top-4 heuristic). All 27 0B configs build-canary OK.

**0B — DONE (superseded).** The 27-arm grid ran (results under `results/exp0/sf20_*`);
**no 0B learner beat the valuedensity heuristic (4012M)**. That verdict launched the surrogate
campaign (see CURRENT above), whose machinery (F2 curriculum for PPO, truncated-horizon DCL,
rollout-at-eval) is what eventually produced RL-below-heuristic results. Items 2 & 3 of the
action plan (rollout truncation, ADP exploration) were absorbed into the campaign's round
ablations.

---

## Experiment 0 — Exploration on `instance_10p` (ARCHIVED — see sf20 above)

> **⚠️ Instance regenerated 2026-06-19 — exp0 re-run in progress.** A predictability analysis
> ([docs/i10p_predictability_analysis.md](docs/i10p_predictability_analysis.md)) found the original
> `instance_10p` was **noise-dominated**: failure timing was essentially unpredictable (time-to-failure
> CV ≈ 0.6; current state explained only R²≈0.58 of cost-to-go), which *structurally caps* anticipatory
> RL — explaining why MC rollout barely beat reactive on the mean. `instance_10p.json` was regenerated
> to be **anticipatable** (`alpha0_mean` 0.05→0.8 → TTF-CV ≈ 0.22, same 60-yr lifetime); the old one is
> saved as `instances/instance_10p_noisy_alpha0p05.json`. **The first exp0 results (on the noisy
> instance) are archived at `results/exp0_noisy_alpha0p05/` — they are the "unpredictable" arm and a
> finding in their own right** (notably: MC rollout cut outcome-cost **CV 0.74→0.23** — its value was
> *risk reduction*, not mean anticipation → report CVaR/P90, not just mean). Exp 0 is now being re-run
> on the predictable instance.

All Exp 0 runs use `instances/instance_10p.json`, Sioux Falls network, `fast` TAP backend.
Evaluation uses shared CRN across agents (paired comparison), so costs are directly comparable.
**One replication per config** — exploratory only, no aggregate statistics.

> **0A → 0B is a pipeline, not two parallel batches.** The Optuna heuristics (0A) must run **first**:
> their best-found parameters are the heuristic that the 0B agents consume (ADP warmstart policy,
> MC-rollout base policy). Submit 0A, read each run's `best_params.json`, inject those values into the
> relevant 0B configs, *then* submit 0B. See [Gaps](#gaps--open-items) for the current wiring status.

### 0a. Optuna-tuned heuristics (baselines **and** input to 0B)

Tuned classical policies that (1) set the baseline the RL methods must beat and (2) **supply the
heuristic that the 0B agents are warm-started / rolled out from**. **Single-threaded** (see Compute /
conventions). Each run writes `results/<run>/best_params.json`.

> ⚠️ The Optuna `best_value` is **optimistically biased** (~1.8x) vs. held-out cost — it is the min
> over many noisy trials (winner's curse), so **always report the held-out `"evaluation"` metric**, not
> `best_value`. To mitigate, tuning now uses `WilcoxonPruner` + CRN across trials and **100 tuning
> episodes** (was 30); see [hpc/registry_conventions.md](hpc/registry_conventions.md).

| Config | Heuristic |
|---|---|
| [i10p_optuna_reactive.json](configs/i10p_optuna_reactive.json) | reactive (threshold) |
| [i10p_optuna_paced.json](configs/i10p_optuna_paced.json) | paced |
| [i10p_optuna_perasset.json](configs/i10p_optuna_perasset.json) | reactive-per-asset |

### 0b. Heuristic-fed / learning algorithms

These either warm-start from, bootstrap off, or roll out a heuristic policy — **the heuristic and its
parameters should come from 0A's tuned output** (currently placeholders, see Gaps).

**(i) ADP + variants — full grid.** Dimensions:
- **Action generation:** normal (local search) / sequential
- **init_action (action-search seed):** empty (do-nothing) / policy (warmstart heuristic's action)
- **Buffer management:** FIFO / worst-errors (`lowest_error`) / stochastic knockout
- **VFA:** XGBoost / neural net

Full grid = 2 × 2 × 3 × 2 = **24 configs**, named `i10p_adp_{normal,seq}_{empty,policy}_{fifo,lowesterror,knockout}_{xgb,nn}.json`.
All 24 are generated by [configs/gen_phase1_adp_grid.py](configs/gen_phase1_adp_grid.py) (re-run to
regenerate). **Warmstart is now a constant, not a grid axis:** *all* 24 cells seed the replay buffer
with **200k heuristic transitions** (`n_warmstart_states`, == buffer capacity). The `empty`/`policy`
label instead controls **`init_action`** (`agent.extra.init_action`): `empty` runs the local action
search from do-nothing; `policy` seeds it from the warmstart heuristic's action at each decision (same
heuristic for both buffer warmstart and the search seed).

**NN-ADP convergence fixes (2026-06-22).** Two cheap fixes target NN-ADP failing to rank act-vs-wait
(it evaluated ~3.5e10, ~50× worse than its own ~785M warmstart heuristic, before any online drift —
root causes: the warmstart buffer was ~98% do-nothing so V' never saw acting post-states, and the
`mc_return - cost` target's dominant variance is the epoch trend, which swamps the act-vs-wait signal):
- **(b) acting warmstart coverage** (`training.warmstart_explore_*`): the per-asset exploratory flip in
  `_run_warmstart` now ramps with condition `d` and biases toward acting (esp. renovate) at high `d`.
  Keys + defaults: `warmstart_explore_p_base` (1/120), `warmstart_explore_p_high` (0.50),
  `warmstart_explore_d_ref` (0.5), `warmstart_explore_act_bias` (0.9), `warmstart_explore_renovate_bias`
  (0.7). Setting `p_high == p_base` and `act_bias == 0` recovers the old uniform `1/T` flip.
- **(c) per-epoch advantage baseline** (`agent.extra.advantage_baseline`, default off): the ADP value fn
  subtracts a per-epoch baseline `b(t) = mean cost-to-go at epoch t` before fitting (learning the
  advantage) and adds `b(t)` back on `predict`, so the action-gen `Q = C(s,a) + V'(s_post)` stays a
  valid cost estimate for **both** XGBoost and the neural VF. `b(t)` is frozen on the first fit and
  persisted in checkpoints. Pure reparameterisation — XGB results with the flag off are bit-identical.

**(ii) MC rollout** — [i10p_rollout_*.json](configs/), with `empty` vs `policy` initial action, and
a sequential variant (`seq_rollout`).

**(iii) PPO with curriculum learning** — curriculum-based policy-gradient,
[i10p_ppo_curriculum.json](configs/i10p_ppo_curriculum.json).

**(iv) DCL (Deep Controlled Learning)** — faithful approximate-policy-iteration
reproduction (Temizöz et al., EJOR 2025), rebuilt from scratch (old hybrid kept at
`agents/dcl_old.py`; see [docs/dcl_faithful_vs_hybrid.md](docs/dcl_faithful_vs_hybrid.md)).
Classifier deployed at eval (cheap argmax); a rollout oracle labels on-policy
states each round. Three `action_search` decompositions × `{xgboost,nn}` classifier
× `rollout_selection ∈ {fixed, wilcoxon, sequential_halving}`, with an optional
truncated-rollout VFA (`rollout_horizon`). Configs:
[i10p_dcl_seq_xgb.json](configs/i10p_dcl_seq_xgb.json) (primary),
[i10p_dcl_seq_nn.json](configs/i10p_dcl_seq_nn.json),
[i10p_dcl_independent_xgb.json](configs/i10p_dcl_independent_xgb.json),
[i10p_dcl_localsearch_nn.json](configs/i10p_dcl_localsearch_nn.json),
[i10p_dcl_seq_xgb_vfa_sh.json](configs/i10p_dcl_seq_xgb_vfa_sh.json) (VFA + SH).

---

<a id="roadmap--codingcompute-workstreams-2026-08-07-"></a>
## ROADMAP — coding/compute workstreams (2026-08-07 →)

Exp-0 screening is CLOSED (round-5 results, §9g). What remains on the coding side is seven
workstreams. Ordering: W0 gates everything; W1 and W2 are the critical path; W3–W5 run
behind them; W6 starts now and finalizes after W1; W7 (GA planner, added 2026-08-10) is
implemented and awaits its benchmark run.

### W0 — Housekeeping (gates all paper claims)
- [x] Commit `exp0-sf20-infra` (2026-08-07; ~3 weeks of work: travel_model, rounds 2–5
  configs, GA baseline, `.claude\`, campaign log incl. §9g results, this roadmap). Hash
  recorded in the paper workspace `PAPER_PLAN.md` dashboard — it anchors every number
  evaluated 2026-08-06.
- [x] Tagged **`exp0-close`** (2026-08-07) for the reproducibility statement.
- [ ] Optional: script to scan `results/` and auto-fill run status here (old open item).

### W1 — Exp 1: multi-seed confirmation on sf20 (paper §5 main results; PAPER_PLAN P4/G2)
Champion set from §9g finding 7: **portfolio, seqroll_h20, ppo_surr, dcl_h5, valuedensity,
clairvoyant** (+ dqn_look as value-based representative). 5 seeds × 50 shared-CRN episodes,
rliable-style stratified-bootstrap CIs + paired Wilcoxon.
- [ ] **Design decision (before any dispatch): what varies with "seed" per method.**
  Learned methods (ppo_surr, dcl_h5, dqn_look): training seed (s42 exists; +4). Portfolio:
  retrain the XGBoost VFA per seed; decide whether the PPO member stays the s42 actor
  (isolates VFA variance) or matches the seed (measures full-pipeline variance) — leaning
  full-pipeline (reviewers read "seed" as end-to-end). seqroll_h20: wrap each seed's PPO
  actor (needs the 5 ppo_surr actors first → **train ppo_surr seeds before seqroll cells**).
  Heuristic + clairvoyant: deterministic given CRN — 1 run each, reused across comparisons.
- [ ] **Logging check BEFORE dispatch** (figure pipeline W6 needs): per-episode cost
  decomposition (travel/maint/risk), per-asset per-epoch actions (`eval_episodes.csv`
  already carries both — verify for snapshot-eval'd methods too), wall-clock per phase,
  surrogate diagnostics (ranking accuracy vs labels) where enabled.
- [ ] Config generator `configs/gen_sf20_exp1.py` + registry `hpc/registries/sf20_exp1.json`
  (~5 seeds × 4 trained methods + 3 seqroll wraps + 2 single runs ≈ **25–30 arms**).
  Naming: `exp1/sf20e1_<method>_s<seed>`.
- [ ] Budget: 24 h/training arm (unchanged); seqroll_h20 completes 50 eps within 24 h
  (round-5 evidence). Post-mortem eval stays `evaluate_checkpoints.py --only-final`.
- [ ] Analysis script: `experiments/analyze_exp1.py` — IQM + stratified bootstrap over
  seeds × episodes, paired tests, tuning-fairness table (0A budgets vs learner budgets —
  reviewers will ask), runtime/hardware table.

**Exit:** every paper §5 number has a 5-seed artifact; G2 (champion freeze) closes in
PAPER_PLAN.

### W2 — Bug fixes & re-runs (before Exp-1 freeze; PAPER_PLAN "next steps" item 2)
- [ ] **dqn_gnn crash**: died ~57 min in; one checkpoint (ep 924) with 0-byte
  `agent/theta_prev.pkl`, no snapshots. Get the Snellius job log; suspect crash mid-
  checkpoint-write (torch state under the atomic-write path) or GAT memory blow-up.
  Fix + re-dispatch — it is the only architecture that sees topology (§9f-Q gap 1).
- [ ] **exit_ppo early termination**: 6 snapshots, last at t=10837s (~3 h of 24 h);
  statistically null vs its seed (p=0.68) but under-trained. Diagnose (walltime kill?
  crash in the gate loop? plateau stop misfiring?), fix, re-run before declaring §9f-A dead.
- [ ] **seqroll_dclh5 second no-show**: no run dir in the round-5 tarball. Check the
  dispatch array actually included it and the `pretrained/sf20surr_dcl_h5` upload landed.
- [ ] **0B rollout-planner verification** (blocks any paper mention): on-disk 0B artifacts
  show `seq_rollout_empty` 2617M (49 eps) / `rollout_policy` 2618M (32 eps) etc. — below the
  recorded "no 0B learner beat the heuristic" verdict's implication. Reconcile: eval-only
  planners with large decision budgets, truncated episode sets (SLURM kills), possibly
  pre-bidirectional-model code. Verify or re-run under current code before quoting either
  the numbers or the old verdict.

### W3 — Method extensions (behind W1/W2; only if the paper needs them)
- [ ] **Regret-weighted DCL labels (AggreVaTe-style)**: the rollout oracle already computes
  cost estimates for every candidate action and discards all but the argmin. Loss-side
  change in `training/dcl_trainer.py` + `agents/dcl.py`: weight each state's sample by the
  cost gap between best and second-best action (or train per-state ranking over
  candidates). Directly targets §9c finding "label accuracy ≠ policy quality".
- [ ] Pessimistic ensemble VFA / distributional head (§9f-Q gaps 3–4) — backlog, only as
  rebuttal ammunition.

### W4 — Instance ladder: Anaheim → Amsterdam (PAPER_PLAN decision #4, gate G1)
- [ ] `env/network.py::load_anaheim` from TNTP data (same pattern as `load_sioux_falls`;
  Anaheim = 416 nodes / 914 links — the middle rung: "hybrid network complexity").
- [ ] **Re-benchmark TAP solve times** (`experiments/benchmark_tap.py`) on all three
  networks — the remembered ladder is ~0.1 s (SF) / ~0.25 s (Anaheim) / ~2 s (Amsterdam),
  quoted as approximate in the interim note; replace with measured numbers.
- [ ] Anaheim instance design (`build_synergy_instance.py` generalizes: synergy matrix is
  network-agnostic); N and concurrency target to be decided with the G1 outcome.
- [ ] `load_amsterdam`: implement ONLY if G1 says Amsterdam is in (data engineering with
  unknown lead time — do not start on spec).

### W5 — Non-anticipative (SDP) lower bound (action-plan item 8; paper F7 defence)
- [ ] Per-asset SDP relaxation ignoring congestion coupling (valid LB since travel ≥ 0);
  compare against clairvoyant 1653M and the champion 2450M. If it lands near the champion,
  the paper's reading flips from "48% gap" to "near-optimal" — cheap, high leverage on the
  narrative. Sketch: per-asset finite-horizon DP over (d, h, ℓ, r, n) with exact costs
  minus travel, plus the additive single-closure travel LUT as an optional tightening.

### W6 — Results→paper pipeline (PAPER_PLAN P5; scaffold NOW against Exp-0 data)
- [ ] Scripts live here (`vis/paper_figures.py` or `experiments/paper_artifacts.py` — one
  entry point, subcommands per figure); outputs to the paper workspace
  `manuscript\figures\*.pdf` + `manuscript\tables\*.tex` (`\input{}`-ready fragments).
- [ ] Seed from the interim note's `short paper\make_scoreboard.py` (already recomputes
  per-episode stats from run dirs and validated against the 2936M anchor).
- [ ] Target set (frozen at PAPER_PLAN P1): F1 network map w/ modeled links · F2
  degradation/duration sample paths · F3 main benchmark (IQM + CIs vs floor) · F4 cost
  decomposition per policy · F5 fidelity-ladder ablation · F6 action heatmap over horizon.
- [ ] Figure↔script↔run-dir mapping table is maintained in PAPER_PLAN P5 (not here).

**Exit:** `python experiments/paper_artifacts.py all` rebuilds every figure/table from raw
eval outputs; zero hand-typed numbers in the manuscript.

### W7 — Adaptive GA planner (PLBE-based benchmark; NEW 2026-08-10)
New planning agent `agents/ga/` (`agent_type: "ga"`): receding-horizon SAA — open-loop
plan (one gene per asset per epoch) optimized by a seeded adaptive GA against n CRN
scenarios (n grows 10→200), re-optimized each epoch with budget ∝ remaining horizon —
with **Progressive Lower Bound Evaluation** adapted from the team's own GA paper
(arXiv:2602.15554): global closure-pattern cache of exact TAP solves, optimistic
F1/subset-max bounds, progressive exactification, pruning against the survival cutoff.
Design + full rationale: [agents/ga/DESIGN.md](agents/ga/DESIGN.md); config schema:
`configs_reference.md` §`ga`; example arm: [configs/sf20_ga.json](configs/sf20_ga.json).
- [x] Implementation + registry/label wiring; 15 new tests (`tests/test_ga.py`), full
  suite green (218 passed). Laptop shakedown on `instance_sf20` (90 s budget, pop 10,
  n≤20, reopt_every=10): episode-0 realized **3568M** (vs valuedensity 4012M mean,
  clairvoyant 1653M floor) with 8.5k cached patterns, PLBE actively pruning.
- [ ] Knob shakedown before a Snellius arm: `total_budget_s` (600?), `pop_size`,
  `reopt_every`, `n_max`, seed-only ablation (`init_generations: 0`), F1-fidelity arm.
- [ ] 50-ep shared-CRN eval on Snellius (non-learner pattern, `n_workers: 16`,
  resumable) → compare against the §9g scoreboard; paper consequences (candidate
  benchmark method / decision #5 champion set) log in PAPER_PLAN.md — **user's call**.

---

## Status — Exp 0 on `instance_10p` (ARCHIVED — historical; see CURRENT at the top)

Source of truth for the queue: [hpc/registry.json](hpc/registry.json) — **37 entries** (1 replication
each). Conventions: [hpc/registry_conventions.md](hpc/registry_conventions.md). Status column is
**manual.** All build-test OK. Everything runs on the **regenerated, predictable `instance_10p`**
(noisy-instance results archived under `results/exp0_noisy_alpha0p05/`).

**Results layout:** runs write to **`results/exp0/<run_name>/`** (config `run_name = exp0/...`). Old
pre-restructure dirs (`exp_rollout_*`, `heuristics_experiment`, …) are stale clutter at `results/` top
level, left untouched.

**Dispatch:** **native SLURM array** ([hpc/submit_array.sh](hpc/submit_array.sh)) — disconnect-proof
(no HQ login-node server, which killed an earlier run). Single-node jobs share nodes; QOS allows 128
concurrent. `n_workers=16` / `--cpus-per-task=16` (min billed slot), no `--mem-per-cpu`. HQ scripts
kept as fallback. See [hpc/snellius_reference.md](hpc/snellius_reference.md).

**Registry index map:** ppo=0 · ADP=1-24 · MC rollout=25-28 · original optuna=29-31 · **new heuristics
(expanded 0A)=32-36** (`holding, leadtime, netconcurrency, valuedensity, worstfirst`).

**Live plan (pipeline; each stage needs an upload + login-node `build_experiment` canary first):**
```
# 0A — DONE on predictable instance. All 8 heuristics tuned; per-asset is the
#      DECISIVE winner (795M held-out, CV 0.19; next best netconcurrency 933M).
# Winner (per-asset) ALREADY injected into all 0B consumers:
#   - 24 ADP warmstart blocks   (--targets "configs/i10p_adp_*.json"     --block warmstart)
#   - 4  rollout base policies   (--targets "configs/i10p_*rollout_*.json" --block rollout_policy)
#   - PPO phase-0 imitation      (--targets "configs/i10p_ppo_curriculum.json" --block curriculum_heuristic)
# Ready to run 0B:
sbatch --array=2     hpc/submit_array.sh   # smoke one NN ADP cell (expect ~1e9, ACTING — NN fix)
sbatch --array=0-28  hpc/submit_array.sh   # ppo + 24 ADP + 4 rollout, 28h walltime
```
NN/PPO normalization, rollout horizon fix, PPO eval-writing, ADP `horizon_rollout`, the warmstart=
all-cells + `init_action` split, and PPO phase-0 per-asset cloning are all in.

### 0a. Optuna heuristics — DONE on the PREDICTABLE instance (all 8 tuned, 2026-06-20)
WilcoxonPruner + 100 tuning eps; ~11k–32k trials each, clean. **Per-asset is the decisive winner**
(15% better than the next heuristic, 3× lower variance). Held-out = 50 CRN episodes, T+tail:
| Run | held-out cost | CV | Run | held-out cost | CV |
|---|---|---|---|---|---|
| **perasset** ✅ **best** | **795M** | **0.19** | worstfirst | 1133M | 0.73 |
| netconcurrency | 933M | 0.58 | paced | 1244M | 0.77 |
| valuedensity | 938M | 0.59 | leadtime | 1315M | 0.62 |
| holding | 960M | 0.44 | reactive | 1535M | 0.59 |

The 5 new heuristics (registry idx **32-36**: `holding`, `leadtime`, `netconcurrency`, `valuedensity`,
`worstfirst`) did **not** beat per-asset — even the network-aware `netconcurrency` is 17% behind.
**Per-asset is injected into all 0B consumers** (24 ADP warmstart + 4 rollout base + PPO phase-0).
*(Noisy-instance 0A: reactive best 830M — archived under `results/exp0_noisy_alpha0p05/`.)*

### 0b-i. ADP grid — **24/24 built, per-asset injected** · ✅ ready to run
All cells of `{normal,seq} × {empty,policy} × {fifo,lowesterror,knockout} × {xgb,nn}`. Run names:
`exp0/i10p_adp_{ag}_{init}_{buf}_{vfa}`. **All 24 cells warmstart the buffer with 200k per-asset
transitions** (constant). The `empty`/`policy` axis is now **`init_action`**: `policy` cells seed the
local action search from the per-asset heuristic's action; `empty` cells search from do-nothing.
**Training-mode change for the re-run (2026-06-19):** switched `truncation_mode` `bootstrap →
horizon_rollout` (non-circular target — the ADP-XGB diagnosis showed bootstrap masks calibration), and
**fixed the trainer** so horizon_rollout actually simulates the tail in training (it previously broke
at `done`=T → was identical to `none`; now collects T+tail transitions — verified). Added
`eval_interval_seconds: 3600` (hourly policy curve to `training_log.csv`) since episode-based eval is
effectively off. *Noisy-instance ADP was at the foresight ceiling (not buggy) — the predictable
instance is the real test.*

**24h-run post-mortem (2026-06-22) — two separate failures diagnosed, one fixed:**

- **XGB-ADP was throughput-starved (FIXED).** Only ~1,050 episodes in 24h (~45/h) vs NN's ~8,800/h.
  cProfile of one greedy episode showed **78% of wall time in `value_fn.predict`** — specifically
  XGBoost's *per-call* fixed overhead (`config_context` + array-interface marshalling), because
  `LocalSearchGenerator` evaluated candidates **one at a time** (6,785 single-row predict calls per
  240-step episode). Fix: rewrote `LocalSearchGenerator` to **steepest-descent with one batched
  `predict` per sweep** (mirrors `SequentialGenerator`). One episode 6.38s → **1.15s (5.5×)**; XGB
  predict-time 5.0s → 0.30s. Behaviour note: first-improvement → steepest-descent (same neighbourhood
  / same Q / same termination; not bit-identical to the pre-batch trajectory). Tests added.

- **NN-ADP does not converge — ROOT CAUSE is action discrimination, NOT online instability (open).**
  The "wander" (1.5B–4.1B, never near the 785M heuristic) is a *broken policy from the very first
  eval*: a freshly warmstarted+pretrained NN-ADP evals at **3.5e10–4.3e10 (~50× worse than its 785M
  warmstart heuristic) before any online drift**. Offline diagnosis on warmstart data:
  - The MC future-only target `mc_return − cost` has **CV ≈ 0.74** (std ~2.7e8 at mean ~3.7e8); even
    within a single epoch-bucket the std is ~1.2e8 — **the same magnitude as a renovation's immediate
    cost (~1.2e8)**. So an R²≈0.8 fit (which the VF achieves) still leaves residual noise equal to the
    action signal it must resolve → `V'(renovate) − V'(none)` spread = −6.5e7 with **std 9.2e7 > |mean|**.
  - The warmstart buffer is **97.8% do-nothing** (and `none` even at 95% of d>0.9 near-failure slots),
    so the VF is barely trained on the consequences of *acting* — exactly the post-states the greedy
    search must rank. TD-bootstrap targets help only marginally (renovate-preferred 25%→32%).
  - Conclusion: ADP-NN as currently formulated cannot rank act-vs-wait on this instance. Candidate
    structural fixes (not yet applied — they change the comparison and need a design decision):
    (a) lower-variance targets (multi-sample/averaged MC, or advantage-style relative targets),
    (b) more act-at-high-d coverage in warmstart (raise the exploration `p_flip`), (c) train V' to
    predict a *centered* cost-to-go so the action delta isn't a small difference of large numbers.
  - **Recommendation:** XGB-ADP is now fast enough to be a fair cell — keep it and re-run. NN-ADP
    should be treated as "investigated, does not converge under MC-ADP targets" — either drop it from
    the grid or re-run only after a target-variance fix lands. Reporting it as-is would just show a
    50× regression with no learning signal.

### 0b-ii. MC rollout — 4/4 built · ⚠️ first run was buggy → FIXED, needs re-run
First 0B run produced **pathological ~10B eval (99% risk, do-nothing)**. Root cause (found + fixed):
a **vanishing rollout horizon** — configs set `max_steps` but `configs.py` read `rollout_horizon`, so
the window was dropped and `_estimate_q` used `max_steps = cfg.T - t_next`, which goes ≤0 across the
eval tail (T+tail) → zero rollouts → do-nothing → escalating C_risk. Fixes in `agents/rollout.py`
(horizon now a fixed t-independent window), `configs.py` (`_check_extra_keys` rejects unknown extras),
and the 4 configs (`max_steps`→`rollout_horizon: 100`). Local CRN validation: 3.9e9/92%-risk →
~5.4e8/~6%-risk (vs reactive base 3.6e8 at shortened T). Uses **adaptive sequential-Wilcoxon**
budgeting (`rollout_selection: adaptive`, `p_threshold 0.02`, `min/max_rollouts 20/100`).
**Open:** full 50-ep Snellius eval not yet run — re-run to confirm it lands near/below 830M base; may
only *match* base at this budget (consider higher `n_rollouts` / less-degenerate base ~0.7 to beat it).
Base policy is now the **per-asset** 0A winner (placeholder; re-injected with the expanded-0A winner).
The "830M/reactive base" figures above are noisy-instance history; the predictable-instance bar is
per-asset **795M**.
| Run | In registry | Status |
|---|---|---|
| i10p_rollout_empty | ✅ | 🔧 fixed, HELD |
| i10p_rollout_policy | ✅ | 🔧 fixed, HELD |
| i10p_seq_rollout_empty | ✅ | 🔧 fixed, HELD |
| i10p_seq_rollout_policy | ✅ | 🔧 fixed, HELD |

### 0b-iii. PPO curriculum — 1/1 built · 🟢 submitted (array 0, stage 0B-1)
| Run | In registry | Status |
|---|---|---|
| i10p_ppo_curriculum | ✅ | 🟢 submitted |

### 0b-iv. DCL — rebuilt from scratch (faithful) · ✅ verified locally · ⏳ run on Snellius
Faithful reproduction (`agents/dcl.py`, `training/dcl_trainer.py`); old hybrid
preserved at `agents/dcl_old.py` (see [docs/dcl_faithful_vs_hybrid.md](docs/dcl_faithful_vs_hybrid.md)).
**Verified** (`tests/test_dcl.py`, 23 pass + 13 rollout regression pass + CLI
`run.py` end-to-end): SH correctness, CRN determinism, oracle feasibility/
determinism for all 3×3 (decomposition × selection), one-round training for all 3
decompositions × {xgboost, nn}, VFA opt-in build+fit, checkpoint resume.

> **⚠️ Must be tested on Snellius.** Local verification used `tap_backend:"null"`
> (NullTAP, no numba) and tiny budgets — it proves correctness, **not** policy
> quality. Real screening needs FastTAP (`tap_backend:"fast"`, the committed
> default), the real travel-cost signal, a proper training budget, and the
> cross-check vs MC rollout. Notes for sizing the jobs:
> - **Multiprocessing IS supported** (added after the rebuild): `DCLTrainer`
>   parallelises both collection (DCL's "W threads" — per-episode labelling is
>   embarrassingly parallel) and evaluation across `training.n_workers` processes
>   (set to **16** in the configs); the classifier *fit* also uses cores via
>   xgboost/torch threads. Parallelism-invariant — a pure function of seed/round
>   (`tests/test_dcl.py::test_collection_is_parallelism_invariant`). So a single
>   run saturates its 16 cores; the SLURM array parallelises *across* configs too.
> - **Use the tuned per-asset heuristic as the base policy** (`heuristic_policy`):
>   already injected into the committed configs (`reactiveperasset`, 0a best-params)
>   so round-0 labels start from a strong policy.

**Proposed Phase-1 grid on `instance_10p`** (base = `sequential` + `xgboost` +
`fixed` + no-VFA; one-factor-at-a-time around it). Shared held-constant settings:
`n_rounds=5`, `samples_per_round≈3000`, fixed/SH budget
`n_rollouts=20`, `action_threshold=0.5`, tuned `reactiveperasset` base,
`n_eval_episodes=50`, `tap_backend:"fast"`. **No burn-in** (`warmup_steps` removed —
finite horizon; collection labels from t=0). Screen at `seed=42`; re-run winners at
5 seeds (Exp-1 convention).

*A. Architecture sweep* — which decomposition × classifier (6 cells, faithful default `fixed`/no-VFA):

| action_search | xgboost | nn |
|---|---|---|
| sequential   | `i10p_dcl_seq_xgb` ✅ | `i10p_dcl_seq_nn` ✅ |
| independent  | `i10p_dcl_independent_xgb` ✅ | `i10p_dcl_independent_nn` ✅ |
| local_search | `i10p_dcl_localsearch_xgb` ✅ | `i10p_dcl_localsearch_nn` ✅ |

*B. Rollout-elimination sweep* — does SH/Wilcoxon cut sims vs `fixed` at equal label quality? (hold `sequential`+`xgboost`+no-VFA):

| selection | config |
|---|---|
| fixed (base) | `i10p_dcl_seq_xgb` ✅ |
| wilcoxon | `i10p_dcl_seq_xgb_wilcoxon` ✅ |
| sequential_halving | `i10p_dcl_seq_xgb_sh` ✅ |

*C. VFA-shortcut sweep* — does truncated-rollout + VFA preserve quality while cutting the TAP cost? (hold `sequential`+`xgboost`):

| rollout_horizon / selection | config |
|---|---|
| null / fixed (base, value-fn-free) | `i10p_dcl_seq_xgb` ✅ |
| 20 / fixed | `i10p_dcl_seq_xgb_vfa` ✅ |
| 20 / sequential_halving | `i10p_dcl_seq_xgb_vfa_sh` ✅ |

**All 10 configs now exist**, per-asset base policy injected (`apply_optuna_params.py
--block heuristic_policy`), all build-canaried OK. **Registry idx 37-46** (DCL block);
dispatch with `sbatch --array=37-46 hpc/submit_array.sh` (can run concurrently with the
ADP array — QOS allows 128 jobs). Compare all on the shared-CRN eval against
`i10p_rollout_policy` (anytime upper bound) and the 0a heuristics; DCL's edge is **cheap
deployment** (classifier argmax) vs rollout's per-step search.

> **Sizing note:** all 10 configs now set `n_workers:16` (DCLTrainer parallelises collection
> + eval — see the caveat above) but still use the **verification** loop sizing `n_rounds=3,
> samples_per_round=1000, n_rollouts=10`, *not* the heavier screen sizing in the prose above
> (`n_rounds=5, samples≈3000, n_rollouts=20`). Decide before launch whether to bump — heavier =
> better labels, and now affordable since each cell saturates its 16 cores (near-linear scaling
> expected under FastTAP with hundreds of label tasks/round).

---

## Compute Budget (from [hpc/experiment_setup.md](hpc/experiment_setup.md))

- **Replication:** Exp 0 = **1 per config** (exploration). Exp 1 / Exp 2 = **5 seeds** per config
  (report with `rliable`: stratified bootstrap CIs). **Optuna tuning is never replicated** (1 run).
  See [hpc/registry_conventions.md](hpc/registry_conventions.md).
- **Workers:** learner configs use `n_workers = 16` with `--cpus-per-task=16` (the Snellius minimum
  shareable slot, so it's the smallest billed unit anyway — see
  [hpc/registry_conventions.md](hpc/registry_conventions.md); no `--mem-per-cpu`). **Optuna heuristic
  search is single-threaded** (`n_workers = 1`) — sequential, ignores extra workers. Use `n_workers:
  1` everywhere on the laptop.
- **Walltime:** 24 h per run (`time_budget: 86400`).
- Runs dispatched via HyperQueue; `hpc/run_task.py` applies the per-entry `seed`/`run_name` overrides
  from the registry.

---

<a id="gaps--open-items"></a>
## Gaps / Open Items

- **0A→0B injection: DONE.** Tuned v2 **reactive** params (thr 0.99997, repair 0.924, restrict 0.334)
  injected via `apply_optuna_params.py` into the 12 ADP `*_policy_*` warmstart blocks and the 4
  rollout `rollout_policy` blocks. All 16 build OK.
- **⚠️ MC rollout runtime exceeds 24h walltime (blocks 0B submission for those 4 configs).** Build-time
  estimate on `instance_10p`: `i10p_rollout_{empty,policy}` ≈ **5 days** for 50 eval episodes
  (2h24m/ep); `i10p_seq_rollout_*` ≈ **40h**. Structural (rollout count = n_rollouts × candidates ×
  decision-epochs), not from the injection. Fix before submitting array 0-28: cut `n_eval_episodes`
  (e.g. 50→10) and/or `n_rollouts` for the rollout configs, or give them a longer walltime. ADP/PPO
  configs are unaffected.
- ~~Exp 1 instance & config selection TBD~~ — superseded: Exp 1 = multi-seed confirmation
  **on sf20** with the round-5 champion set; see [W1](#roadmap--codingcompute-workstreams-2026-08-07-).
- ~~Exp 2 case study undefined~~ — superseded by the instance ladder (Anaheim → Amsterdam),
  gated on the paper-side G1 decision; see W4.
- This status table is hand-maintained. Auto-fill script → W0.
