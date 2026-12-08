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

> **2026-10-22:** the goal below is the 2026-07 plan. Current goal: the PPO ablation ladder (exp5, then exp6
> with stochastic renovation durations) on the synthetic Barcelona family for a T&M paper at EJOR; Exp 0-4 are
> historical (RL Paper `PAPER_PLAN.md` #22-#25).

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

## HISTORICAL — Surrogate campaign on `instance_sf20` (2026-07 → 2026-08; not reported, RL Paper #22)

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
| Round 5 (§9g) | 66–81 | 2026-08-06 (corrected 2026-08-14) | **adp_portfolio_ppo 2450M — new best overall, deployable** (learned selection over expert proposals); seqroll horizon ladder: **h20 2512M**, beats full-horizon (−8.4%) AND the champion (50/50 paired); ppo_surr seed-robust (2936/2973/3003M on shared scenarios, ≤2.3% spread); ExIt null but under-trained (~3 h); DAgger stabilizes DCL without advancing it; all five VFA rescue mechanisms failed (thin catastrophic, 151G); dqn_gnn crashed; seqroll_dclh5 second no-show. **Exp-0 screening CLOSED** |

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

Exp-0 screening is CLOSED (round-5 results, §9g). **COURSE CHANGE 2026-08-31 (PAPER_PLAN
decision #9): W8 — the PPO ablation ladder on the Anaheim gamma/Markov suite — is now the
critical path.** **Update 2026-10-22: the W8 critical path is exp5 on the Barcelona markov twins (RL Paper
decisions #21/#22); the Anaheim Exp-3/4 batches are historical and not reported.** W1's remaining items, W2's re-runs, W4's follow-ups, W5 and W7 are
PARKED (their completed results stand as the method-comparison backdrop); W6 refocuses
on the W8 table. Historical ordering note (pre-pivot): W0 gates everything; W1 and W2
were the critical path; W3–W5 behind them; W6 alongside; W7 awaiting its benchmark run.

### W0 — Housekeeping (gates all paper claims)
- [x] Commit `exp0-sf20-infra` (2026-08-07; ~3 weeks of work: travel_model, rounds 2–5
  configs, GA baseline, `.claude\`, campaign log incl. §9g results, this roadmap). Hash
  recorded in the paper workspace `PAPER_PLAN.md` dashboard — it anchors every number
  evaluated 2026-08-06.
- [x] Tagged **`exp0-close`** (2026-08-07) for the reproducibility statement.
- [ ] Optional: script to scan `results/` and auto-fill run status here (old open item).
- [x] **Local `results/` pruned (2026-11-13, 99.5 GB before):** the Anaheim-era batches
  `exp2b`, `exp3`, `exp3b`, `_exp3b_partial`, `exp_clairvoyant`, `exp4_arteries`,
  `exp4_arteries_clairvoyant`, `exp4_collapse` and the sf20 set `anchors_sf20` exist
  locally only as `results/<batch>_digest.zip` (configs, summary CSVs, per-episode
  `eval_summary.csv`, training logs and curves; no checkpoints, pickles or per-step
  episode logs). The `rl_exp4*.tar.gz` and `rl_exp5*.tar.gz` download archives are gone
  (verified against the extracted folders first). Takeaways per batch:
  `results/RESULTS_SUMMARY.md`, third edition; removed files:
  `results/_pruned_2026-11-13_manifest.csv.gz`. Paths such as
  `results/exp4_arteries/...` in the W8 entries below now resolve inside the digest zip.
  `process_results.py` no longer runs on these namespaces. The exp5 family and every
  `syn*` folder are untouched.

### W1 — Exp 1: multi-seed confirmation on sf20 (PARKED; not reported after RL Paper decision #22)
Champion set from §9g finding 7: **portfolio, seqroll_h20, ppo_surr, dcl_h5, valuedensity,
clairvoyant** (+ dqn_look as value-based representative). 5 seeds × 50 shared-CRN episodes,
rliable-style stratified-bootstrap CIs + paired Wilcoxon.
- [x] **Design decision (2026-08-14, user-approved): full-pipeline seeding, 5 seeds/method.**
  Learned methods (ppo_surr, dcl_h5, dqn_look): training seed (s42 exists; ppo s43/s44 from
  round 5). Portfolio + seqroll_h20: the PPO member/base actor MATCHES the arm's seed
  (end-to-end variance). Heuristic + clairvoyant: deterministic given CRN — 1 run each.
- [x] **Eval protocol fix (2026-08-14) — `training.eval_seed = 42` on every Exp-1 arm.**
  Two bugs found while building this: (1) evaluation scenarios were keyed on the RUN's own
  seed, so round-5's s43/s44 "paired" stats compared different scenario sets — invalid as
  paired tests (means and the seed-robustness conclusion stand); (2) the parallel eval
  path returned episodes in COMPLETION order, so snapshot `eval_summary.csv` episode
  indices were arrival order, not CRN indices — pairings from them were approximately
  aligned only. Both fixed: `eval_seed` threaded through all four trainers
  (`tests/test_eval_seed.py`), parallel evals now return CRN-ordered episodes; round-5
  snapshot arms re-evaluated with corrected indexing; s43/s44 re-scored on the shared
  scenarios via the new `evaluate_checkpoints.py --agent-dir ... --eval-seed 42`.
- [x] **Logging check** — `evaluate_checkpoints.py --save-episodes` writes full per-asset
  state + action traces per snapshot (`utils.logging.write_episode_csv`, same schema as
  the online CSV) — figure F6 input for snapshot-eval'd arms.
- [x] Config generator `configs/gen_sf20_exp1.py` + registry
  `hpc/registries/sf20_exp1.json` — **21 arms**, build-canaried (block B's 4 fail only on
  the not-yet-existing s45/s46 actor dirs, by design). Naming `exp1/sf20e1_<method>_s<seed>`.
  - Block A (0–16, dispatch now): ppo_surr s45/s46 · dcl_h5 s43–46 · dqn_look s43–46 ·
    portfolio s43/s44 · seqroll_h20 s43/s44 · clairvoyant @ 50 eps · seqroll_dclh5 3rd
    attempt · exit_ppo retry.
  - Block B (17–20, after s45/s46 finish + sync back): portfolio s45/s46 · seqroll_h20 s45/s46.
  ```
  bash hpc/submit.sh hpc/registries/sf20_exp1.json 0-16     # block A
  bash hpc/submit.sh hpc/registries/sf20_exp1.json 17-20    # block B, later
  ```
- [ ] Budget: 24 h/training arm (unchanged); seqroll_h20 completes 50 eps within 24 h
  (round-5 evidence). Post-mortem eval: `evaluate_checkpoints.py --only-final
  --save-episodes` (eval_seed comes from the config).
- [ ] Analysis script: `experiments/analyze_exp1.py` — IQM + stratified bootstrap over
  seeds × episodes, paired tests, tuning-fairness table (0A budgets vs learner budgets —
  reviewers will ask), runtime/hardware table.

**Exit:** every paper §5 number has a 5-seed artifact; G2 (champion freeze) closes in
PAPER_PLAN.

### W2 — Bug fixes & re-runs (before Exp-1 freeze; PAPER_PLAN "next steps" item 2)
**All three mysteries closed 2026-08-17/18 (Snellius logs pulled):**
- [x] **dqn_gnn — DIAGNOSED + FIXED, re-dispatch ready.** Job 25199216_76: the GAT `Net`/
  `GATLayer` classes were local to `GNNValueFn._build()`, so the first checkpoint's
  `pickle.dump(theta_prev)` raised "Can't pickle local object" and killed the run at
  ~57 min (hence the 0-byte `theta_prev.pkl`). The GNN itself was LEARNING (in-sample
  rank error 0.049 → 0.034 over its 5 fits). Fixed: classes hoisted to module level
  (`agents/fn/gnn_value_fn.py`), regression test added
  (`test_round5_features.py::test_gnn_value_fn_survives_deepcopy_and_pickle`).
  → re-dispatch `sf20surr_dqn_gnn` with the fixed code (add to the next batch).
- [x] **exit_ppo — NOT a crash: iteration-capped by design.** The retry reproduced the
  ~3 h / 6-snapshot pattern exactly because `n_iterations=6` completes in ~3 h and the
  trainer exits; 21 h of the 24 h budget are unused by construction. The null result is
  real at 6 iterations. A meaningful retry = `n_iterations≈40` or a time-budget-driven
  loop — design decision, park until the paper needs it.
- [x] **seqroll_dclh5 — infeasible as configured, recommend DROP.** Job log: builds fine,
  loads the pretrained classifier, then completes 0/50 episodes in 48 h (full-horizon
  sequential rollout around the DCL classifier: > 48 h/episode). All three "no-shows"
  were this. Full-horizon rollout is dominated anyway (§9g finding 2); a respec to h=20
  would still be ~5 h/episode. Scientific question (does rollout lift DCL like PPO)
  answerable later at h=5 with a small episode set if a reviewer asks.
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

### W4 — Multi-instance evaluation: the Exp-2 family (decided 2026-08-18, user-approved)

**Design invariants** (every instance): horizon 80 y at dt=0.5 (T=160), γ=0.97/y,
renovation ≈ 3 y, **target concurrency ≈ 3.5 simultaneous renovations** (the sf20 level),
staggered-uniform `d_init`, predictable degradation α₀=0.8 (CV≈0.22) unless noted,
`eval_seed=42`, 50 shared-CRN eval episodes per instance. Holding concurrency constant
makes lifespan a DERIVED quantity, `life ≈ N·dur/3.5 − dur` — so **realistic lifespans
emerge at scale** — and fixes the renovation flow at ≈ 93 starts/episode family-wide
(constant decision density; the per-asset-cycles rationale reframes to portfolio level).
Evaluation tail: 20 y (40 epochs) for the new instances (slower degradation needs longer
for end-of-horizon neglect to be charged); the sf20↔ana20 pair keeps 14 y for pairing.

| instance | network | N | lifespan | conc. | placement / note | question |
|---|---|---|---|---|---|---|
| `sf20` (exists) | SF 38 links | 20 | 14 y | 3.5 | max-synergy | anchor (5-seed) |
| `sf20_noisy` | SF | 20 | 14 y | 3.5 | = sf20, α₀→0.2 (CV≈0.45) | predictability axis; CVaR story under noise |
| `sf38_full` | SF | 38 | **30 y** | 3.5 | all links | saturated network; no placement-selection critique |
| `ana20` | Anaheim ~457 links | 20 | 14 y | 3.5 | max-synergy, sf20 time-params CLONE | network-size isolation (pair with sf20) |
| `ana40_corridor` | Anaheim | 40 | **31 y** | 3.5 | clustered on 2–3 corridors | concentrated synergy |
| `ana40_dispersed` | Anaheim | 40 | **31 y** | 3.5 | spread out | matched control for corridor |
| `ana80` | Anaheim | 80 | **65 y** | 3.5 | max-synergy | headline scale (4^80); realistic civil-asset lifespans |
| `ana150` | Anaheim | 150 | **120 y** (user cap, 2026-08-19) | ~3.7 realized | top-v/c congestion-weighted | practical frontier; infeasibility is a finding |

**Run plan** (compute approved): full method set × **1 seed** per new instance (sf20 stays
the 5-seed anchor); champion set only where a method is structurally infeasible (expect
rollout arms to need runtime guards at ana80+ — sequential rollout cost ∝ N per decision;
give seqroll h=20 + adaptive budgets and accept a paired episode subset rather than
letting arms die like seqroll_dclh5). Log surrogate-vs-exact wall-clock explicitly on all
ana instances — that is the F2 claim finally measured.

Prerequisites (ALL DONE 2026-08-19 except Amsterdam):
- [x] `env/network.py::load_anaheim` — TNTP data bundled (`env/data/Anaheim_*.tntp`,
  bstabler/TransportationNetworks), REAL TNTP OD matrix (38 zones, ~105k trips),
  416 nodes / 914 directed edges = **634 bidirectional links (incl. ~354 one-way —
  capacity code is duplicate-safe by design)**. TNTP first-thru-node honoured: centroids
  never carry through-traffic (`env/tap.py` Dijkstra skip; SF behaviour unchanged).
- [x] **TAP measured** (warm FastTAP): SF ≈ 1.6 ms, Anaheim ≈ 15 ms per solve — the
  remembered ~0.1/0.25 s ladder was ~10× pessimistic. Update the paper claim accordingly.
- [x] `build_synergy_instance.py` generalized: `--candidate-k` pruned pairwise sweep,
  `--select-rule {synergy,vol2cap,corridor,dispersed,all}`, synergy-matrix cache
  (`instances/_synergy_cache/`, gitignored), one-way v2c double-count fix, and a
  **cycle-aware `proxy_avgsim`** (the old single-failure proxy undercounted workload and
  inflated renovation durations ~3× on long-lifespan instances — caught on sf38_full).
- [x] All 7 instances generated + verified: durations ≈ 3 y, workload avg-sim 3.3–3.75,
  lifespans 14/30/31/65/120 y per the family table; `sf20_noisy` is a paired alpha0
  transform of `instance_sf20.json` (links/d_init/lengths byte-identical).
- [x] `configs/gen_exp2_instances.py` + `hpc/registries/exp2_instances.json`: **49 arms,
  contiguous stages T 0–6 / B 7–34 / C 35–48**, all build-canaried (35 OK now; the 14
  stage-C wraps correctly wait for stage-B PPO actors). Every embedded valuedensity node
  is re-tuned per instance from stage-T output on regeneration (sf20 fallback until then).
- [ ] `load_amsterdam`: G1 closed 2026-10-21 — Amsterdam is a POSSIBLE real-network capstone (decision #22); still a stub, do not start on spec.

**Stage-T round trip (2026-08-20).** First tuning results came back and taught three things:
1. **Centroid-connector leak (FIXED):** 4 of 5 Anaheim instances had assets on TNTP
   zone-connector links (up to 18/40 on ana40_dispersed), inflating baselines by orders of
   magnitude (3.2e12 M). The builder now excludes all 66 connector links from candidacy;
   the 4 instances were regenerated (synergy cache made this minutes). ana20 was clean.
2. **Exact-fidelity Anaheim episodes are ~60× SF** (fresh-capacity TAP ~0.1–0.3 s vs the
   15 ms warm-cache figure): the sf20 tuning protocol got only 8–56 trials in 24 h.
   Anaheim tuning arms now use 30 tuning episodes + 48 h budgets (~hundreds of trials).
   Paper note: the F2 wall-clock argument is REAL at Anaheim scale for anything that
   can't reuse warm TAP caches — quote fresh-solve times, not warm-cache times.
3. **SF tuning stands:** sf20_noisy 3,681M and sf38_full 3,395M held-out (≈3.8k trials
   each), params baked into their stage-B/C configs (with `best_value` filtered out of
   the param dict — it is Optuna metadata, not a heuristic parameter).

**Re-dispatch: stage T indices 2–6 only** (the five Anaheim tuning arms — regenerated
instances + cheaper protocol; indices 0–1 are done). Then the normal pipeline:
regenerate → B (7–34) → C (35–48).

**Tuning-TAP acceleration (2026-08-20, follow-up).** The tuner already reuses one env/TAP
across all trials (FW warm start + exact-capacity memo cache were always active). Two
knobs added for the Anaheim tuning arms (`training.tap_rel_gap: 1e-2`,
`training.tap_cache_size: 50_000` — plumbed through `make_tap`): parameter RANKING
tolerates a loose FW gap, and the bigger cache holds the fixed CRN episode set across
trials. The held-out evaluation always restores rel_gap 1e-3 (`FastTAP.set_rel_gap`
clears the memo cache on the switch — loose flows can never serve the paper-facing
number). Root cause of the slow tuning is now understood as **congestion stiffness**,
not network size: high-synergy closures push detours into the BPR^4 stiff regime where
FW hits its 100-iteration cap (~0.5–1 s/solve) — hence 8 trials on ana20 (top-synergy
assets) vs 3,418 on the old dispersed instance, same network. The loose gap cuts exactly
those stiff solves; mild-congestion solves are ~11 ms and were never the problem.

**Re-tune round trip (2026-08-21).** The five Anaheim arms re-ran under the new protocol:
trial counts 993–7,591 (ana20: 8 → 7,591 — the stiffness diagnosis was right). **Bug found:**
the re-runs reused their run dirs, and the Optuna runner's held-out evaluation *resumed*
the OLD 50-episode `eval_episodes.csv` as already complete — so the new tuned params were
never evaluated held-out (stale CSVs dated 08-20, new `best_params.json` dated 08-21).
The params themselves are valid and are baked into stage B/C. Fixes: (1) new tool
`experiments/eval_tuned_heuristic.py` re-evaluates a tuned heuristic from an optuna dir on
the shared-CRN episodes at strict tolerance (used locally for the five arms); (2) the
runner now treats an `eval_episodes.csv` older than `best_params.json` as stale (renamed
aside, fresh evaluation) instead of resuming it. SF arms: same mechanism, but identical
instance + identical re-tuned params ⇒ their stale CSVs are still valid.

**⚠️ Anaheim cost degeneracy (2026-08-21) — HOLD Anaheim stage B (indices 15–34).** Corrected
held-out baselines: ana20 71,072M · ana40_corridor 1,271,262M · ana40_dispersed 1,134,611M ·
ana80 1,794,925M · ana150 645,132M — with **travel = 98–99.9 % of cost** (SF family: 57–68 %).
Construction/risk are rounding errors, the tuned heuristics collapse to run-to-failure
(thresholds 0.97–1.0), and the three-way trade-off vanishes. Cause: real TNTP demand on a
congested grid — an arterial at eta_ren=0.05 gridlocks its detours (BPR^4), EVH/closure
10–100× SF, while €/m costs stayed at sf20 scale. Levers + probe: paper workspace
`notes\exp2-stageT-2026-08-21.md`. **SF stage B (indices 7–14: sf20_noisy, sf38_full) is
healthy and may dispatch now.** Anaheim instances will be recalibrated (likely eta_ren) and
their stage T re-run before B.

**Stage-B v2 (2026-08-24, user directive).** Stage B regenerated after the 24 h round's
analysis (results: paper workspace `notes\exp2-results-2026-08-24.md`): default training
budget **48 h**, DCL horizon ladder **h3/h5/h10/h20** restored (optimal lookahead unknown
off-sf20), and a **`_nosurr` twin for every surrogate-carrying config** (ppo, dqn — the
F2-vs-F3 ablation on every instance; DCL is exact-oracle already). 56 stage-B arms, fresh
`exp2b/` namespace (no collision with the completed 24 h runs; those remain the "24 h
budget" data point), stage C rebuilt on exp2b actors at 48 h. Registry: T 0–6 (done),
**B 7–62, C 63–76**. All 56 B-configs build-canaried; C waits on exp2b actors by design.
NOT included: clairvoyant re-runs (floors need a per-episode budget fix on Anaheim — open).

**+ Fidelity-annealed surrogate-DCL (2026-08-24, user-approved; z0=100, delta=0.5).**
`dcl_h5_surr_anneal` + `dcl_h10_surr_anneal` per instance (+14 arms → **B 7–76, C 77–90**,
91 total): the DCL oracle runs on the F2 surrogate with the exact-promotion threshold
halving each round (z = max(1, 100·0.5^round)) — round 0 ≈ pure F2 (cheap early iterations,
where surrogate-DCL was historically strongest), late rounds exact on every recurring
closure config (the label quality that won on sf20), attacking both historical
surrogate-DCL failure modes at Anaheim exact-solve prices. Mechanism:
`travel_surrogate.promote_initial/promote_decay/promote_min` (configs.py) applied per round
in `DCLTrainer.train` ([fidelity-anneal] log lines); tests `tests/test_fidelity_anneal.py`.

**Stage-B v2 results (2026-08-31, analyzed; paper note `RL Paper\notes\exp2b-results-2026-08-31.md`).**
A learner beats the tuned heuristic on all 7 instances (dcl_h20 flips sf38_full: 2,902M vs
3,395M); DCL optimal lookahead grows with saturation (sf20_noisy h3–h5 → sf38 h20 → ana80 h10,
but h20 labeling infeasible beyond SF-scale); **fidelity annealing = negative result** (schedule
executed exactly as designed, bought feasibility — only DCL policies at ana150 — but round-0 F2
labels are garbage at scale: ana80 800G vs plain 73G; runs died rounds 1–2 before z decayed;
do not iterate); PPO surr ≫ nosurr 5/7 (F2 warm-starts policy search, can't label an oracle);
DQN plateau-stopped everywhere, uniformly last, family closed. 9 arms died at the 50 h wall
pre-snapshot (ana150 plain DCL ≈10 h/labeling-episode at h3). Forward fixes already in the
generator: n_episodes=1M (sf PPO was iteration-capped at ~26 h), early_stop_tol=0 (2026-08-27).
Stage C (77–90, PPO-based wraps) dispatched 2026-08-27; sf38 wrap sits on the wrong base
(PPO 9,815 vs dcl_h20 2,902) — DCL-h20-based wrap is the one follow-up arm the table motivates.

Dispatch (resync + re-run the generator between stages):
```
bash hpc/submit.sh hpc/registries/exp2_instances.json 0-6     # T: tuning (7 × 24 h)
python configs/gen_exp2_instances.py                          # bake tuned params
bash hpc/submit.sh hpc/registries/exp2_instances.json 7-34    # B: training + floors
bash hpc/submit.sh hpc/registries/exp2_instances.json 35-48   # C: wraps
```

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
- [x] **Clairvoyant PLBE-GA (proposed AND built 2026-09-08, user-directed):**
  proposal [agents/ga/CLAIRVOYANT_DESIGN.md](agents/ga/CLAIRVOYANT_DESIGN.md); build =
  `agents/ga` refactored into one search core with two modes (`GAConfig.mode`):
  `'saa'` (this workstream's receding-horizon planner, unchanged semantics) and
  `'clairvoyant'` (perfect information: the episode's noise is replayed
  (`ReplayBank`), one solve at t=0 with the whole budget, exact `simulate_intended`
  of the plan, `act` replays it; reports `clairvoyant_cost / lb / gap` like the DP/BCD
  clairvoyant). Per Robbert's directives: the uncached-pattern estimator is the
  paper's **XGBoost quantile surrogate, pinball α = 0.2** (`surrogate.py`; refit every
  +1000 exact solves, 10 % holdout early stopping, clamped at the 0 baseline; before
  the first fit unseen patterns are bounded by 0) — the F1-additive / subset-max bounds
  are gone; **elimination pruning only** (no lazy-evaluation variant); the seed is the
  **random-permutation constructive build** (each asset's exact per-asset DP against
  the already-placed assets' fixed plans, not-yet-placed assets treated as non-existent;
  lookups priced from the cache or the F1 additive estimate — never the surrogate, which
  at 200 training patterns mispriced seeds ~100x in the ana20_mk check); search solves
  at the paper's loose 1 % TAP gap (`search_tap_rel_gap`), final plan at the strict gap.
  The batch simulator now steps the **markov** family too (uniform/escalating hazard,
  drift or geometric renovation), verified against `env.step`. `tests/test_ga.py`
  rewritten (26 tests: both dynamics, replay faithfulness, seed semantics, surrogate
  fit/refit pacing, PLBE pruning, both modes end-to-end). Block-D′ configs:
  `python configs/gen_exp3_clair_ga.py` → `hpc/registries/exp3_clair_ga.json`
  (arm `clairvoyant_ga`, 8 runs, same per-episode budgets as block D):
  (registry SUPERSEDED 2026-09-15 by `configs/gen_exp_clairvoyant.py` → `hpc/registries/exp_clairvoyant.json`: namespace `results/exp_clairvoyant/`, GA 0–7 + DP/BCD 8–15, **27 h per episode** = 4 waves × 27 h = the 16-core × 5-day envelope of one exp3b run; `WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp_clairvoyant.json 0-15`. **Landed 2026-09-25 (paper note `RL Paper` → `notes/exp_clairvoyant-results-2026-09-25.md`): GA below DP/BCD on 398/400 paired episodes by 9–20 %, converged in 0.2–3.8 h per episode (max 6.8 h) — a 6 h per-episode budget would have sufficed; BCD converges 100 % at N≤80 (2.7–3.7 sweeps), 0 % at ana150; markov floors 25/42/48/34 B (ana20_mk…ana150_mk) vs 52/101/224/381 B from the Gamma-only DP; GA floor = 0.44→0.09 × T and 0.54→0.39 × R5 from N=20 to 150; certified LB gap 0.90–0.96 (not citable). Floor of record = GA (PAPER_PLAN decision #13).** The 2026-09-09 clair-ga dispatch was lost with the quota incident and `results/exp3` was deleted on Snellius on 2026-09-15 — the v1 exp3 results survive locally; the exp3 wrap-resume registry `exp3_wraps_finish.json` W1 and the R-wrap base actors on Snellius are gone with it.) **Laptop check, ana20_mk
  episode 0, 600 s budget (727 s incl. setup + bounds):** clairvoyant_ga **27.02 B**
  (replays exactly through env.step) vs DP/BCD 1 sweep 34.39 B (12 min), R5 46.56,
  HT_PT_TS_T 52.52, T 53.95 B; the two constructive seeds alone cost 35.96 / 36.04 B;
  526 generations, 2,622 exact solves at the 1 % gap, surrogate refit 3×
  (holdout coverage 0.71 at α = 0.2). Measured bound facts
  (ana80, 160 patterns, two TAP gaps; design appendix): Anaheim congestion is nearly
  additive with a symmetric ±15 % spread, monotone 60/60 — the reason a learned
  quantile estimator is the right bound there.

- [x] **Belief mode (2026-09-15, synthesis paper — NOT an RL-paper arm):** `agents/ga`
  gained `mode='belief'` (`agents/ga/belief.py`, `BELIEF_DESIGN.md`): the receding-horizon
  planner with an analytic expected-cost fitness instead of SAA — deterministic closure
  trajectory (requires every σ_h = 0), risk via belief propagation (Gamma closed forms with
  the (τ, τ^ℓ) statistic, exact post-repair re-binning; markov = exact reachable-grid
  chain). Owned by the synthesis-paper workspace (`Papers\GA RL synthesis paper\`);
  no RL-agent code touched. Tests: `tests/test_ga.py::test_belief_*`.
- [x] **det_blend composition rule (2026-09-20, user-approved shared-code change for the
  synthesis paper's α sweep):** the instance JSON key `det_blend` (default 0) now sets the
  environment's TRUE blend (`experiments/configs.py` → `EnvConfig.det_blend`); the CV ladder
  in `PPOTrainer` composes on top of it — rung blends `b + (1−b)(1 − i/(r−1))`, from 1 down
  to the instance's `b`, never below — and `evaluate()` asserts `det_blend == b` instead of
  `== 0`. Behaviour at b = 0 (every existing instance, incl. the running exp3b batch) is
  bit-identical. Tests: `tests/test_det_blend.py` (19, four new).
- [x] **Markov hazard table (2026-09-26, user-requested shared-code refactor):** the K-state
  chain is now fully described by a per-asset table `p[y]` (`env/degradation.py::
  markov_hazard_table` / `markov_hazard_at`), read by the env step, the clairvoyant stepper/DP
  and the GA planner alike. 'uniform' and 'escalating' reproduce the old arithmetic
  bit-for-bit (locked by `tests/test_markov_hazard_table.py`); new hazard `'geometric'`
  (`markov_hazard_ratio` = p(1)/p(0), instance key) is a fixed curve of normalized
  condition, clamped at 1 and recalibrated to e_fail, so the state count K can be varied
  as the synthesis paper's Markov α knob (D18). Existing instances unaffected.
- [x] **Synthesis instance ladders (2026-09-28):** `configs/gen_synthesis_instances.py` →
  `instances/synthesis/instance_syn_ana{20,40,80,150}_{gamma,markov}_cv{50,30,20,10,05}.json`
  (40 files). Lifespan CV ∈ {0.5, 0.3, 0.2, 0.1, 0.05} is the uncertainty axis; everything
  else (assets, lengths, costs, d_init, μ_h, horizon) is copied from the Exp-3 gamma base.
  Gamma: (α0, β) solved jointly for discrete-time pristine mean lifespan == e_fail AND the
  target CV (fixed β/α0 would let the mean drift 14.9 → 14.3 y across the ladder). Markov:
  hazard 'geometric' ratio 8, K nearest to the target CV (ana20: K = 5/11/17/24/27 →
  CV 0.509/0.298/0.193/0.093/0.041), mean exactly e_fail, d_init shared (unsnapped).
  Monte Carlo through the env step functions confirms means/CVs; tests
  `tests/test_synthesis_instances.py` (9). `--check` flag reruns the Monte Carlo.
- [!] **FINDING 2026-09-29 (affects Exp-3 and the synthesis ladder): four unclosable assets
  dominate ana20.** Single-closure travel (F1 LUT, exact TAP, η_ren = 0.05) on
  `instance_exp3_ana20`: asset 0 = 148 B per epoch (890 B per renovation), asset 1 = 35 B,
  asset 5 = 27 B, asset 7 = 15 B per epoch — vs 0.4–5 M for the other 16 and c_ren 25–77 M.
  Never renovating those four and paying escalating risk for the whole horizon costs 20–34 B
  discounted (34 B at mean failure times; repairs/restrictions trim it), which is the risk
  floor every policy shows (GA-belief 22–25 B, DP clairvoyant
  22.4 B, PPO 43 B): the instance's optimum is degenerate ("let the critical corridors fail"),
  a BPR-explosion artifact of fixed demand + 5 % residual capacity on corridors without
  alternatives, not a scheduling trade-off. The same four assets sit in every synthesis
  ladder instance (copied base). Diagnosis runs: GA-belief with null TAP 2.1 B vs exact TAP
  24.9 B (20 min) / 22.3 B (additive fidelity) / 28.3 B (no surrogate). Fix options (decision
  pending): exclude corridors whose per-renovation closure travel exceeds κ·c_ren at
  generation, cap EVH per epoch, or raise η_ren for such corridors.
  **→ Superseded 2026-09-29** by decisions #15/#16 (per-asset risk base, artery candidates,
  traffic_cost_factor 10). The synthesis ladders (`instances/synthesis/`) are regenerated
  from the new exp3 bases with only the degradation block changed
  (`gen_synthesis_instances.py --base-dir`, provenance incl. base sha256 in comments);
  `configs/synthesis_event_ladder.json` measured rates are stale until re-measured.
- [ ] **syn1 prepared 2026-09-29 (synthesis batch 1, ana20 CV ladder, 10 instances; not committed).**
  Generator `configs/gen_synthesis_batch.py`; upload `syn1_sync.tar.gz` (tracked + untracked
  files of the merged checkout). **Shared t=0 solve (v2, same day):** the t=0 problem is identical
  in every episode and in every re-optimizing arm of an instance (fixed d_init -> same root, same
  belief, same 24 h init pool), so it is solved once and loaded by every episode
  (`agents/ga/init_snapshot.py`: plan + elites + pattern cache + surrogate + bandits, refused on
  any search/budget/instance/horizon/root mismatch; `GAConfig.init_plan_path`). Per-episode
  budgets unchanged (P/E: 24 h t=0 plan + own 24 h re-opt pool; S: 48 h plan). Removes the
  duplicated t=0 work (GA SBU ~160k -> ~76k) and the GA's t=0 run-to-run noise from the
  episode spread.
  - `syn1_init` (bundle, `hpc/submit_ga_init.sh` -> `experiments/ga_init_solve.py`): task 0 =
    ten 48 h solves (S) + 6 replicate solves, task 1 = ten 24 h solves (P/E) + 6 replicates
    (agent seeds 43/44 on gamma cv50, gamma cv10, markov cv30: the GA's own t=0 spread).
    Snapshots in `results/syn1_init/` (excluded from result packs by `--exclude='*.pkl'`).
  - `syn1_static` (10): S, 50 episodes of plan execution; `--dependency=afterok:<init>_0`.
  - `syn1_ga` (160): P{1,2,5,10,20}_{eq,pr} + E{1,2,3}_{eq,pr}, 16 episodes (one wave),
    walltime 29 h; `--dependency=afterok:<init>_1`.
  - Sample size is sequential: `experiments/syn1_sample_size.py` reads wave 1, computes the SD
    of PAIRED differences (arm vs S, best vs runner-up) and the episodes needed for a 1 %
    half-width; re-dispatching with a larger `--episodes` runs only the new episodes
    (Trainer.evaluate resume skips episodes already in eval_episodes.csv).
  - `syn1_floors` (20) and `syn1_ppo` (50, HT_PT_TS_T x 5 seeds) as before.
  - NB `training.final_eval_episodes` must equal the episode count: experiments/run.py's final
    evaluation reads it (default 50), not n_eval_episodes.
  - Event-ladder fix: the JSON's 4-decimal thetas had been rounded ABOVE their grid state in
    12 of 30 rungs (e.g. 0.963 > 26/27), which disables the top-1 rung for on-grid Markov
    states; thetas are now exact and the generator derives them from K (test added).
  - GA metrics: `ga_trigger_epochs` / new `ga_reopt_skipped` are refreshed every epoch (they
    were only written inside an optimisation round).
  - Checks: full suite on the merged tree 353 passed / 4 skipped; 240/240 configs build with
    risk_rate == instance risk_base_per_asset; smoke runs of S, P5, E1, E3, both floor solvers.

### W8 — PPO ablation ladder (Anaheim Exp-3/4 historical; exp5 on Barcelona = the paper, see the exp5 entries below)

Supervisor-meeting outcome (PAPER_PLAN decision #9): the paper's narrative is **PPO and
its variants**; the Exp-2b champion rotation showed no single-method story, but ppo_surr
was the all-rounder (1.45× of per-instance best, only method with full coverage and no
feasibility failures). Each measure gets isolated in an ablation ladder. This workstream
SUPERSEDES the pending follow-ups of W1/W2/W4 (Exp-1 block B, dqn_gnn re-run, sf38
DCL-h20 wrap, remaining exp2b stamps/wrap re-runs — all PARKED; the exp2b table survives
as the method-comparison backdrop). W5 (SDP bound) and W7 (GA) stay parked.

**Stage nomenclature** (run-name grammar; a config is the ordered stage list it runs):
- [ ] **syn1 part 1 (2026-10-08; `rl_syn1_part1.tar.gz`): floors + t=0 solves.** DP/BCD floors
  3.98–4.38 B (gamma cv50→cv05) and 4.31–4.61 B (markov); clairvoyant GA 2–5 % above DP on every
  instance (paired t ≥ 13), GA stopping on stall after 15–30 min/episode, BCD in 3–5 sweeps.
  Cost split 57/40/3 % travel/maint/risk. The t=0 solves all stopped on the 300-generation stall
  (0.4–6.8 h): the 24 h and 48 h snapshots are identical; replicate seeds spread 0.3 % (gamma)
  to +3.8 % (markov cv30). Static-plan expected cost / DP floor: 1.98→1.09 (gamma), 1.63→1.12
  (markov) across the CV ladder. PPO (syn1_ppo) had 10/50 runs 3–8 h into training; nothing
  evaluated. Write-up in the paper folder, `analysis/syn1_part1.md`. Pitfall: re-discount
  eval_episodes.csv with gamma**dt (the env's per-epoch value), not the annual instance gamma.
- [ ] **syn1 package 2026-10-12 (packed mid-batch; `analysis/syn1_status_2026-10-12.md` in the paper
  folder).** S complete; 2/160 P/E runs done; PPO unevaluated. Belief evaluator validated: strict-TAP
  re-evaluation of the static plan = realized 50-episode mean (maint+risk +0.1–0.5 %, travel exact).
  `ga_best_fitness`/snapshot `plan_cost` are at `search_tap_rel_gap` 0.01 → travel +5–7 %, total
  +2–3 % vs realized: never compare planned with realized. markov cv50 P20: −5.6 % vs S (paired
  t −7.9), `budget_alloc` eq ≡ pr because every round stops on `stall_generations` (0.7 h of the
  24 h pool used); GA jobs finish in ~1 h, not 29 h.
- [ ] **GA coordinate descent built 2026-10-14 (not committed; synthesis).** `agents/ga/coord.py`:
  per-asset DP coordinate descent (CE proposals via `perasset_dp` from the observed start state —
  `agents/clairvoyant.py` gained backward-compatible `h0/ell0/r0/nf0` kwargs on `perasset_dp`,
  `asset_plan_cost`, `_asset_classes`, plus `_initial_completion`; travel priced by
  `seed.asset_penalty_lut`, extracted from the constructive seed; acceptance on the true belief /
  replayed fitness, batched). `GAConfig`: `cd_sweeps`, `cd_polish`, `cd_frac`, `reopt_method`
  ('ga'|'cd'), `cd_lookup`, `cd_quantiles`, `cd_tol`; metrics `ga_cd_*`. Old t=0 snapshots still
  load when the cd_* knobs are at their defaults. Tests: 3 DP (non-free starts vs brute force,
  mid-renovation lock, defaults bit-identical) + 11 GA.
- [!] **FINDING 2026-10-14: the Markov certainty-equivalent path was degenerate.** `CENoiseBank` gave
  every asset a constant uniform (0.70 at 'mean'); a Markov asset advances iff u < p(state) and
  p = 0.08–0.39 in the low states of the cv50 chain, so the CE path NEVER degraded and every
  per-asset DP (constructive seeds, and the new coordinate descent) answered "do nothing" on all
  Markov instances — the seeds the syn1 Markov GAs started from were empty plans. Fix: for
  markov dynamics the bank now uses an equidistributed golden-ratio sequence per asset
  (frequency of advances ≈ p in every window, deterministic, de-synchronised across assets);
  the DP on it plans ~5 renovations per asset over the 94-year horizon (test added). Gamma
  paths unchanged. Affects every Markov seed from now on (syn1 Markov GA results stand as run).
- [ ] **CD smoke 2026-10-14** (ana20 markov/gamma cv50, 1 episode, 600 s + 600 s): realized B€ —
  S 10.95 / 8.87; P5 7.17 / 6.93; P5+polish 7.63 / 6.51; CD1 (descent every epoch) 7.16 / 6.44;
  CD5 6.85 / 6.71. Descent-only rounds ≥ GA rounds at equal budget, 3–15 s per round, lowest
  nervousness (0.13). Write-up: paper folder `analysis/cd_smoke_2026-10-14.md`. Next: syn2 arms.
- [x] **syn1 complete (2026-10-17, `rl_syn1.tar.gz`): 160 GA re-opt runs × 16 eps, S × 50, floors, PPO cv50
  only.** Re-opt gain vs S: P1 −30/−21 % (gamma/markov cv50) → −1.7/−1.4 % (cv05); monotone in
  frequency; E3 between P1 and P2 at half the rounds; P1 closes 47–68 % of the S→DP gap at CV ≥ 0.1.
  PPO HT_PT_TS_T cv50: 6.17 ± 0.36 / 6.61 ± 0.14 B (beats S, loses to P1…P10); 40 PPO runs stopped at
  12–30 h unevaluated (parked). eq ≡ pr (≤ 0.16 B). Write-up in the paper folder,
  `analysis/syn1_results.md`.
- [ ] **Descent diagnosis + belief proposals + GCD (2026-10-18; synthesis, not committed).** On the
  converged syn1 plans a descent round to convergence costs seconds (2 sweeps, ≤ 1.5 TAP solves per
  candidate) but finds 0.0–0.4 %; from the same mid-episode incumbent a 300 s GA round finds −6.8 %
  (markov cv50) / −1.2 % (gamma cv50): CE proposals (one deterministic path) are the weak link.
  New `agents/ga/belief_dp.py` (renovate-only per-asset DP under the belief, exact; default
  `cd_proposals='belief'`), `coord.py` greedy mode (`'gcd'`, `cd_order`), `GAConfig.cd_proposals /
  cd_method / cd_order`, `reopt_method` accepts 'gcd'; fingerprint ignores cd_* without the polish so
  descent arms share the GA arms' t=0 snapshots. `configs/gen_synthesis_batch2.py` → syn2 (80 runs:
  CD{1,2,5,E}, GCD{1,2,5,E}; GA{1,2,5,E} reused from syn1). Tests: 95 GA/DP/synthesis pass.
- [ ] **D25 (2026-10-18): `belief` → `analytical`** (`agents/ga/analytical.py`, `analytical_dp.py`,
  `ANALYTICAL_DESIGN.md`; `mode='belief'` still accepted). No certainty-equivalent path in analytical
  mode any more: constructive seeds and descent proposals use `AnalyticalProposer`; `cd_proposals` /
  `cd_quantiles` removed. New `GAConfig.stall_seconds` (plan unchanged for t seconds → round ends;
  GA and descent alike; `stall_generations` retired). `configs/gen_synthesis_batch2.py` now emits
  the full syn2: S + GA/CD/GCD × {1,2,5,E} = 130 runs + `syn2_init.json` (10 shared 24 h solves,
  one task). Analytical head-to-head at t=60 (markov cv50): CD −2.42 %, GCD −2.48 %, CE −0.35 %,
  GA round 300 s −6.77 %.
- [ ] **syn2 packed (2026-10-18, `syn2_sync.tar.gz`).** F2 pricing gate in `PatternCostCache` (`pricer`
  median surrogate, online out-of-sample MAPE over 200 solves, `pricer_ready`), `seed.asset_penalty_lut`
  lookup `'gated'` (default for seeds and descent). Seeds check: analytical seed with exact pricing =
  6.29 B exact on gamma cv30 (≈ the converged GA plan); the earlier 22.7 B seeds came from a gate that
  opened on 20 predictions. syn2 = 130 runs + `syn2_init.json` (16 solves: 10 shared + 6 replicates).
  **Repacked after the gate audit** (same day): the gate opened at ~700 solves inside seed 1 and, with
  no further exact solves from the DPs, never closed (seeds 22.7 B, GCD smoke realized 21.9 B).
  `PatternCostCache.price` now solves every `surrogate_audit_every`-th (10) priced pattern exactly
  (keeps the MAPE live) and every pattern denser than the pricer's training support. Emulation on
  gamma cv30: seeds priced by a pricer trained on one full exact seed cost 6.25/6.44 B vs 6.29 B
  all-exact. GCD smoke: GCDE/GCD1 run clean from the shared snapshot.
- [ ] **syn5 — renovation-duration axis (2026-10-27, D29 + D30), DISPATCHED 2026-10-27.**
  - Shipped in the combined bundle `syn4ir+syn5+exp5-bcn80diag_sync.tar.gz` (full working tree,
    `make_sync.py --untracked`). It ships the synthesis `env/mdp.py` and `experiments/configs.py`
    (`markov_renovation` / `renovation_noise`, defaults unchanged), which the RL session's
    exp5-bcn80diag delta bundle had left out; `tests/test_exp5_bcn80diag.py` 15/15 pass on this tree.
  - Snellius jobs: rl_exp5_bcn80diag 28620539 (RL, 0-9), rl_syn4ir_final 28620553 (0-9), rl_syn5_init
    (id in `$INIT`, between 28620553 and 28620607; 0-1), rl_syn5 PI-DP 28620607 (0-9), rl_syn5_ir
    28620627 (10-19), rl_syn5_dep 28620629 (0-59, afterok init: resubmit if an init task fails).
  - First check: IR wall time per episode against the 24 h budget (project-noise smoke never finished).
  - What it is: random renovation durations as a second uncertainty axis. Wiener progress for both
    families (`markov_renovation='wiener'`): h = 1 at the start, h ← h − μ dt + σ √dt ε, done at h ≤ 0
    (inverse-Gaussian durations). Mean-preserving ladder, duration CV {0.10, 0.20, 0.40}
    (= {0.5, 1, 2} × the 20 % road overrun anchor), calibrated per asset in discrete time
    (`env/renovation.py`). 30 new instances `instance_syn_bcn20_{fam}_cv{XX}_dur{10,20,40}.json`
    (`configs/gen_synthesis_duration_ladder.py`); CV 0 reuses syn3 + syn4ir.
  - Project-indexed progress noise (D30, new `EnvConfig.renovation_noise`, default `'calendar'` = the
    RL paper, bit-identical). `'project'` keys the progress stream by (asset, project k), so a
    project's duration does not depend on when it starts. Under calendar noise the clairvoyant timed
    its starts into short-duration windows: dur40 PI 1.078 B vs dur0 1.182 B (episode 0, markov
    cv30). Non-anticipative arms have the same cost law under both indexings. All syn5 instances set
    `'project'`. `env.set_state` refuses project noise.
  - Clairvoyant / IR mirror (`agents/clairvoyant.py`): replay and per-asset stepper follow the
    project cursor; `perasset_dp` under project noise is indexed by the project count k (one batched
    backward sweep over t for all cycles with E_k ≤ t; exact on markov). `Penalty.ren_series`
    (`agents/ga/info_relax.py`) prices each progress step at all start epochs at once. Per-asset DP
    on dur40: 0.3–0.8 s plain, 0.8–1.0 s with the IR penalty (calendar 0.3–0.7 s; the unbatched
    first version was 3–6× slower).
  - Tests: `tests/test_duration_axis.py`, `tests/test_project_noise.py` (8: default calendar,
    start-independent durations, replay == env, DP exact and unbeaten by 200 random plans, penalised
    PI). Regression 82 + 100 pass with the default.
  - Smoke: NOT completed under project noise (the end-to-end PI-DP/IR runs were stopped; the batched
    DP reproduces the unbatched values to 1e-15). Calendar-noise smoke on dur40 episode 0: CD1 ran
    clean (before CD1 was dropped), PI-DP 2.1 h, IR 1.7 h on the laptop.
  - Generator `configs/gen_synthesis_batch5.py --pi-levels 40` (scoped 2026-10-27, Robbert: Snellius
    share goes to the RL runs first):
    - syn5_init = 30 GA t=0 solves (all three levels) in 2 tasks; S and MA1 start from these plans.
    - syn5_dep = 60 runs: S + MA1 on all 30 instances. CD1 dropped (MA1 beats it on syn3).
    - syn5 = 20 runs: PI-DP + IR (travel, λ 1) on dur40 only. Their configs differ from
      `syn3_*_PI-DP` and `syn4ir_final_*` only in instance and run name, so dur40 vs dur0 changes the
      duration CV alone (same 16 CRN episodes, eval seed 42, budgets).
  - Dispatch (82 tasks):
    `INIT=$(sbatch --parsable --time=63:00:00 --job-name=rl_syn5_init --array=0-1 hpc/submit_ga_init.sh hpc/registries/syn5_init.json)`;
    `sbatch --time=120:00:00 --job-name=rl_syn5 --array=0-9 hpc/submit_array.sh hpc/registries/syn5.json` (PI-DP);
    `sbatch --time=30:00:00 --job-name=rl_syn5_ir --array=10-19 hpc/submit_array.sh hpc/registries/syn5.json` (IR);
    `sbatch --dependency=afterok:${INIT} --time=63:00:00 --job-name=rl_syn5_dep --array=0-59 hpc/submit_array.sh hpc/registries/syn5_dep.json`.
- [ ] **syn6 — tuned OLFC objective: planning discount rho (2026-10-30). Tune stage regenerated Gamma-only (D32,
  30 runs) and DISPATCHED 2026-11-03 (job 28860391, in `syn7+syn6_sync.tar.gz`, see syn7 below); stage final
  after it is back.**
  - What: `GAConfig.plan_discount` = rho in (0, 1]; a round plans with gamma * rho per epoch (every evaluator,
    seed and descent proposal sees it via a temporary env config swap in `GAPlannerAgent._optimize`, restored on
    exit like the search TAP gap); realized costs keep the true gamma. `plan_discount_scope='reopt'` (default):
    re-opt rounds only, so the arm shares the syn3 GA t=0 snapshot (the knob leaves the snapshot fingerprint).
    Metric `ga_plan_discount`; `ga_best_fitness` of an affected round is the rho-discounted planned cost.
  - Why: the OLFC's open-loop tail prices the far future as if the plan were never revised (hedging bias);
    rho is a cost function approximation of the OLFC objective (Powell 2019), tuned by simulating the OLFC.
  - Carrier CD1 (Robbert). Stage tune: rho in {1.0, 0.99, 0.98, 0.96, 0.93, 0.90} x 10 bcn20 instances, 8
    episodes of eval seed 1042 (60 runs, `hpc/registries/syn6_tune.json`). Stage final: per instance the rho with
    the lowest mean realized tuning cost (`configs/syn6_rho_choice.json`) as CDT1 on the 16 eval-seed-42 episodes,
    paired with syn3 CD1: `python configs/gen_synthesis_batch6.py --stage final` once results/syn6_tune/ is back.
  - Dispatch (needs results/syn3_init/*.pkl on Snellius): `sbatch --time=63:00:00 --job-name=rl_syn6_tune
    --array=0-59 hpc/submit_array.sh hpc/registries/syn6_tune.json`. Not smoked on bcn20 (no local snapshot
    pickles); tests `tests/test_ga.py -k plan_discount` (4).
- [ ] **2026-11-13 — plan-revision log (`GAConfig.plan_log`, GA-only, default off; NOT in syn7resume_sync).**
  - What: every round's plan goes to agent_metrics.csv as a diff against the plan in force before it, on absolute
    epochs: column `ga_plan_diff` = "t:i:a ..." for the entries at epochs >= the round epoch that changed; the first
    round logs its non-idle entries; epochs without a round log ''. `agents/ga/plan_log.py`: `encode_diff`,
    `apply_diff`, `plans_from_metrics(path, episode)` -> {round epoch: (188, 20) plan in force after that round}.
    Hooked in `_commit_plan` (GA and CD rounds) and `_apply_init_snapshot` (the shared t=0 plan). Not part of the
    t=0 fingerprint; no change to trainer, logger or pool.
  - Size (bcn20, a round every epoch): measured 18 KiB of text per episode with 10-generation GA rounds (242 entries
    at t=0, then 11 per round on average, at most 30). Upper bound if every round rewrote all remaining non-idle
    entries: 107 KiB (cv05) to 199 KiB (cv50) per episode, i.e. <= ~3 MB per 16-episode run and <= ~100 MB per
    30-run batch.
  - Tests `tests/test_plan_log.py` (3): encode/apply round trip; end to end through Trainer.evaluate, where the
    rebuilt plans reproduce the executed (feasibility-masked) action at every round epoch; plan_log off writes no
    column. GA tests + deadline + compaction: 104 pass.
  - Also: `tests/test_ga_deadline_rule.py` relaxed (a second, legitimate deadline stop can occur in the measured
    round; the copy in syn7resume_sync has the stricter assertion, which is timing-flaky; jobs do not run tests).
  - To use: set `"plan_log": true` in agent.extra of new GA/MA/CD configs (needs agent.py, config.py,
    init_snapshot.py and plan_log.py in the next bundle).
- [ ] **2026-11-13 — missing MA1 episodes were OOM kills; robust eval pool (shared code, approved by Robbert).**
  - Evidence (sacct + hpc/logs, jobs 28860319 syn7_dep, 28620629 syn5_dep): every MA1 task with missing episodes ended
    with its batch step OUT_OF_MEMORY (MaxRSS 29.2-29.4 GB / 28 GiB). `multiprocessing.Pool` replaced the killed
    worker, lost its episode, and `imap_unordered` waited until the walltime: syn7 idled ~50 h x 16 cores x 13 tasks.
  - Fix: `training/robust_pool.py::robust_imap_unordered` (persistent workers, waits on pipes AND process sentinels).
    A dead worker's task is reported (stderr + `WorkerLostError` with exit codes), a replacement starts while tasks
    remain, the other episodes finish and are saved, and the job then exits non-zero (FAILED, not TIMEOUT). Used by
    `Trainer.evaluate`, `Trainer._gate_eval` and `hpc/resume_missing_eval.py`. Training collection pools unchanged.
    Without failures the results are identical to the old pool (test: parallel == serial evaluation CSV).
    `tests/test_robust_pool.py` (5 tests: normal, killed worker with replacement, task exception, edge cases,
    Trainer.evaluate parallel == serial); `tests/test_resume_missing_eval.py` passes.
  - **Memory driver (found, fixed in agents/ga):** under random durations `analytical_random` registers EVERY
    enumerated closure pattern in the `PatternTable` (up to 16 per epoch per evaluated plan), not only the solved
    ones. The table grew by ~200 rows per generation and never shrank, at 274 B per row. It is also pickled into each
    t=0 snapshot, which every worker loads: S tasks from 14k-33k-generation snapshots peaked at 16-23 GB vs 7.4-7.8 GB
    for seed-plan snapshots, ~+0.6 GB per process. Second term: the analytical-random pattern memo sat at its 200k cap
    (~2.1 kB per entry, ~420 MB). XGBoost adds a fixed ~0.23 GB after the first fit (+0.23 GB transient per refit at
    500k rows); the column memo is <= ~100 MB.
    Fixes (all GA-only):
    1. `PatternTable` stores rows in one growing uint8 matrix (274 -> 164 B per row in memory, 47 B pickled). Same
       ids and order; old-format snapshot pickles load (`__setstate__`).
    2. Pattern memo keyed by a 16-byte blake2b digest of the marginals, values as two arrays, cap 200k -> 50k
       (~2.1 -> ~0.7 kB per entry, <= ~35 MB). (1) and (2) are bit-identical: `simulate_analytical_random` pattern
       weights, mr_sum and attr_sum equal the old code exactly on 6 random genomes, fresh and memo-hit passes.
    3. `GAConfig.table_compact_rows` (default 300 000; 0 = off; excluded from the t=0 fingerprint, so existing
       snapshots load): at the start of a re-opt round, once the table holds more than that many unsolved rows,
       `PatternCostCache.compact_table()` keeps only the solved patterns (relative order and `_values` insertion
       order kept) and `analytical_random.forget_table()` drops the memo entries holding old ids. New metrics
       `ga_table_rows`, `ga_table_dropped`. Duration-CV-0 runs never reach the threshold. After a compaction the
       search path can differ from the uncompacted one (ids change), but MA1 rounds are wall-clock bounded and never
       were bit-reproducible.
    Tests: `tests/test_pattern_table_compact.py` (4). E2E: an MA1 episode (cv05 dur160, null TAP) with compaction in
    every round ran clean and kept one row per cached id. The local memory profile script is in the paper repo's
    session scratchpad (not kept).
  - Full suite after the memory fixes + robust pool (2026-11-13): 572 passed, 4 skipped (38 min).
  - **Deadline rule for re-opt rounds (Robbert, 2026-11-13):** `GAConfig.reopt_gen_skip_frac` (0.5; 0 = off) and
    `reopt_gen_ema_alpha` (0.1). Per episode, in re-opt rounds only (t > 0), the agent keeps exponentially weighted
    averages of a generation's wall time and of a memetic phase's wall time (phases that ran a descent). A generation
    is not started (the round ends) when the round's remaining time < skip_frac x the generation average, and a
    memetic phase is skipped when it is < skip_frac x the phase average. Both keys are outside the t=0 fingerprint.
    Metrics `ga_gen_ema_s`, `ga_memetic_ema_s`, `ga_gen_deadline_stops`, `ga_memetic_deadline_skips`. Not covered:
    the start of a round (seeding + elite re-evaluation) and the final descent polish. Test
    `tests/test_ga_deadline_rule.py` (2).
  - **Bundle `syn7resume_sync.tar.gz`** (repo root, 14 files, DELTA): agents/ga/{patterns, analytical_random, agent,
    config, budget, init_snapshot}.py, training/{robust_pool, trainer}.py, hpc/{resume_missing_eval.py,
    submit_resume.sh, registries/syn7_resume.json}, 3 tests. Checks: trainer.py on Snellius (last carrier
    syn4ir+syn5+exp5-bcn80diag, 10-27) equals HEAD, so only today's edit differs; every other shipped file differs
    from its last carrier only by today's edits; no path overlap with the RL session's bundles since 11-03
    (sfg, bcnmixed*, sf20-padc, exp5-bcn80diag-dedupe*); no new imports beyond the stdlib (hashlib).
    Registry `syn7_resume.json`: the 13 incomplete syn7 MA1 runs, 57 episodes, 2-7 per task. A task runs
    min(16, missing) workers, so at most 7 workers share 28 GiB (>= 4 GiB each). The resumed episodes run the new
    code (compaction + deadline rule) next to episodes from the old code in the same run (results comparable, not
    bit-identical; MA1 rounds never were).
    Dispatch (from ~/Code_v2 after `tar -xzf syn7resume_sync.tar.gz -C ~/Code_v2/`):
    `sbatch --time=80:00:00 --job-name=rl_syn7_resume --array=0-12 hpc/submit_resume.sh hpc/registries/syn7_resume.json`.
    Needs results/syn7_init/*.pkl and results/syn7/<run>/ on Snellius (both there). After a few hours:
    `sacct -j <id> --format=JobID%22,State,Elapsed,MaxRSS` (expect well under 28 GB).
- [ ] **syn7 + syn6 tune + syn5 resume + IR re-runs — Gamma only (D32), DISPATCHED 2026-11-03
  (`syn7+syn6_sync.tar.gz`, DELTA bundle; replaces the earlier `syn7_sync.tar.gz`, which was not dispatched).
  Jobs: syn7_init (id in $INIT), syn7_dep 28860319, syn7 28860323, syn7_ir 28860326, syn7_tl 28860356,
  syn6_tune 28860391, syn5_resume 28860395.**
  - **Multi-start IR inner solve (shared `agents/clairvoyant.py`, approved by Robbert 2026-11-03).** In the
    penalised branch of `solve_clairvoyant` only: after the old single BCD run (its value logged as
    `ir_inner_single`), the plain PI plan (unpenalised BCD from the best unpenalised start = what PI-DP returns)
    and every other start (do-nothing, DP, penalised DP, warm) get their own penalised BCD; the minimum is
    `ir_inner`. Also logged: `ir_best_start`, `ir_start_objs` ("name:value;..."). Why: on markov cv05 known
    plans beat the single-start inner value on 14/16 episodes (LB_IR above MA1); for Gamma the known-plan check
    had no power on cv50. penalties=None is bit-identical (checked against the shipped 10-27 module, 6
    episodes); the single-start value equals the old ir_inner. ~4-5 BCD runs per episode instead of 1:
    `time_budget_s` 100 h, walltime 120 h. Test `test_multistart_inner_never_worse_than_single_start_or_pi_plan`.
  - **IR re-runs:** dur0 (syn4ir_final) and dur40 (syn5) Gamma IR cells re-run with the new solver as
    `syn7/<inst>[_dur40]_IR-travel-l100`, next to the new dur80/dur160 IR cells (syn7.json ids 10-29).
  - **syn6 tune (folded in):** `gen_synthesis_batch6.py --stage tune` now Gamma only (`--families`), 30 runs
    (5 instances x 6 rho, eval seed 1042, 8 episodes), from the syn3 GA t=0 snapshots on Snellius.
  - Robbert 2026-11-02: Markov out of the picture (may come back); more extreme duration noise; a trafficless
    bound per instance; GA stall = "over an hour AND >= 2 generations"; finish the incomplete syn5 runs.
  - **Delta bundle** (`hpc/make_sync.py syn7+syn6 --only --extra ...`, new opt-in flag): 193 files, synthesis only
    (agents/clairvoyant.py, agents/ga/{agent,config,info_relax,init_snapshot}.py, the syn7 (102) / syn6_tune (30)
    / syn5-MA1 (30) configs, 10 instances, registries, generators, resume driver, tests; 196 tests pass). The RL session's uncommitted edits in this checkout (env/mdp.py, agents/ppo.py,
    training/ppo_trainer.py, experiments/configs.py) are NOT shipped. Shipped GA files import nothing new.
  - **Stall rule:** `GAConfig.stall_min_generations` (default 0 = time alone, bit-identical; old snapshots load):
    the time stall fires only once that many consecutive generations also failed to improve. syn7 sets 2.
  - **dur80 / dur160** (duration CV 0.80 / 1.60): `gen_synthesis_duration_ladder.py --levels 80 160`. The
    calibration pmf horizon is now max(60, 12 D, 60 D cv^2): at CV 1.6 the old horizon truncated the tail
    (fit landed on mean 6.0 / CV 2.2 for D = 5). dur10-dur40 regenerate bit-identically (checked). Fit errors
    ~1e-14; MC mean within 0.9 %. Durations at CV 1.6 (D = 10): median 5, p90 24, p99 80 epochs, P(1 epoch)
    0.13; no project stream of eval seed 42 (16 eps x 20 assets x 200 projects) exceeds the 512-step bank.
  - **Trafficless arm CD1-TL**: syn3 CD1 with `tap_backend='null'`, CD t=0 in-episode (`init_method='cd'`,
    exact lookups). Travel 0 in planner and realized cost; assets decouple, so CD1-TL is the OLFC of the
    separable problem (>= its optimum). The lower side, sum_i V_i^TL(s0) from the per-asset closed-loop DP
    (`info_relax.expected_perasset_dp`, new `rep='left'` = lower bound), is computed locally
    (paper repo `analysis/scripts/trafficless_bound.py`): gamma cv50 0.570 B (mid) / 0.565 (left, 512 cells),
    flat across duration CV.
  - **syn5 resume:** `Trainer.evaluate(resume=True)` reruns ids c..n-1 after c completed episodes; the
    incomplete syn5 MA1 runs have holes (e.g. cv10 dur40 has 9 of {1..15}), so the normal resume would duplicate
    and skip. `hpc/resume_missing_eval.py` + `hpc/submit_resume.sh` run exactly the missing ids and append
    (metrics written under the existing header). `tests/test_resume_missing_eval.py` (serial + 3 workers):
    holes refilled bit-identically, no duplicates, idempotent. Registries `syn5_resume.json` (8 Gamma runs,
    35 episodes) and `syn5_resume_markov.json` (9 runs, 40 episodes; not dispatched, D32).
  - Batch (`configs/gen_synthesis_batch7.py`): syn7_init 14 GA t=0 solves in one task (dur80 + dur160 x 5,
    + re-solves of the 4 syn5 Gamma cells that stalled at the seeds: cv50 dur10/20/40, cv30 dur20);
    syn7_dep 28 (S + MA1); syn7 30 (PI-DP on dur80/dur160, IR on dur0/40/80/160); syn7_tl 30 (CD1-TL on
    dur0 ... dur160); syn6_tune 30.
  - Dispatch (from ~/Code_v2 after `tar -xzf syn7+syn6_sync.tar.gz -C ~/Code_v2/`):
    `INIT=$(sbatch --parsable --time=63:00:00 --job-name=rl_syn7_init --array=0 hpc/submit_ga_init.sh hpc/registries/syn7_init.json)`;
    `sbatch --dependency=afterok:${INIT} --time=110:00:00 --job-name=rl_syn7_dep --array=0-27 hpc/submit_array.sh hpc/registries/syn7_dep.json`;
    `sbatch --time=120:00:00 --job-name=rl_syn7 --array=0-9 hpc/submit_array.sh hpc/registries/syn7.json` (PI-DP);
    `sbatch --time=120:00:00 --job-name=rl_syn7_ir --array=10-29 hpc/submit_array.sh hpc/registries/syn7.json` (IR);
    `sbatch --time=63:00:00 --job-name=rl_syn6_tune --array=0-29 hpc/submit_array.sh hpc/registries/syn6_tune.json`;
    `sbatch --time=24:00:00 --job-name=rl_syn7_tl --array=0-29 hpc/submit_array.sh hpc/registries/syn7_tl.json`;
    `sbatch --time=90:00:00 --job-name=rl_syn5_resume --array=0-7 hpc/submit_resume.sh hpc/registries/syn5_resume.json`.
- [ ] **syn4ir — information-relaxation bound (2026-10-25), DISPATCHED 2026-10-27 (job 28620553, in the
  combined `syn4ir+syn5+exp5-bcn80diag` bundle; see syn5 above).**
  - What it is: the penalised perfect-information problem (Brown, Smith & Sun 2010). PI-DP is given the
    separable value-function penalty from `agents/ga/info_relax.py`.
  - Shared code (approved by Robbert, bit-identical default): `penalty=` in `perasset_dp`,
    `asset_plan_cost`, `_bcd` and `solve_clairvoyant`. `ClairvoyantAgent` gets `ir_penalty`/`ir_lambda`,
    registered in `_CLAIRVOYANT_EXTRA_KEYS`.
  - Tests: `tests/test_info_relax.py` (11). Zero-mean penalty against `gamma_step`/`markov_degrade_step`;
    with an exact V̂ the penalised value equals V* on every path; λ = 0 is bit-identical.
  - Laptop pilot (episode 16, BCD converged): gamma cv50 PI 1.024 → travel λ 1 1.224 B; markov cv30
    1.159 → 1.203 B.
  - Generator `configs/gen_synthesis_batch4.py`; final run = travel, λ 1, 10 runs × 16 episodes, eval seed 42.
    Metric `ir_inner` per episode.
  - Dispatch: `sbatch --time=30:00:00 --job-name=rl_syn4ir_final --array=0-9 hpc/submit_array.sh
    hpc/registries/syn4ir_final.json`.
  - Side note (not changed): `_lower_bounds` passes `np.outer(tau, gpow)` (already discounted) as
    `travel_penalty`, which `perasset_dp` discounts again. LB-cache is therefore double-discounted: still
    a valid but looser bound.
- [ ] **syn3 on BARCELONA (2026-10-20, D27 + amendment) — PACKED `syn3_sync.tar.gz`, supersedes the Anaheim build below.**
  bcn20 ladder `instances/synthesis/instance_syn_bcn20_*` (`gen_synthesis_instances.py --base-pattern 'instance_bcn{n}.json'
  --prefix bcn`; degradation identical to ana20; audit `results/_instance_audit_syn_bcn/`: no FAIL, C3 hub WARN 5.78).
  Laptop smokes (bcn20 gamma cv30): 1 h GA t=0 -> 2.003 B after 2 generations (seeding ~1 h); PI-DP 300 s -> 1.542 B in
  22 min (1 BCD sweep; deadline checked per asset); PI-MA 300 s -> 1.154 B in 64 min (seeding); a 462 s re-opt round =
  ONE generation in 960 s. Hence (2026-10-21, matching the RL setup's 120 h) 60 h t=0 + 60 h re-opt, PI 117 h/episode,
  walltimes 63 h / 120 h (PI), stall 60 min, tau 50; snapshots results/syn3_init/<inst>_{ga,ma,cd}_init60h.pkl.
  SO floor -10.1 M/epoch (SO lb 1 333 833 vs UE 1 364 702 veh-min). Registries: syn3_init (3 x 14 solves: GA t=0 + rep,
  MA t=0 + rep, CD t=0), syn3 (20: PI-DP, PI-MA), syn3_dep (93: S, GA1, GAE, CD1, CDE, MA1, MAE, SMA, SCD, CD1fromMA x3).
  Dispatch: INIT=$(sbatch --parsable --time=63:00:00 --job-name=rl_syn3_init --array=0-2 hpc/submit_ga_init.sh
  hpc/registries/syn3_init.json); sbatch --time=120:00:00 --job-name=rl_syn3 --array=0-19 hpc/submit_array.sh
  hpc/registries/syn3.json; sbatch --dependency=afterok:${INIT} --time=63:00:00 --job-name=rl_syn3_dep --array=0-92
  hpc/submit_array.sh hpc/registries/syn3_dep.json
- [ ] **syn3 built (2026-10-20, Option A + MA vs GA vs CD; `configs/gen_synthesis_batch3.py`, D26).** Registries
  `syn3_init` (2 tasks, 26 solves: MA t=0 x10, CD t=0 x10, MA replicates 6), `syn3` (30: MA1, MAE from the syn2
  GA snapshots via `memetic_scope='reopt'`; PI-MA clairvoyant, 6 h/episode, logs LB0), `syn3_dep` (23: SMA, SCD
  frozen 50 eps; CD1 from the MA snapshot on 3 instances). New code: `memetic_scope`, `init_method='cd'`,
  `ga_lb0/ga_lb_cache` metrics, `experiments/so_bound.py` (certified travel floor: SO lb 1 395 011 vs UE baseline
  1 420 931 veh-min -> -8.48 M per epoch, identical for all ten instances). MA calibration (gamma cv30, warm 1 h
  snapshot 6.218 B, one 462 s re-opt round at t=1): plain GA 6.2457 B (4.9 gen/s); MA tau 25 6.1927 B, descents
  94 % of the round; MA tau 100 6.1879 B, 85 % (one first-descent of 187-296 s dominates; median 5-7 s); the 3
  descents per phase returned identical gains (targets converge to the same plan). Frozen: tau 100, top 3,
  depth 10. Full suite 403 passed, 4 skipped. Laptop smokes: all config types load and run (MA1 loads the GA
  snapshot, no phase at t=0; PI-MA logs LB0 1.46 B vs clairvoyant 5.18 B at 300 s); 900 s t=0 solves: MA 6.373 B
  (100 gens + 1 phase), CD-only 6.233 B (6 sweeps, 44 columns) vs 1 h GA 6.218 B. PACKED `syn3_sync.tar.gz`
  (0.89 MB, 1976 files, incl. results/syn3_so). Needs results/syn2_init/*.pkl on Snellius (MA1/MAE load them).
  Dispatch: INIT=$(sbatch --parsable --time=27:00:00 --job-name=rl_syn3_init --array=0-1 hpc/submit_ga_init.sh
  hpc/registries/syn3_init.json); sbatch --time=29:00:00 --job-name=rl_syn3 --array=0-29 hpc/submit_array.sh
  hpc/registries/syn3.json; sbatch --dependency=afterok:${INIT} --time=29:00:00 --job-name=rl_syn3_dep
  --array=0-22 hpc/submit_array.sh hpc/registries/syn3_dep.json
- [ ] **Memetic GA (2026-10-20).** `memetic=True`: CD phase every `memetic_every` (5) generations on the
  `memetic_top` (3) best distinct not-yet-descended plans, depth `cd_sweeps`, Lamarckian, per-round
  proposal memo in `coordinate_descent` (memetic rounds only). Metrics `ga_memetic_*`. 108 GA/DP/synthesis
  tests pass. Default off; a memetic arm needs its own shared t=0 solve (fingerprint). Not in a registry.
  Smokes (gamma cv30, 10-min t=0 snapshot, one round at t=1): (1) 300 s wall-clock — uninformative: 3-13
  generations, the memetic arm never reached its first phase yet differed from plain by 48 M (= noise);
  (2) 20 generations — plain 6.559 B in 378 s; memetic (tau 5, top 3, depth 1) still running after 40 min,
  stopped: with a COLD cache and the pricing gate closed every descent prices 20 LUTs by exact TAP solves
  (up to ~560 per asset). syn2's CD rounds took 2-25 s only because the 24 h t=0 cache was warm.
  DECIDED (Robbert 2026-10-20): phases run only when the pricing gate is open (`ga_memetic_gated`).
  Instrumented run with the gate rule (10 generations, tau 5, top 3, depth 1, cold snapshot): gate opened
  at gen 5; phase 1 = 3 descents, 177-220 s each (~355 audit + ~500 candidate-evaluation exact solves per
  descent), best 6.649 -> 6.422 B; phase 2 at gen 10 = 3 descents, 54-60 s each, best -> 6.279 B. Plain GA
  after 20 generations: 6.559 B in 378 s. Memetic after 10: 6.279 B (-280 M, -4.3 %) in 1686 s (part of it
  sharing the CPU with another run). Not an equal-time comparison; the memo did not hit across distinct
  plans (each descended plan has its own contexts), as expected. Next check: equal wall-clock, warm cache.
- [ ] **DP mutation (2026-10-19).** `mut_dp=True` adds `operators.DPColumnMutation` (one asset's column ->
  its DP best response, gated pricing, GA acceptance) to the mutation pool; bandit gets a 6th arm; metrics
  `ga_mut_dp_*` (incl. `declined`) and `ga_mut_p_<op>` (bandit draw probabilities, first time logged).
  Guards: `mut_dp_max_solves=25` (decline when the gate is closed and the LUT needs more exact solves),
  `mut_dp_max_per_gen`. Smoke 2026-10-19 (gamma cv30, 600 s init, 300 s round at t=1, gate closed):
  unguarded 22 calls = 264 s / 1349 solves, round overran to 493 s, 3 generations either way. Default off; syn2
  snapshots load only with it off (fingerprint). Not yet in any registry.
- [x] **syn2 done (2026-10-19, `rl_syn2.tar.gz` -> `results/syn2/`, `results/syn2_init/`).** 130/130 runs.
  CD/GCD = GA at CV >= 0.2, better at CV <= 0.1, at 1/10-1/50 of the re-opt compute; descent converges in
  96-100 % of rounds; GA1/GA2 share-bound (462/924 s share <= 600 s stall). Gate open 94-100 % of descent
  episodes at MAPE 4-8 %. Analysis: paper folder `analysis/syn2_results.md` + `analysis/scripts/`.
- **HT** — heuristic tuning: Optuna valuedensity on the instance. Budget **4 h**, stopping early after **1 h without a new best parameter set** (user, 2026-08-31).
- **PT** — PPO warmstart: BC/imitation of the HT-tuned heuristic. Stop when the
  **training loss** has not improved for **1 h** (NEW criterion — current curriculum
  gates phase 0 on an episode count, phase 1 on eval-cost plateau; needs code).
- **TS** — PPO training with F2 surrogate travel. Same 1 h train-loss plateau stop.
- **T** — PPO training on the exact instance (F3). Uses the **remaining** budget of the
  48 h training wall.
- **R[h]** — rollout-on-eval wrap around the finished actor, rollout horizon h epochs,
  h ∈ {5, 20, 240} (240 ≥ T=200 ⇒ effectively full-horizon). Eval-time only — R arms
  re-use the `HT/PT/TS/T` actor of the same seed, no new training.

**Config ladder per instance × seed** (4 trained arms feed 3 eval wraps):
1. `T` — PPO from scratch, no curriculum (the "no-measures" anchor).
2. `HT/PT/T` — warmstart, no surrogate phase.
3. `HT/PT/TS/T` — the full curriculum (the exp2b champion recipe under the new budgets).
4. `HT/PT/TS/T/R5`, `.../R20`, `.../R240` — decision-time planning on top of 3.
Isolation axes: **curriculum** (1 vs 2 vs 3) and **decision structure** — all-at-once
(the plain PPO head, arms 1–3) vs sequential vs local-search (both exist in
`agents/rollout.py`: `SequentialMCRolloutAgent` / `action_gen: local_search`).
**Decided 2026-08-31 (user):** R{5,20,240} run sequential (matches exp2b seqroll) plus
ONE local-search twin at h=20 (`R20ls`) → 4 R-cells per instance × seed.

**Instance suite (Anaheim; superseded by the Barcelona family, decision #21, and not reported, #22):**
Anaheim-only, **N ∈ {20, 40, 80, 150} × degradation ∈ {gamma-Wiener ("normal"), markov}**
= 8 instances. Generation changes vs Exp-2:
- **Asset selection (decided 2026-08-31, user — replaces the Exp-2 synergy/corridor/
  dispersed rules for ALL instances):** rank all bi-directional links by baseline
  **(traffic volume)² / capacity** (volume from the UE assignment on the unclosed
  network) and take the top N down the list. **First merge chains: wherever two links
  border each other in a node with only those two links (degree-2 pass-through), merge
  them into one asset** (they share their flow; build detail: merged asset scored with
  the common chain flow and the bottleneck (min) capacity — confirm at implementation).
- **Remove the variance in expected life upon renovation** (post-renovation lifespan
  parameters set to their mean, not drawn).
- Same concurrency/lifespan scaling rules as Exp-2 otherwise.
**Markov process (code to build):** escalating-hazard chain — transition probability from
state y to y+1 is **x · 2^y** (i.e. x / 2x / 4x / 8x over a 4-state ladder before
failure), with x calibrated per asset so the expected lifetime matches the instance's
target: E[life] = dt · Σ_y 1/(x·2^y) = 1.875·dt/x ⇒ **x = 1.875·dt / e_fail**. Extends
the existing `dynamics: markov` variant (uniform-rate chain, added 2026-08-24); keep the
uniform variant available, add e.g. `markov_hazard: escalating` + generalize
`markov_n_states`. Renovation under markov: existing geometric `markov_renovation_step`,
now with the de-variance change above.

**Protocol:** **5 seeds per algo per instance** (full-pipeline seeding, eval_seed 42,
50 shared-CRN episodes, exact fidelity — Exp-1 protocol, decision #7). Trained arms:
3 × 5 × 8 = **120 training jobs**; R wraps: eval-only jobs on the seed-matched actors.
**Decided 2026-08-31 (user): HT runs INSIDE the 48 h wall, PER SEED** — every seed of
every HT-carrying arm spends its own 4 h tune (fully end-to-end pipeline variance; the
tuned-heuristic baseline row gets 5 seed observations per instance for free; arm 1 `T`
has no HT and spends all 48 h training). **R240 (decided 2026-08-31, user): cap the
episode count** — run a reduced shared-CRN prefix (10–15 episodes) inside a generous
walltime and report with its smaller n (round-5 evidence: full-horizon sequential
rollout >48 h for 50 eps on sf20; Anaheim TAP ~10× dearer).

**Pipeline changes (ALL BUILT 2026-08-31, tests green — run commands in
`configs/gen_exp3_configs.py`):**
- [x] Escalating-hazard Markov chain + calibration (`env/degradation.py` hazard='escalating',
  EnvConfig.markov_hazard; markov + sigma_h=0 → deterministic drift renovation in
  `env/mdp.py`; `tests/test_markov_dynamics.py` — note: escalating lifespan CV 0.59 >
  uniform 0.46 at K=4, the slow first state dominates variance).
- [x] **Merged multi-link assets**: nested `asset_links` groups ([[l1,l2],l3,...]) via
  `env/network.py:_asset_edges_from_links` (padded asset_edges; every capacity site was
  already duplicate-safe). Tests: `tests/test_exp3_suite.py`.
- [x] Suite generator `configs/gen_exp3_instances.py`: baseline-UE (volume)²/capacity
  ranking, degree-2 chain merge (54 merge nodes → 514 candidates, longest chain 3),
  de-varianced renovation, 8 paired instances (`instances/instance_exp3_*.json`;
  markov twins: d_init snapped to the 4-state grid).
- [x] PT/TS **train-loss plateau stop**: `training.phase_loss_plateau_seconds` (PT: BC
  loss; TS: EMA(0.9) of batch mean episode reward — PPO's clip loss is not a monotone
  progress measure, so "training loss" is operationalized as the on-policy objective);
  `curriculum_phase1_max_episodes = -1` skips TS (the HT_PT_T arm).
- [x] **In-job HT stage**: `training.curriculum_heuristic_tune` → Optuna TPE tune of the
  BC-target heuristic on the REAL env (relaxed tap_rel_gap, restored after) inside the
  run's own budget, per seed; best params → `<run>/ht_best_params.json`
  (`PPOTrainer._run_ht_tune`).
- [x] **In-job post-hoc eval**: `training.posthoc_eval` → after training the task runs
  the shared-CRN eval itself (`evaluate_checkpoints.posthoc_eval`, now callable; falls
  back to the saved final agent when a run has no snapshots). Walltime
  `#SBATCH --time=58:00:00` (48 h train + 10 h eval). Wrap arms keep the inline final
  eval with the new `training.final_eval_episodes` knob (R240: 10 episodes).
- [x] **Standardized results processor** `experiments/process_results.py --namespace exp3
  --baseline T`: groups (instance × arm) over seeds → mean, seed-std, t-based 95% CI,
  pooled P50/P90/CVaR10, paired-vs-baseline delta + Wilcoxon on the shared-CRN episode
  profile; reads posthoc/snapshot eval_summary.csv, falls back to discounting
  eval_episodes.csv for wrap arms. analyze_exp1.py stays for the sf20 archive.
- [x] **Configs + registry** `configs/gen_exp3_configs.py` → 280 configs,
  `hpc/registries/exp3.json`: block A (trained: T, HT_PT_T, HT_PT_TS_T × 5 seeds × 8
  instances) = **0–119**; block B (R wraps: R5/R20/R240 sequential + R20ls local-search
  on the seed-matched HT_PT_TS_T actors) = **120–279**, dispatch after A + resync.
  All arm types build-canaried (R arms fail only on the not-yet-existing actor dirs).

**Block A results (2026-09-03; paper note `RL Paper` -> `notes/exp3-blockA-results-2026-09-03.md`).**
120/120 runs completed with the in-job HT tune + eval (first zero-local-eval campaign);
processor output `results/exp3/summary.csv`. Headline: **plain T is co-champion** — the
full ladder helps modestly on 5/8 (−1..−7.5%), ties ana80, loses ana20 (+10%) and
ana150_mk (+24%); **HT_PT_T is harmful at scale** (+31..+57%, seed-σ up to 55%) → TS
mostly repairs PT's instability rather than adding on top of scratch. Markov twins
1.35× (N=20) → 3.24× (N=150) costlier than gamma twins. Block B (R wraps, 120–279)
is the remaining axis — dispatch next.
**+ Block C: TS_T (2026-09-03, user-directed after the HT_PT finding)** — surrogate
phase without HT/PT (`training.curriculum_ts_only` builds the F2 curriculum env with
phase 0 disabled; surrogate warms up through the demand-labeling schedule alone),
isolating TS against plain T. 40 arms, registry **280–319**; blocks B+C dispatch
together: `bash hpc/submit.sh hpc/registries/exp3.json 120-319`.
**+ Probes (2026-09-03, user-directed):** every run now persists its trained
surrogate (`travel_surrogate.pkl`: model + label store + demand tracker, saved by
run.py after training), and `process_results.py` gained two post-hoc probes —
`--probe-surrogate` (raw F2 predictions vs exact TAP on the most-demanded UNLABELED
closure configs from the run's own tracker, ≤ `--probe-solves` (default 1000) exact
solves per run → bias%, MAPE%, Spearman; shell rebuilt via build_experiment so the
additive-LUT feature column matches training exactly) and `--probe-critic`
(expected −V(s_t) vs realized discounted future cost over every eval-episode state
→ bias%, MAE%, Pearson, first/second-half-of-horizon bias split). Integration test
in tests/test_exp3_suite.py. **Both probes also run ON-NODE** at the end of every
posthoc_eval job (training.run_probes, default on; training.probe_solves, default
1000) — the complete pipeline (train → eval → surrogate accuracy → critic
calibration) happens on Snellius, writing per-run `surrogate_probe.json` /
`critic_probe.json`; process_results.py then only AGGREGATES those (source
column 'in-job' vs 'local'), recomputing locally only for legacy runs. NOTE:
block-A runs predate all of this — their surrogate accuracy is unmeasurable post
hoc (label counts from SLURM logs only); their critic probe runs locally;
blocks B+C carry everything on-node.
**+ Block D: clairvoyant floors (2026-09-03, user-directed)** — the exp3 suite had
NO valid floors (exp2's Anaheim clairvoyants were budget-starved at 1,200 s/episode).
8 configs (one per instance, deterministic given CRN), registry **320–327**,
dispatchable parallel to B/C. Per-episode BCD caps 2 h/2 h/4 h/8 h for N=20/40/80/150
(BCD stops early at its local optimum; check `bcd_converged` per episode before
citing a floor). Markov twins valid as-is: BCD + evaluation run through
env.stochastic_transition; the Gamma-assuming DP warm start affects tightness only.
**+ Block CV: exp3-cv-alpha (2026-09-04, user-designed)** — semi-deterministic dynamics
curriculum: per-asset degradation increment = det_blend·E[increment] +
(1−det_blend)·sampled (gamma: mean a/beta with restriction-scaled a; wiener: diffusion
scaled by 1−det_blend; markov: det_blend·min(p,1)/K + (1−det_blend)·advance/K —
lifespan-preserving at every det_blend, off-grid d during blended training accepted,
escalating hazard via the analytic continuation p(d) = x·2^min(d·K, K−1) (user,
2026-09-04 — smooth doubling per stage, exact at grid points); markov renovation
unblended). Rung ladder in PPO Phase 2 (`training.det_blend_rungs=5`
→ α ∈ {1,.75,.5,.25,0}; advance on `det_blend_plateau_seconds` (1 h) EMA-reward plateau
or the deadline cap remaining/(rungs remaining) — the α=0 rung is guaranteed ≥1/5 of
phase-2 time). The blended config exists ONLY around `_collect_batch`
(restore-in-finally); `evaluate()` asserts det_blend==0; noise draws are
blend-independent so CRN stream positions are preserved. Arm `CV_T` (no HT/PT/TS) × 8
instances × 5 seeds; run names in the exp3/ namespace → summary + probes join block A's
`T` baseline automatically. Registry `hpc/registries/exp3_cv_alpha.json`: **CV 0–39,
clairvoyant 40–47** (the block-D configs folded in; ⚠ do NOT also dispatch exp3.json
320–327 — same run dirs). Tests: `tests/test_det_blend.py` (12). Literature framing:
noise/randomization curricula (ADR), continuation/graduated optimization,
certainty-equivalent control; in-DB anchor Cutler/Walsh/How 2015 [69DUAIEM] —
multifidelity extended from the cost model to the transition model.
**+ Per-stage timing (2026-09-07):** `PPOTrainer` now writes `<run>/phase_timing.json`
(HT/PT/TS/T + det-blend rungs: start/end seconds, episodes, episodes/hour, HT trials,
rung exit reason) — runs dispatched before this (exp3 A/B/C, cv-alpha) predate it; for
those, `experiments/phase_timing.py --logs "hpc log/exp3"` derives the same table from the
timestamped SLURM .out files. Block-A archive alone yields only per-phase EPISODE counts
(training_log.csv has no wall-clock column).
**+ Protocol v2 (2026-09-07, user directives — applies to every FUTURE PPO run; the
dispatched exp3 blocks A/B/C and cv-alpha ran under the old protocol):**
1. **F1 is retired.** PT (phase 0) always collects on the exact env
   (`curriculum_phase0_on_real_env` default → True; generator sets it + disables the
   additive curriculum LUT; surrogate `fallback: 'exact'`). Consequence for isolation:
   PT is now the same stage with or without TS. Block A's HT_PT_T (PT on F1, 14–18k
   cheap episodes) vs HT_PT_TS_T (PT on exact, <1k episodes) was a confound — the
   ladder needs a re-run under v2 before the curriculum-isolation claim is made.
2. **Phase probes** (`training.phase_probes`): at the PT and TS exits, critic
   bias/MAE/corr, actor entropy, action mix and agreement with the BC target on
   exact eval episodes → `<run>/phase_probes.json` (`PPOTrainer._phase_probe`).
3. **Relaxed training TAP** (`training.train_tap_rel_gap` = 1e-2): all training
   collection (HT/PT/TS/T, sequential and spawn workers) at 1e-2; every evaluation at
   the strict construction tolerance (`evaluate()` switches + restores; strict restored
   at train exit so the in-job posthoc eval/probes are exact).
4. **Wall-clock cadence, evaluation POST-HOC** (user, 2026-09-07: costly evals must not
   eat training time): `training.defer_eval` skips every in-loop evaluate();
   `training.snapshot_interval_seconds` (7,200) writes agent-only snapshots on a
   wall-clock cadence in every phase, and the PT/TS exits write TAGGED snapshots
   (`meta.json` phase). The in-job posthoc eval (`evaluate_checkpoints.posthoc_eval`,
   running in the 10 h walltime slack after training) then scores every snapshot + the
   final agent on the shared CRN set (final/tagged × 50 episodes,
   `training.snapshot_eval_episodes` = 10 for interval snapshots), writes
   `eval_curve.csv` (with a phase column), per-entry `eval_summary/episodes.csv` +
   `probe.json`, and `phase_probes.json` (PT/TS/final probes, incl. BC-target agreement
   via the saved `ht_best_params.json`). `eval_interval_seconds` now only paces the
   training-stats log. Everything is recomputable locally with the same script.
   Clairvoyant note: its DP warm start builds a per-asset single-closure travel table
   (an F1-style device) but the cost it reports is simulated exactly — unaffected by the
   F1 retirement. (Its validity as a FLOOR is a separate matter — see the 2026-09-08
   results below.)
Baked into `gen_exp3_configs.py` defaults (NOT regenerated — dispatched configs are
untouched); the ladder re-run under v2 is **exp3b** (below). Test:
`tests/test_exp3_suite.py::test_protocol_v2_*`.

**Results — blocks B (wraps), C (TS_T), CV (CV_T), D (clairvoyant) landed 2026-09-08**
(paper note `RL Paper\notes\exp3-results-2026-09-08.md` + workbook; processed with
`process_results.py --namespace exp3 --baseline T --probe-surrogate --probe-critic`;
`summary.csv` now carries `n_paired`, and partial wrap traces keep their CRN episode ids
so paired deltas stay aligned — fix of 2026-09-08). Headlines:
- **R5 (sequential rollout, h=5, on the HT_PT_TS_T actor) is the dominant measure**:
  paired on its own actor's CRN episodes it wins 1568/1583 episode-pairs, −19% (ana20)
  to −77% (ana150) — the gain grows with N; renovations/episode fall 2–10×, mean
  simultaneous closures to 3–6. R20/R20ls only ran at ana20 (1–41 episodes) and do not
  beat R5 there; R240 produced nothing.
- **Block B walltime failure**: the inline 50-episode evaluation (16 workers) fits 58 h
  only for R5 at N≤80 (ana150 R5: 0.3–0.6 episodes/h → 18–32 of 50; ana150_mk 0–16).
  R20 ≈ 10× R5 per episode. Episodes are written incrementally and
  `Trainer.evaluate(resume=True)` continues from the completed count →
  `configs/gen_exp3_wraps_finish.py` / `hpc/registries/exp3_wraps_finish.json`:
  **W1** (0–16) resumes the 17 incomplete R5 runs (unchanged configs, needs
  `sbatch --time=120:00:00`, rome max 5 d); **W2** (17–56) = R20/R20ls at N∈{20,40} on a
  10-episode CRN prefix (NEW `_e10` config files, same run dirs) — a protocol choice;
  ana80/ana150 R20/R20ls and all R240 proposed dropped as infeasible.
- **TS_T** (surrogate phase, no HT/PT) beats T on 6/8 (−6…−30%, p<0.05), ties ana80/
  ana80_mk, beats HT_PT_TS_T on 6/8, lowest seed spread → HT_PT is the harmful
  ingredient. **CV_T** (det_blend ladder): harmful at N=20 (+59% / +11%, 3/5 ana20 seeds
  land high) but −2.4…−12.6% at N≥40, significant, and much lower seed spread at
  ana80_mk; throughput identical to T; the ladder used 30–35% of the episodes at N=20
  and 50–65% at N≥80 (deadline cap, not plateau, ended most rungs). Normalized average
  over the 8 instances (cost / T; missing wraps charged as their actor):
  T 1.00 · CV_T 1.03 · HT_PT_T 1.20 · HT_PT_TS_T 1.01 · TS_T 0.89 · R5 0.55.
- **Clairvoyant (block D) is NOT a floor**: `agents/clairvoyant.py::_asset_step` models
  Gamma+Wiener only (no markov branch) → on the 4 markov twins the perfect-information
  schedule costs 20–57% MORE than the best learner; on the Gamma instances BCD hit its
  time cap after 2 sweeps at N≥40 (not converged; ana20 converged in 3–4), so the
  number is an upper bound on the clairvoyant optimum; the certified LB (travel-free
  decomposition) is 84–99% below it. No EVPI claim from block D as is.
  **Markov support built 2026-09-08** (`agents/clairvoyant.py`, tests
  `tests/test_clairvoyant_markov.py`): the per-asset stepper mirrors the env's markov
  branch exactly (uniform/escalating hazard, restriction scaling, absorbing snap,
  deterministic drift renovation when every σ_h = 0 else geometric completion) and the
  per-asset DP runs on the EXACT reachable condition set (1/K grid + start + one-repair
  images + advance closure) — no grid slack on markov (DP value == exact plan cost).
  **Block D must be re-run** (upload `agents/`; on Snellius `rm -rf results/exp3/*_clairvoyant`
  FIRST — the inline evaluator resumes from a complete `eval_episodes.csv` and would
  return the old numbers — then `bash hpc/submit.sh hpc/registries/exp3_cv_alpha.json 40-47`).
  **What BCD costs (measured 2026-09-08, ana80, FastTAP at the strict 1e-3 gap):** DP
  warm start 0.17 s/asset (14 s for N=80); per sweep, per asset, a 3-way × H travel
  lookup = 3·H = 600 TAP solves at 80–213 ms each (the strict gap; cache only helps
  repeated joint configs — the DP plan has 144 distinct configs over 200 epochs and
  ~3.6 simultaneous closures) → 48k solves ≈ 2.8 h per sweep at N=80, ≈ 5 h at N=150;
  the DP best response is 0.1–0.3 s and the acceptance test negligible. Sweep count is
  therefore set by the TAP budget (2 sweeps in 4–8 h), not by convergence. Second
  observation (ana20_mk, episode 0): the travel-free DP warm start renovates identical
  assets in lockstep — its exact joint cost is 3,026 B vs 254 B for do-nothing — so BCD
  starts from do-nothing and sweep 1 is a sequential greedy construction.
  **Speed-up options (exact fixed point preserved unless noted; decision pending):**
  (a) incremental exact LUTs — memoize each asset's (3,H) lookup and rebuild only the
  epochs whose joint class vector changed since it was built (≈30 dirty epochs per
  accepted plan instead of 600 solves; sweeps ≥2 become 10–20× cheaper, convergence
  within budget becomes realistic); (b) dedupe solves by joint-config key across
  (asset, class, epoch) — the config repeats over consecutive epochs; (c) relaxed TAP
  gap (1e-2) for LUT builds with the exact 1e-3 simulation for acceptance and the
  reported cost (inner loop 3–5× faster; the fixed point is then coordinate-optimal
  w.r.t. the relaxed lookup); (d) cheap-proposal / exact-acceptance: DP on an F1
  (single-closure τ_i) or pairwise lookup, exact TAP only on the changed epochs
  (monotone in the exact objective); (e) a per-instance pairwise-interaction travel
  table (N²·9/2 solves once, shared by all episodes/seeds: ≈1.2 h at N=80, ≈4 h at
  N=150) makes BCD TAP-free and also yields an LP/MILP lower bound — the only route to
  a certified floor that is not 84–99% loose. Within-episode parallelism (Jacobi
  sweeps) cuts wall time, not CPU; the job already runs 16 episodes in parallel.
- Critics: bias −25…−77%, corr ≈0 at N=150 for every arm incl. CV_T. PPO at ana20 is
  training-unstable under the constant LR (batch cost ±50% between 1000-episode windows)
  → final-policy evaluation is partly a lottery; exp3b's 2 h snapshots + post-hoc curve
  expose it; candidate fixes: best-training-EMA snapshot selection (validation-free) or
  LR annealing. Surrogate probes (40 TS runs): bias ≈0%, MAPE 0.6–0.8%, Spearman >0.999.
- Open: SLURM logs (`hpc log/exp3`) for per-phase/per-rung wall-clock (`phase_timing.py`)
  and the two anomalies (ana150_mk R5 s43: 0 episodes; ana20 R20 s42: 1 episode in 57 h).

**+ exp3b-ladder-v2 — the ladder under protocol v2 + the fused CV/TS arms (generated
2026-09-08, extended 2026-09-09, NOT dispatched):** `configs/gen_exp3b_configs.py` →
`hpc/registries/exp3b.json`, **240 configs** under `results/exp3b/`: block A (0–159)
T · HT_PT_T · HT_PT_TS_T · TS_T; block CV (160–199) CV_T; block CVTS (200–239) CVTS_T;
8 instances × seeds 42–46. **Budget 110 h per run inside a 120 h walltime** (user,
2026-09-09: "aiming for the best agent"; the 10 h slack covers the post-hoc evaluation
of ~55 interval snapshots) — dispatch with `WALLTIME=120:00:00 bash hpc/submit.sh
hpc/registries/exp3b.json 0-239` (`hpc/submit.sh` gained the WALLTIME override).
The generator asserts every v2 marker + the budget; canary-built.
*Fusing CV and TS (user, 2026-09-09; built in `training/ppo_trainer.py`,
`_DetBlendLadder`, tests `tests/test_det_blend.py` ×15):*
- `det_blend_phase = 'TS'` runs the α ladder INSIDE Phase 1 on the surrogate env
  (α 1 → 0 while episodes are cheap; the α=0 TS rung exits on its plateau, then
  Phase 2 exact trains at α=0 for ≥ `det_blend_t_reserve_frac` = 20 % of the budget —
  rung caps are computed against the deadline minus that reserve, and
  `curriculum_phase_budget_frac` is raised to 0.8 for this arm). Arm **CVTS_T** =
  TS_T + this ladder. Rationale: the ladder cost CV_T 30–65 % of its episodes at exact
  prices; on the surrogate it is nearly free, and deterministic dynamics make closure
  patterns repetitive, which is exactly where the surrogate's hot-path labelling is
  densest.
- `det_blend_advance_ev` = 0.7: a rung may leave on its reward plateau only when the
  EMA(0.9) of the batch critic explained variance is ≥ 0.7 ("advance when the critic
  has caught up"); the cap still overrides. Applied to both CV_T and CVTS_T, so the
  ladder becomes learning-driven instead of cap-driven (exp3-cvt: most rungs left on
  the cap). Rung events carry `exit` ∈ {plateau, cap, phase_end, budget} and the EV at
  exit in `phase_timing.json` (`ladder` = TS|T); `[det-blend]` lines keep the
  `phase_timing.py`-parsable format with an ` ev=` suffix.
Wraps (R5 on the new HT_PT_TS_T actors) follow once the actors exist. Process:
`python experiments/process_results.py --namespace exp3b --baseline T`.

**⚠ INCIDENT — first dispatch (2026-09-09 → 09-14) lost.** The complete results tarball
(29 GB compressed, 105 GiB uncompressed — **104 GiB of it surrogate pickles**; the first
two downloads truncated at 3.2 GB) holds all 240 run dirs and **none has a post-hoc
evaluation**: every 2 h interval snapshot of a TS-type run pickled the surrogate label
store (~180 MB at N=150 after a long TS phase) → 3.5 GB per TS run; one snapshot holds a
half-written `travel_surrogate.pkl.tmp`; in almost every run `train()` exited (the
exit-only `phase_timing.json` exists) at a snapshot time between 2 h and 97 h of the
110 h budget, and the five runs that did reach the budget (54–55 snapshots: ana20_T s46,
ana80_T s43, ana80_mk_T s44, ana80_mk_HT_PT_T s44, ana40_mk_T s42) died 1–4 entries into
their post-hoc evaluation — the disk-full / quota signature at both stages. Training
itself was healthy to the end (no NaNs; at ana80 HT_PT_T seed 46: 60k episodes, critic
EV 0.3–0.6 at 97 h). TS_T at N≤40 and every CVTS_T run never started (queued behind the
first wave). **Fixes (commits b645cda, + gzip pickles 2026-09-14):** `_save_snapshot`
writes the pickle only at tagged PT/TS exits and catches `OSError` so a failed snapshot
write is logged and skipped instead of killing the run; `SurrogateTravel.save` now
gzips the pickle (~10× smaller; `load` reads both formats). Footprint per TS run drops
from 3.5 GB to well under 0.1 GB.
**Disk audit of the dead batch (105.0 GiB uncompressed, 27.2 GiB archive):** surrogate
pickles in interval snapshots 98.7 % (+0.4 % half-written `.tmp`), snapshot agent
weights 0.8 % (0.11 / 0.17 / 0.30 / 0.54 MiB per snapshot at N = 20/40/80/150),
everything else (configs, logs, meta, timing, the six scored snapshots) < 0.05 %. By
arm: HT_PT_TS_T 55 %, TS_T 45 %, T + HT_PT_T + CV_T 0.5 %. Pickle per snapshot grows
with the label store: 18 MiB (ana20) → 70 (ana40) → 107–122 (ana80) → 114–158 (ana150).
**Second bomb, defused 2026-09-15:** the post-hoc evaluation wrote the full per-asset
trace (`eval_episodes.csv`: 8 / 16 / 32 / 55 MB per 50 episodes at N = 20/40/80/150) for
EVERY snapshot entry — 100–700 MB per run, ≈ 86 GB for the 240-run batch, landing at
hour 110 of every first-wave run simultaneously. `posthoc_eval(episode_traces='final')`
(default; CLI `--all-traces` restores the old behaviour) now writes the trace only for
the final agent — the only one `process_results.py` reads; interval/tagged entries keep
`eval_summary.csv` + `probe.json`. Projected footprint of a completed exp3b batch with
all three fixes: ≈ 4 GB snapshot weights + ≈ 2 GB gzip pickles + ≈ 7 GB final traces +
small files ≈ **14 GB** (was ≈ 190 GB as dispatched). `results/exp3` (finished v1
batch) occupies 9.1 GB. Note: `run.py` imports `evaluate_checkpoints` lazily at the
END of a run, so uploading the fixed file before a running batch reaches its
post-hoc phase (hour ~110) makes the fix effective for that batch.
**What the dead batch still showed** (paper note
`RL Paper\notes\exp3b-dead-batch-diagnostics-2026-09-14.md`): 158/166 exits within
0.2 h of the run's last snapshot (write-failure signature); PT on the exact env is the
same stage in both HT_PT arms (1.0 h, 0.4–1.1k episodes — the v1 confound is gone); HT
stops on its 1 h no-new-best rule after 1.1–2.4 h; TS runs 4.6–7.8k eps/h vs 0.4–1.8k
for T (7–15×) and exits after 2–4.5 h; the 1e-2 training gap lifted exact throughput
~4× over v1; **the critic-EV gate works** — every recorded CV_T rung exit was a plateau
exit at EV 0.70–0.86, none hit a cap, and the ladder finished in 9–15 h at N = 150
(vs 30–65 % of the budget in v1); batch critic EV at death 0.5–0.9 everywhere except
ana150 HT_PT_TS_T (0.16). No config change for the re-dispatch. **Re-dispatch procedure (Snellius):** check `myquota`; delete or
move `results/exp3b` (the evaluator would resume nothing useful from dead runs);
`find results -path '*/snapshots/*/travel_surrogate.pkl*' -delete` on any leftovers;
extract the new sync bundle; `WALLTIME=120:00:00 bash hpc/submit.sh
hpc/registries/exp3b.json 0-239`. For the download: pack with `--exclude='*.pkl'` (the
surrogate probe JSON is computed in-job; the pickles are only for ad-hoc analysis).

**exp3b-ladder-v2 LANDED 2026-09-28 — half a batch, two more bugs, one protocol finding**
(`results/rl_exp3b.tar.gz`, 3.2 GB, all 240 run dirs; paper note
`RL Paper/notes/exp3b-batch-postmortem-2026-09-28.md`; per-run inventory
`results/_exp3b2_runs.csv`, rung events `_exp3b2_rungs.csv`, curves `_exp3b2_curves.csv`).
- **130 runs finished training** (T, HT_PT_T, CV_T on all eight instances; HT_PT_TS_T on
  ana20/ana20_mk): 54 interval snapshots each, phase_timing.json, final agent saved. **Only
  17 have a final post-hoc evaluation** (ana20/ana20_mk): the in-job pass scored the
  snapshots chronologically and reached the final agent LAST; at N ≥ 40 the 10 h reserve
  ran out after 15–20 snapshots (≈ 40 min per 10-episode snapshot at N = 150). Every
  other artifact of these runs is intact — only the evaluation is missing.
- **110 runs died**, all surrogate arms, two mechanisms, both reproduced locally from
  commit 4b7170f:
  (i) **TS_T and CVTS_T at N ≤ 40 died at t = 0** (config.json only — the dead batch of
  2026-09-14 showed the same signature, misread then as "queued"). Cause: a TS-only arm
  starts with the 2N single-closure seed labels (40 / 80 at N = 20 / 40) < `min_labels`
  = 100, so the surrogate is unfitted at Phase 1, and `SurrogateTravel.__getstate__`
  strips the exact fallback for the spawn workers → `RuntimeError: SurrogateTravel is
  not fitted and has no fallback` in the first batch (reproduced in 60 s). At N ≥ 80 the
  2N ≥ 160 seed labels exceed `min_labels`, the model is fitted before Phase 1, and the
  runs proceeded — which is why only the small instances died.
  (ii) **Every surrogate arm at N ≥ 40 died ~40 h into Phase 2** (TS_T 41.4–41.7 h at
  ana80/ana150, 34.5 h ana150_mk; CVTS_T 41–47 h; HT_PT_TS_T 28–52 h; identical across
  seeds, no phase_timing.json = hard kill). Cause: the exact-env phase kept harvesting
  every exact solve into the label store (PT alone adds 60k–135k distinct patterns per
  hour) and the whole store is pickled into all 16 spawn workers every batch → memory
  grows with the distinct-pattern count until the 28 GiB slot is exhausted (the dead
  batch's 37–39 h TS_T "exits" were the same thing: an ENOMEM OSError at a snapshot
  write, which I filed under the disk quota). ana20 survived because its pattern space
  saturates. ana20 HT_PT_TS_T (finished) confirms the mechanism is size-dependent.
- **Fixes (branch `exp3b-ts-fixes`, tests `tests/test_exp3b_fixes.py`, 11):**
  `PPOConfig.curriculum_ts_warmup_episodes` (default 16) — before Phase 1 an unfitted
  surrogate harvests real-env episodes under the initial policy (no policy update)
  until `min_labels`, then fits; still unfitted → a clear RuntimeError in the parent.
  `PPOConfig.harvest_labels_phase2` (default False) — the label store is frozen at the
  Phase-2 boundary (sink detached, surrogate not shipped to real-env workers); the
  post-hoc surrogate probe measures the TS-exit object. Configs unchanged.
- **Post-hoc evaluation order + deadline** (`evaluate_checkpoints.posthoc_eval`): the
  final agent first, then the tagged PT/TS exits, then interval snapshots coarse-to-fine
  (`_bisection_order`); entries whose projected duration crosses the SLURM job end
  (`SLURM_JOB_END_TIME`, margin 15–20 min) are skipped; `skip_existing` keeps
  already-scored entries (`eval_meta.json` records the seed); the curve is rewritten
  chronologically. `process_results` now prints an `eval_source` column and WARNS when a
  cell's costs are a snapshot stand-in (the old code silently reported the newest scored
  snapshot as the final result — the 110-run "results" table this session first produced
  was exactly that).
- **Protocol finding → decision #14 (validation-based selection).** On the same CRN
  episodes the FINAL policy is 2.5 × worse than the run's best 2 h snapshot in all 17
  evaluated runs (final ≈ 1.04 × the last snapshot; 50-episode and 10-episode means agree
  to 0.4 %). The curves at ana20 dip to a consistent ≈ 38 B basin (ana20_mk ≈ 46 B) between
  hours 10 and 40 — high-activity policies (renov 250/ep, restrict 140/ep, closures 8.3,
  actor entropy 0.34, critic bias −30 %) — and then degrade to 60–150 B by hour 110
  (entropy 0.5–0.67, critic bias −70…−110 %). The v1 48 h finals (T ≈ 43 B at ana20) sat
  in that basin; the 110 h finals are ~2 × worse. The partial N ≥ 40 curves show the same
  turn after 20–30 h. So (a) the reported policy must be chosen by early stopping on
  VALIDATION episodes, never the final agent or the test-best snapshot, and (b) more
  training time hurts under the current PPO settings — a §5 finding, not a footnote.
  Implemented: `trainer.evaluate(eval_seed=...)`; `posthoc_eval(select_on_validation=
  True)` scores every snapshot + the final agent on `eval_seed + 1000` (10 episodes),
  evaluates the argmin on the test seed → `posthoc_eval_selected/` + `selected.json`,
  reserving the time for that evaluation under the deadline; `process_results --policy
  selected` (→ `summary_selected.csv`, `eval_source` = selected). The in-job pass and the
  eval-only entries do this by default (`training.posthoc_select_on_validation`).
- **Follow-up registries** (`configs/gen_exp3b_followup.py`):
  `hpc/registries/exp3b_posthoc.json` — 130 eval-only entries (`posthoc_only`,
  `hpc/run_task.py`), 24 h walltime, re-runs the post-hoc pass from the saved agents and
  snapshots with validation selection (≈ 130 × 24 h × 16 cores ≈ 50k SBU worst case; the
  17 evaluated runs keep their final evaluation);
  `hpc/registries/exp3b_ts_rerun.json` — the 110 dead configs (TS_T, CVTS_T everywhere;
  HT_PT_TS_T at N ≥ 40), 120 h walltime; their run dirs must be removed first
  (`python configs/gen_exp3b_followup.py --rm-script | bash`) because auto-resume finds
  no checkpoint and the stale snapshots would mix into the new curve.
- What the finished half already says (snapshot stand-ins at N ≥ 40, so indicative
  only): the critic-EV ladder behaved (CV_T rungs 1–5 h each, all plateau exits at EV
  0.71–0.85, the α = 0 rung got 95–102 h); HT_PT_T is worse than T on every instance by
  the snapshot stand-ins (+3 … +59 %) and on the evaluated ana20 finals; CV_T is within
  ±5 % of T at N ≥ 40 and worse at N = 20. Nothing is quotable until the eval-only batch
  lands.

**COST-MODEL CHANGE 2026-09-29 (decision #15): per-asset, closure-anchored, floored risk
base — every Exp-3 number so far is superseded.** Trigger: the cost split. Risk was 60–95 % of
the discounted cost for every policy including the perfect-information floor (paper note
`RL Paper/notes/cost-model-risk-rule-2026-09-29.md`; per-run splits `results/_cost_split_by_run.csv`).
Cause, from the floor's traces: a failed asset keeps full capacity and costs only the linear
escalation `10,000 · n_fail · L · dt`, while renovating it closes it to 5 % capacity for ~3 years.
For the network hubs (ana20: assets 0/1/5/7, closure 15–148 B per epoch) one renovation costs
70–840 B and 80 years of escalation ≈ 12 B discounted, so the GA floor, PPO and the wrapper all
abandon them for the whole horizon (98 % of the floor's failed asset-epochs at ana20; hubs = 4/7/
11/15 of the assets at N = 20/40/80/150). Robbert's design intent was the opposite — the
escalation was meant to make abandonment never optimal — and the scalar 10,000 €/m had no recorded
basis (introduced 2026-07-01 with the per-metre cost model, never calibrated; the Exp-0 action plan
already said "re-tune risk_base"). Rule (user choice, floored variant): `r_i = max(risk_base,
R_i / (L_i · dt · K(K+1)/2))`, `R_i = c_ren_i + C_close_i / (mu_h_i · dt)`, `K = 4 y / dt`: four
years of holding asset i failed costs at least one renovation of it (construction + exact
single-closure travel over the expected closure duration). Ordinary assets keep the scalar (their
r* is ≈ 0.3× it); the hubs are lifted 175–7,000× (asset 0: 68 M €/m, first failed epoch 23 B).
Code: `EnvConfig.risk_base_per_asset` + `risk_rate()`; `env.mdp.closure_anchored_risk_base`;
consumers (env cost, ValueDensity heuristic, GA simulator, clairvoyant params) read `risk_rate()`;
`experiments/apply_risk_rule.py --all-exp3` writes `risk_base_per_asset` + `risk_rule` into the
eight `instance_exp3_*.json` (done, 2N TAP solves each; the twins share assets and values);
`configs/gen_exp3_instances.py` prints the reminder. Tests `tests/test_risk_rule.py` (5).
Consequences: the running `exp3b_ts_rerun` batch and the `exp3b_posthoc` evaluation score the OLD
cost model (cancel the rerun; the post-hoc pass can finish for the record); `exp_clairvoyant`
floors, exp3 v1 and exp3b must be redone on the re-costed instances; expected split after the
change: travel ≫ maintenance > risk (hubs renovated at 15–148 B per closure epoch). A terminal
condition cost for the horizon end is still open (70 % of the ana150 floor's risk sat in the tail).

**INSTANCE CHANGE 2026-09-29 (decision #16): candidate set = interior freeway arteries;
traffic cost factor 10.** Follow-up of #15 (paper note `RL Paper/notes/cost-model-risk-rule-
2026-09-29.md` §7–9, figures `notes/figures/hub_filter/`). With the per-asset risk rule the
floor renovated the hubs, and the objective became 95 % hub closure travel (1,686 B per episode
at ana20, one link at 148 B per epoch). Diagnosis: the 14 freeway-class hubs are exactly the
bridges of the through-road graph (all links minus centroid connectors) — the stubs by which
the freeway leaves the study area; closing one to 5 % capacity forces the gateway flow through
a 20× overloaded link (BPR power 4 → 148 B per epoch; 237 M at 25 % capacity, 14 M at 50 %).
Filtering them by cost (q = closure travel per renovation / c_ren > 5) and by structure give
the same set (structural rule: 14/14, no false positives among 163 freeway-class assets; the
simpler "freeway dead-end" rule has 6 false positives; zone-disconnection catches nothing).
Ranking by V²/(C·closure) instead selects the links nobody would notice closing (0 of the
current top-20 kept, 15/20 with zero closure cost) — rejected. `configs/gen_exp3_instances.py`:
candidates = top speed class among candidate links (4842 ft/min, 55 mph) minus
`_through_bridges` (Tarjan), ranked by V²/C as before: 149 arteries (+ 1 arterial-class asset
for N = 150); selections keep 16/32/66/123 of the previous ones; max single-closure cost 5.2 M
per epoch (was 148 B). With interior arteries only, one renovation's closure travel is 0.1–0.8 ×
its construction cost at factor 1, so maintenance would dominate (first-order 83–90 %).
`traffic_cost_factor` 1 → 10 (user: the traffic weight is the knob): the TAP assigns ONE modelled
peak hour (105k trips/h) and the cost counts it once per day (× dt × 365), while a day carries
about ten peak-hour equivalents (AADT ≈ 10 × peak hour) — a daily expansion factor, not a fudge.
First-order travel share at factor 10: 67 / 66 / 59 / 53 % (N = 20/40/80/150); the risk rule
re-applied lifts 3–12 assets per instance by at most 2.6× (no extreme ratios left). All eight
`instance_exp3_*.json` regenerated (asset sets changed; the mk twins share them). Every Exp-3
result before this commit is superseded (already true since #15). Check on ana20 (clairvoyant
GA, 15 min per episode): see the paper note §9.

**exp4-arteries — READY TO DISPATCH (2026-09-29): the Exp-3 programme on the #15/#16
instances.** `configs/gen_exp4_arteries.py` (refuses instances without the per-asset risk rule
or the artery candidate set) → `hpc/registries/exp4_arteries_ladder.json` (240: T / HT_PT_T /
HT_PT_TS_T / TS_T / CV_T / CVTS_T × 8 × 5 seeds, protocol v2, 110 h budget in 120 h walltime,
validation-selected reported policy, ≈ 461k SBU) and `exp4_arteries_clairvoyant.json` (16:
PLBE-GA 0–7, DP/BCD 8–15, 27 h per episode, ≈ 31k SBU). Results namespaces
`results/exp4_arteries/` and `results/exp4_arteries_clairvoyant/` — nothing shares a directory
with the superseded exp3 / exp3b / exp_clairvoyant runs. Canary: eight configs build (null TAP)
with the new instances (tcf 10, max risk lift 2.6×, TS warm-up 16, Phase-2 harvest off,
selection on); `run_task.py --dry-run` resolves both registry ends. Dispatch:
`WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp4_arteries_clairvoyant.json 0-15` and
`... exp4_arteries_ladder.json 0-239` after extracting `exp4-arteries_sync.tar.gz`; cancel the
obsolete `rl_exp3b_ts_rerun` array first. Process with `process_results.py --namespace
exp4_arteries --baseline T --policy selected` (and `--policy final` for the selection story).
The R5 rollout wrapper on the best actors follows once the ladder lands (needs the actors).
Budget note: the exp3b curves peaked at 10–40 h; with validation selection the extra hours only
add candidates, so `--budget-hours 48` would cut the ladder to ≈ 200k SBU at little expected
loss — Robbert's call at dispatch (decision #12 says 110 h).

**exp4-arteries first download (2026-10-07) and exp4-collapse — READY TO DISPATCH.** The
download was a mid-flight snapshot (wave-1 training done, post-hoc pass not yet). Floors are
complete on all 8 instances (DP 2.3–6.1 B, GA +3–32 %; travel > maintenance > risk everywhere).
PPO at N = 20 reaches 1.35× the DP floor with no late collapse; at N ≥ 40 every policy except
the floors sits at 40–100× the floor with ~97 % risk (best point 47 B at 52 h, then 330 B).
Cause: **pairs of candidate assets whose joint renovation splits the zone set** — ana40 pair
(26, 33) costs 82.7 B/epoch against 0.02 B for each alone; 1 / 3 / 4 / 13 such pairs at
N = 20 / 40 / 80 / 150 (`env/zone_pairs.py`: strong connectivity over the zones with both
assets' directed edges removed; the TAP pair scan agrees exactly). Decision #16 removed single
bridges only. Random exploration hits a pair, every asset-action of the epoch gets the same
huge negative advantage (factorised policy, joint return), the policy stops renovating, assets
fail, the escalating risk takes over. Write-up: `RL Paper/notes/exp4-arteries-wave1-2026-10-07.md`.
Robbert lets exp4-arteries finish (a negative result at N ≥ 40 is a result) and runs four
diagnostic arms, each = the exp4 `T` arm + ONE change (`configs/gen_exp4_collapse.py` →
`hpc/registries/exp4_collapse.json`, 30 = 5 arms × {ana40, ana40_mk, ana20} × 2 seeds (42, 43), 110 h in
120 h, validation selection, ≈ 58k SBU; control = the exp4_arteries `T` runs via
`process_results.py --baseline T --baseline-from exp4_arteries`):
- **MASK** `agent.extra.ppo_kwargs.pair_mask` — the pair rule in the feasible set (closure =
  renovation; partner under renovation blocks action 2; same-epoch co-starts resolved by
  sequential masking of the pair members, the final mask is stored so `update_ppo` scores the
  exact sampling distribution). Diagnostic only: if MASK alone fixes N = 40, cause 1 is confirmed.
- **AR** `agent.extra.actor_arch='ar'` — autoregressive per-asset actor (`agents/fn/policy.py
  ARPolicyNetwork`): assets decided in a fixed order with the committed prefix as input; order =
  pair involvement desc, then standalone closure cost (`ar_order.json`, persisted in `ppo_norm.pt`).
- **POPART** `ppo_kwargs.value_norm='popart'` (`popart_beta` 0.05 per update) — critic head
  rescaled when the return statistics move (raw predictions preserved).
- **SYMLOG** `training.reward_transform='symlog'` — training reward −symlog(cost / mean c_ren);
  evaluation, selection and all logged costs stay in euros (critic probes are in transformed units).
- **GOEX** `training.goexplore=true` (2026-10-13, `training/goexplore.py`) — surprise-prioritised
  Go-Explore restarts: every training transition is scored log(1 + |TD error| / return std) and
  archived with probability min(1, score); 20 % of episodes restart from an archived state (rank
  priority blended with a 10 % staleness share) with a first action that starts NOT MORE and AT
  LEAST ONE FEWER renovation than the archived one (one forced if it started none; Robbert's note:
  this filter does not generalise to states where assets were neglected); entries are re-scored on
  revisit; `gox_restarts / gox_archive / gox_prio_mean / gox_age_mean / gox_age_sampled` logged.
  The one arm that knows nothing about pairs, masks or cost scale: the agent revisits its disasters
  and has to find the rule itself. Closest literature: Go-Explore, prioritised sweeping/replay,
  Prioritised Level Replay, action elimination.
- **ANCHOR** `training.anchor=true` (2026-10-15, Wouter's option 4) — KL penalty towards the frozen
  best-so-far actor: in-loop validation at the snapshot cadence (10 CRN episodes on eval_seed + 1000, at
  the training TAP tolerance) picks the anchor (refreshed on a ≥ 1 % gain; the first validation waits
  one cadence so the random initial policy is never the anchor); `update_ppo` adds
  β·KL(π_anchor ‖ π_θ) summed over assets with β adapted to 0.02 nats per asset (PPO-penalty rule,
  β₀ 0.5, bounds [1e-3, 1e3]); `anchor_select='train_ema'` is the evaluation-free alternative.
  Logged: `anchor_kl`, `anchor_beta`, `anchor_age_h`, `anchor_val_M`, `val_mean_M`, `anchor_refreshes`.
  A drift suppressor, not a cause fix: MASK = the rule given, GOEX = the rule found, ANCHOR = the drift
  suppressed. Add-on registry `hpc/registries/exp4_collapse_anchor.json` (6 runs, ≈ 12k SBU, same
  results namespace): `python configs/gen_exp4_collapse.py --arms ANCHOR --registry-name
  exp4_collapse_anchor.json`; dispatch `WALLTIME=120:00:00 bash hpc/submit.sh
  hpc/registries/exp4_collapse_anchor.json 0-5`. Tests: `tests/test_anchor.py`.
Batch = 30 runs (5 arms × 3 instances × 2 seeds, ≈ 58k SBU; `--seeds 5` for paper tables) + the 6 ANCHOR
runs; dispatch `0-29` (dispatched 2026-10-13) and `exp4_collapse_anchor.json 0-5`.
Seed policy for troubleshooting batches (2026-10-13, from the exp4 five-seed cells): no seed subset of any
size misclassifies a cell as fixed (< 3× floor) vs collapsed (> 5×), so one seed answers the diagnostic
question; a second seed catches the single lucky seed near the threshold (HT_PT_T at ana40 spanned 4.5–50×);
rankings among working arms (±4 % at N = 20, per-seed CV 3 %) are not resolved even by five seeds.
Every arm (and every future run) logs **`pair_hits`** — epochs per episode with a zone-splitting
pair closed at once — in `training_log.csv`, `eval_summary.csv` (+ `mean_pair_hits` in
`eval_curve.csv`) and the `process_results` table (recounted from the trace for older runs).
Also fixed: `process_results --policy selected` was a no-op (the flag was never forwarded).
Default arms are bit-identical to b1b4dc1 (checked on a seeded sf20 episode + update).
Tests: `tests/test_exp4_collapse.py`, `tests/test_goexplore.py`. Dispatch: `WALLTIME=120:00:00 bash hpc/submit.sh
hpc/registries/exp4_collapse.json 0-29` after extracting `exp4-collapse_sync.tar.gz`.

**exp4-collapse results (download 2026-10-18; write-up `RL Paper/notes/exp4-collapse-results-2026-10-18.md`).**
30 runs complete (ANCHOR not in this archive). Validation-selected policy, seed mean of 2, × DP floor
(ana20 4.09 B, ana40 4.26 B, ana40_mk 5.70 B); control = exp4_arteries `T` (5 seeds):
- ana20: T 1.41× | **MASK 1.27×** | AR 1.42× | POPART 1.45× | GOEX 1.47× | SYMLOG 1.64× (+16 % vs T).
- ana40: T 43× (final) | **SYMLOG 2.33× (2.29–2.37)** | MASK 3.2× (2.4–4.0) | AR 10.4× (s42; s43 pending) |
  POPART 7.3× (s42; s43 pending) | GOEX both pending (best scored snapshots 8–10×).
- ana40_mk: T 52× (final) | **SYMLOG 2.87× (2.77–2.98)** | MASK 3.5× (3.0–3.9) | POPART 9.1× (s43; s42
  pending) | AR both pending (5.9–6.8×) | GOEX both pending (5.3–10×).
Classification (seed policy above): **SYMLOG fixed** at both N = 40 instances without instance knowledge
(selected policies close no pair: eval pair hits 0.00–0.08; cost split travel ≈ maintenance ≈ 0.45–0.50,
risk 0.04–0.05); **MASK fixed** by construction (confirms the pairs as trigger) but its ana40 validation
curves still swing 16–220 B for 46 h and its selected policies keep 0.16–0.51 risk — the pairs are the
largest, not the only, heavy-tail event; **AR, POPART, GOEX not fixed** (no scored snapshot below 5.9×;
training entropy stuck at 13.7–14.1 nats over 40 assets = 0.34 nats/asset for 110 h, the same plateau as
every exp4 T/HT_PT_T run at N = 40; SYMLOG falls to 4–6, MASK to 7–9). Mechanism: a reward-scale /
heavy-tail problem — the Welford σ is set by the 80 B pair epochs, normal epochs get ≈ 0 advantage, the
only signal is "renovating → disaster"; symlog maps the pair epoch to ≈ 7–8 and a normal epoch to ≈ 1–2,
the normal-regime gradient survives, the agent learns to avoid pairs itself (training pair hits 13–17 →
0.2–0.4 per episode in the first quarter). GOEX ran as designed (20 % restarts, archive 512, priorities
2.9 → 0.75) and is the worst arm: restarts in catastrophic states make the batch returns heavier-tailed.
AR's initial policy equals the factorised one (checked: 9.5 vs 10.0 renovation starts at t = 0) but its
early pair hits are 2–3× the others'. Speed: SYMLOG/MASK 1900–2500 ep/h at N = 40 vs 1000–1300 for the
rest (fewer closures → faster TAP). **9 runs (AR/GOEX/POPART at N = 40) have no `selected.json`**: the
in-job post-hoc pass projected snapshot durations from the slowest per-episode time seen so far, a
collapsed snapshot is slower than anything before it, and the walltime killed the pass mid-snapshot
before the selection step. Fixed 2026-10-18 (`experiments/evaluate_checkpoints.py`): projection ×
`_PROJ_SAFETY` 1.5; a **provisional `selected.json`** after every scored validation entry
(`process_results` falls back to the final policy labelled `posthoc(selection pending)`); eval-only
registry `python configs/gen_exp4_collapse.py --posthoc` → `WALLTIME=24:00:00 bash hpc/submit.sh
hpc/registries/exp4_collapse_posthoc.json 0-8` (scored snapshots kept; does not change the
classification). Tests: `test_posthoc_provisional_selection_survives_kill`, generator test extended.
Proposal (Robbert's call): symlog in the base protocol for N ≥ 40 and the exp4 ladder arms rerun on it at
ana40/ana40_mk (2 seeds); a symlog scale sweep k ∈ {1, 10, 100} × mean c_ren on ana20 + ana40 (12 runs)
to recover the +16 % at N = 20; MDP options A/B for the pairs lose urgency; add DreamerV3 (symlog) and
PopArt to the literature. Residual gap 2.3–3.0× at N = 40 vs 1.27–1.47× at N = 20 = the scaling problem
for the curriculum/surrogate arms on a symlog base.

**Barcelona instance family (2026-10-19, Robbert's choice after the network brainstorm; commit 3af1141).**
Why: the exp4 catastrophe is a cut artefact of Anaheim's sparse skeleton (through-nodes of degree
2-4, 10 of 38 zones on a single connector, 25 of 568 interior links cut the zone set alone; average
v/c 0.30). Barcelona (TNTP, 110 zones / 1020 nodes / 2522 links / 184,680 trips/h) is a grid with
ring roads and radial spines: degree-4 through-nodes dominate, 61 zones attach by 3+ connectors,
7 of 1509 interior links are zone cuts; congested spines (v/c up to 1.9) over a light grid (+10 %
total travel time over free flow). Verified before the choice (standalone solver): 40 single
closures cost 0.07-2.8 % of total travel time (7x spread), 40 pair closures have synergy 0.8-1.13.
Winnipeg (more congested, +15 %, degree-3, 57 single-connector zones, 41 % uncongestible links) was
the runner-up; Sioux Falls/Eastern Massachusetts/Chicago Sketch/Berlin subareas rejected (size,
load or no hierarchy). No node coordinates exist for Barcelona anywhere public (repository issue
#49 open since 2022): figures use a lattice-anchored approximate georeference
(`RL Paper/notes/figures/Barcelona_georef_approx.png`) or schematics.
Code: `env/network.py load_barcelona` — the TNTP file stores capacity 1 and b = beta / c^p with a
PER-LINK exponent p (4.1-16.8; 140 links at 16.8 behave like a hard capacity wall); the loader
recovers c = (0.15 / b)^(1/p) and sets `bpr_nu` to the (E,) exponent array, so eta_ren / eta_load on
the capacity equal b * eta^-p on the coefficient; the 565 connector edges (b = 0) get capacity 1e9.
`env/tap.py`: per-edge exponent in the compiled line search (scalar networks broadcast, Anaheim
flows unchanged). `load_network()` dispatch used by configs / instance_audit / process_results /
link_synergy. TAP cost on the laptop: 1.6 s per solve at gap 1e-2, 4 s at 1e-3 (Anaheim 0.1 s);
audit C7: 0.5-0.9 s per step warm-started, 1.7-2.8 min per 200-epoch episode single-threaded.
Instances `configs/gen_bcn_instances.py` -> `instances/instance_bcn{20,40,80}[_mk].json` (exp3
recipe for everything but the assets; lengths lognormal because the file has none). Asset
selection = greedy demand-weighted ROUTE COVERAGE with diminishing returns over the equilibrium
routes (value of a link = sum over OD routes through it of demand / (1 + assets already on the
route)), constraints: congestible chain-merged through-links only, no through-graph bridge, no
shared node with a selected asset (no trains along one street; 1050 picks rejected), no zone-cut
pair (19 rejected), and a HUB SCREEN by closure TAP (q = closure travel over one renovation / c_ren
<= 5; 45 rejections = 3 links around node 1009 whose closure costs 54-327 M EUR per epoch, up to
163x the median — a practical cut the zone-component check cannot see). Result: nested 80 assets,
route demand covered 58 / 74 / 86 % at N = 20 / 40 / 80, q max 2.6, median 0.34.
Audit (`results/_instance_audit_bcn/`, 37 min, `--episodes 2`, no clairvoyant yet): all six
instances WARN, never FAIL. PASS: C1 cuts (none, singles or pairs), C2 parameters (concurrency
3.6-3.9), C3 hub criterion (max q 2.1), C4 risk rule reproduced and abandonment never pays
(ratio 1.15-1.16; no asset lifted above the 10 k floor), C5 risk share 0-6 %, no travel spikes,
do-nothing / reactive 75-109x, tail risk 0-5 %, C7 TAP time. WARN: **C3 first-order travel share
0.29-0.33 and C5 reactive split travel 0.30-0.36 / maintenance 0.60-0.68 / risk 0-0.06** — below the
decision #15 target travel > maintenance > risk (Anaheim: 53-67 %). Barcelona's published demand
is light for the city (median v/c 0.15), so a closure costs less relative to construction.
Remedy options for Robbert: scale the OD matrix (physical: the file's peak hour is light; needs a
`demand_scale` instance key) or raise `traffic_cost_factor` beyond 10 (a fudge); sensitivity of the
C3 share to the demand scale (bcn40, 80 closure solves per point): x1.00 share 0.32, closure max/median 6.8x, q max 2.1, network travel time +10 % over free flow, 1.4 s per solve; x1.25: 0.42, 8.1x, 3.7, +19 %, 3.1 s; x1.50: 0.54, 13.3x, 7.2 (a hub reappears: the selection must be regenerated under the screen), +34 %, 5.1 s; x2.00: 0.75, 32x, 23.4, +90 %, 7.6 s. Proposal: `demand_scale` 1.3 (travel ~ maintenance, no new hubs, TAP ~2x) with regeneration under the hub screen — Robbert's call; heavier scaling buys travel share with catastrophe risk and TAP time.
**Maintenance cost scale 0.37 (2026-10-20, Robbert: 'smallest change s.t. travel > maintenance > risk',
instead of a demand scale).** `MAINT_COST_SCALE` in `configs/gen_bcn_instances.py`: c_ren / c_rep = 0.37 x
50 k / 25 k EUR per metre. From the scale-1 audit (linear: the reactive heuristic is threshold-based and the
risk base stays on its 10 k floor) the binding case was bcn80 first-order (scale < 0.409); 0.37 keeps 10 %
margin there, one factor for the ladder. Assets, lengths and d_init identical (hub screen stays on the
unscaled reference cost). Re-audit (`results/_instance_audit_bcn/`; scale-1 audit kept in
`_instance_audit_bcn_scale1/`): first-order travel share 0.58 / 0.56 / 0.53 at N = 20 / 40 / 80; reactive
split travel / maintenance / risk 0.56-0.60 / 0.39-0.44 / 0.00-0.01 (gamma), 0.50-0.55 / 0.36-0.40 / 0.10-0.11
(markov). Everything PASS except C3 hub criterion WARN (max q 5.7 vs 5): q divides closure travel by
construction, so cutting construction to 0.37 lifts every q by 2.7x; the hub signature (worst / median
closure 7x) is unchanged. Proposal (not applied): express C3's hub check as worst / median closure.

**exp5 — PPO ablation ladder with symlog on the Barcelona markov instances (2026-10-20/21, DISPATCHED
2026-10-21 on 'algb').** Robbert: markov twins only for now. `configs/gen_exp5.py` -> 90 ladder configs
(`hpc/registries/exp5_ladder.json`: T, HT_PT_T, HT_PT_TS_T, TS_T, CV_T, CVTS_T = the exp4_arteries arms,
protocol v2, + `training.reward_transform = 'symlog'`, x bcn20_mk / bcn40_mk / bcn80_mk x seeds 42-46;
110 h in 120 h; validation selection; ~173k SBU) and 6 floor configs (`hpc/registries/exp5_clairvoyant.json`:
GA 0-2, DP/BCD 3-5, 27 h per episode, ~12k SBU). The ladder registry is SEED-MAJOR: 0-35 = seeds 42-43
(a classification-grade 2-seed pilot), 36-89 = seeds 44-46. Both rollout paths (agent and heuristic-driven
PT) and the curriculum plateau signals read the symlog reward. Smoke (bcn20_mk, real TAP, 4-minute budgets,
2 workers): all six arms train, run the in-job post-hoc pass and write `selected.json`; GA and DP floors
write their online traces. Timing notes from the smoke: the HT_PT arms evaluate the tuned heuristic on the
exact env (n_eval_episodes = 50) before PT starts — ~2.5 min per episode on Barcelona with FW, evaluated
SEQUENTIALLY (not on the 16 workers; Algorithm B cuts this);
the floors add ~8-10 min of exact evaluation per episode on top of the search budget (4 waves x (27 h +
10 min) fits 120 h). Dispatch:
`WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp5_clairvoyant.json 0-5`,
`WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp5_ladder.json 0-35` (pilot), then `36-89`.
Process: `python experiments/process_results.py --namespace exp5 --baseline T --policy selected`
(+ `--namespace exp5_clairvoyant`). Bundle `exp5-bcn-symlog_sync.tar.gz` (superseded by `exp5+syn3-algb_sync.tar.gz`, below).

**Algorithm B TAP backend (2026-10-21, `env/tap_algb.py`, `make_tap(..., backend='algb')`).** Why: on Barcelona the
Frank-Wolfe FastTAP costs 0.5-0.9 s per env step, the throughput risk of the Barcelona family. Two causes measured:
the compiled Dijkstra scans all nodes (O(N^2): 73 ms per all-or-nothing pass on Barcelona vs 8.6 ms with a heap) and
FW converges sublinearly (its previous-flow warm start saves ~1.5x at gap 1e-3). Algorithm B (Dial 2006; Nie 2010
notation) keeps per-origin acyclic bushes and origin flows across solves: bush update (drop unused off-min-tree
links, add shortcuts against longest-path labels), Newton flow shifts between the max- and min-cost segments per
node in reverse topological order, heap Dijkstra for the relative gap (same definition as FastTAP), TNTP first-thru
rule, per-edge BPR exponent. Verified (`tests/test_tap_algb.py`, 6): same equilibrium as FW on Sioux Falls and
Barcelona (Beckmann objective no worse than FW at 1e-4; TTT within 1e-3), per-origin flow conservation, warm solve
= cold solve (Beckmann within 1e-6), bushes stay acyclic, env step on sf20 matches the fast backend. Speed test
(`experiments/benchmark_tap_algb.py`, bcn80 assets, 100 consecutive solves with 1-4 closures at 5 % capacity,
laptop; mean ms per solve):

| gap | sequence | FW (today) | FW + heap Dijkstra | AlgB warm | AlgB cold |
|---|---|---|---|---|---|
| 1e-2 | walk (one closure changes per step) | 576 | 83 | **57** | 126 |
| 1e-2 | independent random sets | 647 | 103 | **96** | 131 |
| 1e-3 | walk | 2851 | 422 | **107** | 280 |
| 1e-3 | independent | 2978 | 451 | **186** | 277 |

Algorithm B is 10x (training gap) and 27x (evaluation gap) faster than today's solver along an episode-like walk,
1.5-4x faster than FW with the heap fix; TTT errors against a gap-1e-6 reference are within the tolerance for all
solvers (AlgB mean 2.7e-3 at 1e-2, 4.8e-4 at 1e-3). A convergence check (110 heap Dijkstras) costs 9.1 ms, about a
third of an AlgB solve at 1e-2, so TAPAS (not built) could save little at these gaps. Not yet the default:
switching exp5's `tap_backend` to 'algb' (and the floors) before dispatch is Robbert's call; within training each
episode's env and TAP are rebuilt in a fresh worker, so the bushes warm-start only within an episode.
**Switched 2026-10-21 (Robbert): exp5 (all 96 configs, `configs/gen_exp5.py TAP_BACKEND`) and the synthesis
paper's syn3 (all 113 configs; `configs/gen_synthesis_batch3.py TAP_BACKEND`, uncommitted synthesis work) run
on 'algb'.** Regenerated configs differ from the 'fast' ones only in `tap_backend`; registries unchanged. Every
caller reaches the solver via `make_tap` + `set_rel_gap` (GA search tolerance, PPO train/eval tolerance switch,
audit); only `experiments/so_bound.py` (offline SO floors) imports a FastTAP kernel directly. AlgBTAP pickles
for the spawn workers (2.6 MB on Barcelona) and re-solves an unchanged network in 2-12 ms. Unlike FastTAP it has
no memo cache, so a repeated closure state is re-solved from the warm start (within tolerance, not bit-identical).
exp5 and syn3 ship as ONE bundle (`hpc/make_sync.py --untracked --extra results/syn3_so`: tracked code at the
branch head + the synthesis paper's uncommitted / untracked files + the SO floors syn3 reads).

**exp5 status (2026-10-22).** Dispatched 2026-10-21 on 'algb' (commit 16fffb5 + the uncommitted set in the
`exp5+syn3-algb_sync.tar.gz` manifest). Paper consequences live in RL Paper `PAPER_PLAN.md` decisions #22-#25:
Barcelona is the paper's main case, Anaheim and Sioux Falls are not reported, T&M at EJOR.

**exp5-heuristics (2026-10-21, READY, not dispatched; RL Paper decision #23).** The paper's baseline is the
per-instance best tuned heuristic next to the perfect-information floor. `configs/gen_exp5_heuristics.py` ->
24 configs (`hpc/registries/exp5_heuristics.json`): 8 heuristics (reactive, paced, reactiveperasset, leadtime,
netconcurrency, holding, valuedensity, worstfirst; default search spaces in `experiments/configs.py`) x
bcn20/40/80_mk, network and TAP as exp5 ('algb'). Optuna TPE + Wilcoxon pruner on 30 CRN tuning episodes at
gap 1e-2, 24 h budget, 4 h early stop, 1 worker; then in-job 10 VALIDATION episodes (eval_seed + 1000, new
`training.validation_eval_episodes` -> `OptunaHeuristicTrainer.evaluate_validation`, `<run>/validation/`) and
50 TEST episodes (eval_seed 42 = the exp5 CRN episodes), both strict. Selection:
`python experiments/select_best_heuristic.py --namespace exp5_heuristics` -> `best_heuristic.json` +
`heuristics_summary.csv` (chosen on validation, reported on test). Smoke: bcn20 ~8 s / bcn80 ~15 s per tuning
episode, ~20 s per strict evaluation episode. Dispatch (DELTA bundle `exp5-heuristics_sync.tar.gz`):
`WALLTIME=36:00:00 bash hpc/submit.sh hpc/registries/exp5_heuristics.json 0-23` (~10k SBU).

**PT stop-rule fix (2026-10-22, RL Paper decision #24).** `ppo_trainer.py` read the PT plateau signal as
`stats['bc_loss']`, but `update_bc` returns `l_bc`: the signal was always None and PT always ended exactly
`phase_loss_plateau_seconds` (1 h) after it started, in every HT_PT run so far. Fixed (reads `l_bc`; test in
`tests/test_exp3_suite.py` now uses the real key and checks the best loss is read). DELTA bundle
`exp5-ptfix_sync.tar.gz`. Rerun later: the exp5 seed-42/43 HT_PT_T / HT_PT_TS_T runs (registry
`hpc/registries/exp5_pt_rerun.json` = exp5_ladder indices 1, 2, 7, 8, 13, 14, 19, 20, 25, 26, 31, 32; move the
old run dirs to `results/exp5_pt1h/` first) plus any seed-44-46 PT-arm task that started before the bundle was
extracted.

**exp5-bcn80diag (RL Paper decision #26), landed 2026-11-02** (`results/rl_exp5bcn80diag.tar.gz` ->
`results/exp5_bcn80diag/`, `process_results.py --namespace exp5_bcn80diag --baseline T --baseline-from exp5
--policy selected`; RL Paper note `notes/exp5-bcn80diag-results-2026-11-02.md`). 7/10 complete. Selected test means
vs pilot T 42.7 B: DECOMP_T 4.77 B, PERASSET_T 2.57 B (risk 6-9 %); RAW_T 51.0, SYMN_T 19.0, RISKX_T 36.3 B (one seed
final-agent fallback). Per-asset structure fixes bcn80, reward-scale changes do not. Open on Snellius:
RAW_T/SYMN_T s43 still running (dispatched later), and each run dir holds two interleaved snapshot series (two
writers): dedupe before the post-hoc pass. RISKX_T s43 needs an eval-only selection pass (stopped at 49/54).

**exp5-perasset (RL Paper decision #27, 2026-11-03, READY, not dispatched).** `configs/gen_exp5_perasset.py` -> 16
configs (`hpc/registries/exp5_perasset.json`, namespace exp5_perasset): PADC_T (per_asset actor + critic_mode
'asset', linear reward), PERASSET_T, DECOMP_T x bcn20/40/80_mk x seeds 42-43, minus DECOMP_T at bcn80 (in
exp5_bcn80diag). New trainer keys `snapshot_dense_interval_seconds` / `snapshot_dense_until_seconds`
(`training/ppo_trainer.snapshot_interval`, default off): here 30 min until 12 h, then 3 h (~56 snapshots, the
post-hoc pass fits the 10 h reserve as before). Tests `tests/test_exp5_perasset.py` (6); smoke on real bcn20_mk
with post-hoc selection OK. DELTA bundle `exp5-perasset_sync.tar.gz` (21 files; ppo_trainer.py / configs.py
checked identical to the 2026-10-27 full-tree bundle before the change). Dispatch:
`WALLTIME=120:00:00 bash hpc/submit.sh hpc/registries/exp5_perasset.json 0-15` (~31k SBU). Process:
`python experiments/process_results.py --namespace exp5_perasset --baseline T --baseline-from exp5 --policy selected`.

**exp5-perasset block 2 (RL Paper decision #28, 2026-11-03, READY, not dispatched).** Appended to
`hpc/registries/exp5_perasset.json` as indices 16-32 (block 1 = 0-15 unchanged): PADC_OH_T (per-asset actor
identity = one-hot index, `agent.extra.actor_asset_id='onehot'`), PADC_SE_T (`'static'`: c_ren, length, 1/mu_h,
risk rate, single-closure travel cost (`EnvConfig.single_closure_cost`, from the instance risk_rule) + learned
8-dim embedding), PADC_CO_T (`actor_arch='per_asset_coord'`: proposal + keep/defer gate per capacity-reducing
proposal; stored action = code a0 + 4*keep, env runs `agent.executed_action(code)`; asset critic only),
PADC_TS_T (exp5 TS_T base + PADC) x bcn40/80_mk x seeds 42-43, plus RISKX10_T (bcn80_mk s42,
`training.risk_shaping_scale=10`). Tests `tests/test_exp5_perasset2.py` (12). Floors landed the same day:
`results/exp5_clairvoyant/summary.csv` (DP/BCD 1.244 / 1.422 / 1.740 B discounted; the floors'
eval_episodes.csv is undiscounted). Dispatch: `... exp5_perasset.json 16-32` (~33k SBU) after extracting the
rebuilt `exp5-perasset_sync.tar.gz` (42 files; replaces the 00:35 build, blocks 1+2). 104 PPO regression tests
pass; 10-min smokes of PADC_TS/CO/SE on real bcn20_mk run end to end.

**exp5-perasset block 3 (RL Paper decision #29, 2026-11-03, READY).** Indices 33-40 of
`hpc/registries/exp5_perasset.json`: PERASSET_RAW_T (per-asset actor, joint critic, linear reward: isolates the
critic in PADC_T vs PERASSET_RAW_T) and T_WIDE (flat actor 256x256, `agent.extra.actor_hidden_dims`, critic
64x64: capacity control) x bcn40/80_mk x seeds 42-43, 8 runs, ~15k SBU. Bundle `exp5-perasset+controls_sync.tar.gz`
(50 files = blocks 1-3, supersedes the `exp5-perasset_sync.tar.gz` builds). Dispatch: `... exp5_perasset.json 33-40`.

**Sioux Falls TNTP + Barcelona Gamma batches (RL Paper #30-#33, 2026-11-11/12; `sfg` and `bcnmixed20g` DISPATCHED
2026-11-12 by Robbert).** Notes: `RL Paper/notes/sf-tntp-instances-2026-11-11.md` (§8 = safeguard + `sfg`) and
`RL Paper/notes/bcn-gamma-safereactive-2026-11-12.md` (§2 floors, §3 `bcnmixed20g`). Code COMMITTED 2026-11-12 as 2b64be7 on
`exp0-sf20-infra` (the runs were launched from bundles built at cf0b486-dirty = 2b64be7 plus the synthesis
session's uncommitted hunks of `experiments/configs.py` / `env/mdp.py`, which Snellius has had since 2026-11-03):
- `env/network.py`: real TNTP Sioux Falls loader, key `sioux_falls_tntp`, with `env/data/SiouxFalls_{net,trips,node}.tntp`
  (the old `sioux_falls` loader is synthetic data).
- `agents/heuristics.py`: `ZoneCutGuard` drops a renovation start whose closure together with the closed set (h > 0)
  splits the zone set; one epoch's starts are admitted most-degraded first; repairs and restrictions pass. Every
  `HeuristicAgent` subclass's `act` is wrapped via `__init_subclass__`; switched on by instance key
  `heuristic_safeguard: "zone_cut"` (copied onto the network). `experiments/configs.py`: `_build_agent` wraps
  `_build_agent_unguarded`, so tuning, validation/test, the PPO imitation teacher, HT factories and floor warm starts
  all carry the guard; PPO and the DP floor are not guarded.
- `agents/ppo.py` + `training/ppo_trainer.py`: every PPO run ends with `<run>/resume/{agent/ (incl. ppo_optim.pt),
  resume_state.json}`. The continuation switch that loads it is NOT built: build and test it before extending any
  44 h run.
- Tests: `tests/test_zone_guard.py` (8), `tests/test_ppo_resume_point.py` (3). Ran 2026-11-12 11:13-15:39 (after the
  last code edit, 11:12): `PYTHONPATH=. python -P -m pytest -q tests/test_exp5_perasset.py tests/test_exp5_perasset2.py
  tests/test_exp5_bcn80diag.py tests/test_anchor.py tests/test_exp3b_fixes.py tests/test_goexplore.py
  tests/test_split_snapshot_series.py tests/test_zone_guard.py tests/test_ppo_resume_point.py` -> 74 passed. The full
  suite was not run.

Landed 2026-11-14, processed 2026-11-15 (RL Paper `notes/sfg-bcnmixed20g-results-2026-11-15.md`): `select_best_heuristic.py` + `process_results.py --baseline T --policy selected` on both namespaces. Fix (uncommitted): `experiments/select_best_heuristic.py` skips runs without `heuristic_type` (PPO / floor runs in mixed namespaces previously blocked every selection).

**PADC fixes for SF (`sfg_padcfix`, 2026-11-15, DISPATCHED 2026-11-17: jobs 29367219 [0-15], 29367246 [16-19]).** Diagnosis + pilots: RL Paper
`notes/padc-sf-diagnosis-2026-11-15.md` (§6 = pilots). On SF20g/SF38g every PADC arm leaves failed assets waiting
(4-13 epochs) and unguarded PPO opens zone cuts (up to 32 B travel in one epoch); the linear-reward travel head cannot
fit that tail. Code (uncommitted, `agents/ppo.py`): `ppo_kwargs.zone_guard` (`ZoneCutGuard` on the PPO sampler, exact
masked factorisation, flat / per-asset actors only, excludes `pair_mask`), `travel_transform='symlog'` +
`travel_symlog_scale` (asset critic only), `_update_bc_asset` (Phase-0 BC for `critic_mode='asset'`). Tests:
`tests/test_padc_fixes.py` (10 pass); `test_exp5_bcn80diag.py::test_decomp_refuses_ar_and_bc` -> `test_decomp_refuses_ar`
(BC for the asset critic is now supported by design). Full-suite run 2026-11-15 (while 4 pilots ran): 77 passed,
4 failed = that obsolete test + 3 `test_exp3b_fixes` posthoc timing tests (`assert len(snaps) >= 3` in a 30 s
budget). On an idle CPU 2 of the 3 still fail, and on a clean HEAD worktree 1 of 2 fails the same way: timing-flaky
on this laptop, not caused by the PADC edits. Smoke: warm start + guard (Phase-0 BC under the guard, then PPO) ran
900 s on SF20g without error. Local SF20g pilots (4 workers, 2.5 h): all sample-starved; GUARD has no cut epoch; warm start
renovates at failure (wait 1.0 epoch) but its factorised student reopens zone cuts -> block PADC_WSG_T (warm start +
guard) added. Registry: 0-11 PADC_GUARD_T / PADC_TSYM_T / PADC_WS_T, 12-15 PADC_WSG_T, 16-19 PADC_ALL_T (optional).
Process: `python experiments/process_results.py --namespace sfg_padcfix --baseline PADC_T --baseline-from sfg --policy selected`.

**PADC_CO_T ablation on BcnMixed20g (`bcnmixed20g_ablation`, 2026-11-16, DISPATCHED 2026-11-17: job 29367252 [0-23]).** Robbert asked
which runs an ablation of PADC_CO needs, then "Yes, build it" (5 seeds). BcnMixed20g is the only Barcelona instance
where the gate matters (PADC_CO_T 1.25x floor vs PADC_T 1.49x; on bcn40/80 the two are within 0.03x). Grid = actor
(flat / per-asset / per-asset + gate) x critic (joint + symlog reward / per-asset + linear reward; the asset critic
always trains on the linear component sum, so the reward is part of that factor): T, PERASSET_T, DECOMP_T, PADC_T,
PADC_CO_T and the new PERASSET_CO_T (gate + joint critic), seeds 42-46 per cell. Code (uncommitted, `agents/ppo.py`):
`actor_arch='per_asset_coord'` no longer requires `critic_mode='asset'`; the joint `update_ppo` scores the stored codes
via `_asset_log_probs`; ANCHOR and joint Phase-0 BC refuse the coordination actor. Test:
`tests/test_exp5_perasset2.py::test_coord_needs_the_asset_critic` -> `test_coord_with_the_joint_critic_trains_and_reloads`;
`test_exp5_perasset2.py` + `test_padc_fixes.py` 24 pass, `test_exp5_bcn80diag.py` + `test_exp5_perasset.py` 21 pass.
Generator `configs/gen_bcnmg_ablation.py` builds every config from `gen_bcnmixed20g.ppo_config` with only the seed
changed and checks that seed 42 of T / PADC_T / PADC_CO_T regenerates to the dispatched config. Caveat inherited from
the s42-43 runs: T snapshots every 2 h, the per-asset family every 30 min for 12 h then 3 h (selection granularity).
Registry: 0-5 new cells s42-43, 6-23 all six cells s44-46; 48 h walltime, ceiling 18.4k SBU.
Process: `python experiments/process_results.py --namespace bcnmixed20g --baseline T --policy selected`.

Run log (seeds 42-43 = classification, not ranking; "laptop" = Windows, `C:\Program Files\Python313\python.exe -P`):

| date | id | type | code version | command / config | inputs | seed(s) | environment | outputs | status | verified | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 11-12 | `sfg` | experiment | cf0b486-dirty, `sfg_sync.tar.gz` | `configs/gen_sfg.py` -> `hpc/registries/sfg.json` (72: 0-1 floors, 2-3 SafeReactive, 4-19 heuristics, 20-35 core PPO, 36-71 rest) | `instances/instance_sf20g.json` (c354), `instance_sf38g.json` (c36) | 42, 43 | Snellius, `hpc/submit.sh`, 48 h (36 h heuristics) | `results/sfg/`, `results/sfg_untuned/` | LANDED 2026-11-14 (`results/rl_sfg_bcn.tar.gz`, gzip OK, 72/72; floors 50/50 episodes); processed 2026-11-15: best heuristic `holding` on both (1.76x / 1.74x floor); SF20g TS_T -8.3 % vs holding (both seeds), SF38g every PPO arm loses (unguarded zone cuts, pair_hits 5-34) | smoke: every config builds guarded, 90 s train per PPO arm | PPO 44 h budget, not exp5's 110 h |
| 11-12 | `bcnmixed20g` | experiment | cf0b486-dirty, `bcnmixed20g_sync.tar.gz` (17:32) | `configs/gen_bcnmixed20g.py --cand 49 --screen <screen_bgm20.json.gz>` -> `hpc/registries/bcnmixed20g.json` (18: 0 floor, 1 SafeReactive, 2-9 heuristics, 10-17 T / PADC_T / PADC_CO_T / PADC_TS_T) | `instances/instance_bcnmixed20g.json` (`...-bcnmixed20g-c49`) | 42, 43 | Snellius, 48 h (36 h heuristics) | `results/bcnmixed20g/`, `results/bcnmixed20g_untuned/` | LANDED 2026-11-14 (same archive, 18/18; floor 50/50 episodes); processed 2026-11-15: best heuristic netconcurrency 1.48x floor; PADC_CO_T -15.9 % vs it, 48/50 episodes, both seeds | smoke: 17 non-floor configs build guarded | floor: 50 DP episodes in 48 h untested |
| 11-16 | `exp5_untuned` | evaluation | 2b64be7-dirty | `configs/exp5u_bcn{20,40,80}_mk_safereactive.json` (reactive, threshold fixed at 1) + `configs/exp5u_<inst>_<best>_fixedbest.json` (the exp5_heuristics winner with its best_params fixed) | `instances/instance_bcn{20,40,80}_mk.json`, `results/exp5_heuristics/*/best_params.json` | 42 (eval seed) | laptop, 6 in parallel, strict TAP gap (no `tap_rel_gap`) | `results/exp5_untuned/` | DONE 11-16 ~11:07; 10 validation + 50 test episodes each. Tuned heuristic 1.420 / 1.699 / 2.093 B (= the 11-08 hand correction 1.419 / 1.698 / 2.091 within 0.1 %); SafeReactive(1) 1.477 / 1.718 / 2.094 B (1.19 / 1.21 / 1.20x floor) | figure `RL Paper/notes/barcelona_policies_2026-11-16/` | clean eval-only replacement for the offset-affected heuristic levels; the env code fix is still not made |
| 11-15 | `sfg_padcfix` pilots | experiment | 2b64be7-dirty | `configs/gen_sfg_padcfix.py --pilot` -> `configs/_pilot_padcfix_sf20g_{PADC_T,PADC_GUARD_T,PADC_TSYM_T,PADC_WS_T}_s42.json` | `instances/instance_sf20g.json` | 42 | laptop, 4 workers each, 4 in parallel, 2.5 h | `results/_pilot_padcfix/` | DONE 2026-11-15 09:22; selected test (10 episodes): control 193 B (never renovates), GUARD 154 B (0 cut epochs), TSYM 53 B (2.1 cuts/ep), WS 32 B (wait 1.0, 2.0 cuts/ep) | `RL Paper/notes/padc_sf_2026-11-15/pilot_compare.py` | sample-starved (~600 episodes vs 24k on Snellius at 2.5 h); classification only |
| 11-15 | `sfg_padcfix` | experiment | 2b64be7-dirty, `sfg-padcfix_sync.tar.gz` (delta, 11-15 09:51, 26 files: ppo.py, configs.py, generator, 20 configs, registry, 2 tests) | `configs/gen_sfg_padcfix.py` -> `hpc/registries/sfg_padcfix.json` (20: 0-11 three arms, 12-15 PADC_WSG_T, 16-19 PADC_ALL_T optional) | `instances/instance_sf20g.json`, `instance_sf38g.json` | 42, 43 | Snellius, 48 h | `results/sfg_padcfix/` | DISPATCHED 2026-11-17 from the combined bundle `sfg-padcfix+bcnmixed20g-ablation_sync.tar.gz` (the 26-file bundle was never uploaded): job 29367219 [0-15] running, 29367246 [16-19] (PADC_ALL_T) pending | each config = sfg PADC_T (or exp5 HT_PT_T + PADC for WS) + the named change only | controls = sfg PADC_T |
| 11-16 | `bcnmixed20g_ablation` | experiment | 2b64be7-dirty, `sfg-padcfix+bcnmixed20g-ablation_sync.tar.gz` (delta, 53 files: the 26 sfg_padcfix files with the new ppo.py, generator, 24 configs, registry, `tests/test_exp5_perasset2.py`) | `configs/gen_bcnmg_ablation.py` -> `hpc/registries/bcnmixed20g_ablation.json` (24: 0-5 PERASSET_T / DECOMP_T / PERASSET_CO_T s42-43, 6-23 all six cells s44-46) | `instances/instance_bcnmixed20g.json` (c49) | 42-46 | Snellius, 48 h (44 h training) | `results/bcnmixed20g/` | DISPATCHED 2026-11-17: job 29367252 [0-23], pending at dispatch | seed 42 of T / PADC_T / PADC_CO_T regenerates to the dispatched configs; smoke 11-16: PERASSET_CO_T s42 ran 900 s on the laptop (4 workers, 112 episodes, snapshots, post-hoc validation selection, resume point) without error, snapshot policies differ so the actor updates | PERASSET_CO_T = new arm (gate + joint critic) |
| 11-11/12 | `bgm20` screen | simulation | cf0b486-dirty | scratch `bg_screen.py` (archived `RL Paper/notes/bcn_gamma_2026-11-12/scripts/`) | BcnMixed20 Gamma, d_init iid U[0, 1), 500 candidates x 10 `bg_screen` episodes | d_init rng 0 | laptop | `.../bcn_gamma_2026-11-12/data/screen_bgm20.json.gz` | finished | yes (max exact/additive 1.40, candidate 434) | SafeReactive only |
| 11-12 | `bgm20` floors | analysis | cf0b486-dirty | scratch `bg_eval.py`: ClairvoyantAgent(use_dp=True) vs SafeReactive | candidates 1, 434, 49, 86 | phase `evaluation`, seed 42, test episodes 0-2 | laptop, 9 floors in parallel, 6.7-6.9 h per episode | `.../bcn_gamma_2026-11-12/champions/` | finished | yes | 1.35 / 1.75 / 1.94 / 1.95x; 3 episodes each |
| 11-11 | `bcnmixed` | experiment | cf0b486-dirty, `bcnmixed_sync.tar.gz` | `configs/gen_bcnmixed.py` -> `hpc/registries/bcnmixed.json` (51) | `instances/instance_bcnmixed{20,40,80}_mk.json` | 42, 43 | Snellius | `results/bcnmixed/` | built; dispatch not confirmed | smoke | Markov twins |

**Tier 0 (2026-12-08, Robbert: Markov out of scope, Gamma only; "do all of these now").**
- Both batches landed and were processed: `bcnmixed20g` (24 ablation runs) and `sfg_padcfix` (20 runs). Tools:
  `hpc/fetch_results.py` and `experiments/analyze_seed_level.py`.
- **Travel-baseline fix** (`env/travel_model.nominal_baseline_tstt`, `BASELINE_REL_GAP = 1e-3`):
  - Envs built at the strict default are unchanged. This covers every bcnmixed20g / sfg / sfg_padcfix evaluation (no
    `tap_rel_gap` in their configs).
  - PPO training under `train_tap_rel_gap` loses the constant baseline bias, so new PPO runs are not bit-comparable
    with the pre-fix seeds.
  - Test: `tests/test_travel_baseline.py`.
- **Critic probe** now compares in the critic's own units. bcnmixed20g: bias -10..-25 %, corr 0.87-0.99. Use
  `--probe-critic-recompute` for old runs.
- **R5 wrapper** runs on flat, gated (`per_asset_coord`) and heuristic bases; its own decision is not zone-guarded.
  Smoke + timing: `hpc/smoke/r5_smoke.py`.
- **Duration CV**: `hpc/smoke/duration_cv.py`.
- Test suite: 591 passed, 4 skipped.
- Run plan: `RL Paper/notes/snellius-run-plan-2026-12-08.md`.

**Paper experiments after RL Paper decision #35 (2026-12-08, built, NOT dispatched).**
Experiment 1 = Sioux Falls (sf20g, sf38g); Experiment 2 = Bcn (= BcnMixed, Gamma: bcnmixed20g/40g/80g); Markov out.
- Generators:
  - `configs/gen_paper_exp.py` -> registries `exp1_sf` (70 PPO), `exp2_bcn20` (30 PPO), `exp2_dur` (40: CV 0.1/0.3
    duration twins of bcnmixed20g, floors + heuristics + T/PADC_CO_T). Bcn40/80 are built after the d_init screen
    (`hpc/screen_bcn.sh`, `experiments/screen_dinit.py`, then `--screen-floors` / `--install`).
  - Extensions: `--extend` (`training.continue_from`).
  - `configs/gen_r5.py`: R5 wraps after training.
- Every PPO arm: actor x critic factorial (+ PADC_ALL_T on SF), seeds 42-46, 48 h of training, snapshots every
  30 min to 12 h then every 2 h, zone guard on (Robbert: on every policy except R5's root decision search).
- New code:
  - R5 per-step search-time budget (Robbert's design, cumulative, early stop) and the zone guard inside the
    rollouts (`agents/rollout.py`).
  - Zone guard for the coordination actor.
  - PPO continuation loader.
  - `hpc/submit.sh` takes `CPUS`.
- Tests: `test_rollout_time_guard`, `test_coord_zone_guard`, `test_ppo_continuation`.
- Plan, dispatch and fetch commands: `RL Paper/notes/snellius-run-plan-2026-12-08.md`.

**exp6 (planned, RL Paper decision #25).** If exp5 shows a winning arm, exp6 reruns it with stochastic renovation
durations (exp5 has sigma_h = 0 in every bcn instance, i.e. deterministic durations). Form open: Wiener drift +
volatility (`mdp.py` drift branch with sigma_h > 0) or the markov twin's geometric `markov_renovation_step`.

**Exit (2026-10-22):** 3 bcn_mk instances x 6 arms x 5 seeds (validation-selected, pilot PT arms rerun) + the
rollout arm + exp6, against the best heuristic and the PI floor, from `process_results.py --policy selected`.

**Instance acceptance audit (2026-10-12).** `experiments/instance_audit.py` turns every problem that
cost a batch into a check with a threshold: C1 zone cuts (single and pair), C2 parameters /
concurrency / risk-rule presence, C3 hub criterion and first-order travel share, C4 risk rule
reproduced and abandonment never pays, C5 reactive-policy cost ordering, risk share, travel
spikes, do-nothing penalty and tail risk, C6 clairvoyant-vs-reactive gap, C7 TAP time.
`gen_exp3_instances.py` refuses instances failing C1/C2; run `--all-exp3 --episodes 2
--clairvoyant` on every new family before dispatch (rules: `.claude/rules/experiments-and-instances.md`).

**Exit (Anaheim era, superseded — see the 2026-10-22 exit above):** every cell of the 8-instance × ladder table has 5-seed mean ± CI from the
standardized processor; PPO-narrative §5 built from it.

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
  gated on the paper-side G1 decision; see W4. **2026-10-22: superseded again — Barcelona main, Amsterdam a
  possible capstone (RL Paper #22).**
- This status table is hand-maintained. Auto-fill script → W0.
