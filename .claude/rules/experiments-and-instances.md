---
paths:
  - "experiments/**"
  - "configs/**"
  - "instances/**"
---

# `experiments/` & instance-file reference

Per-file reference for instance generation, the instance JSON schema, and experiment wiring.

## `experiments/generate_instance.py`

- `asset_lengths_m ~ LogNormal(mean=200m, CV=0.5)`
- `alpha0 ~ LogNormal(mean=alpha0_mean, sigma_log=0.3)`, **default `alpha0_mean=0.8`** (CLI
  `--alpha0-mean`). Higher `alpha0` ⇒ tighter Gamma increments per step ⇒ failure timing is more
  *predictable* — **without changing E[lifetime]** (since `beta = alpha0·e_fail`, the mean per-epoch
  increment `alpha0·dt/beta = dt/e_fail` is independent of `alpha0`). The old default 0.05 gave a
  noise-dominated, near-unpredictable instance (TTF-CV ≈ 0.6); 0.8 gives TTF-CV ≈ 0.22. See
  `docs/i10p_predictability_analysis.md`.
- `e_fail ~ LogNormal(mean=60yr, CV=0.1)`, then `beta = alpha0 * e_fail`
- `e_ren_weeks = 10 + L_i / 5` (base 10 weeks + 1 week per 5m length)
- `mu_h = 1 / e_ren_years`, `sigma_h = 0.2 * mu_h`
- `c_ren = 50_000 * L_i`, `c_rep = 25_000 * L_i`

**No geometric sampling. No c_fail.**

Bidirectional-link / synergy controls (each asset = one bidirectional link):
- `--asset-links "i,j,k,..."` — explicit Sioux Falls link indices to use as assets (each
  asset = one bidirectional link). Overrides `--n-assets` (n_assets = len(list)); stored in
  the instance as `asset_links`. Choose high-congestion-synergy links via
  `experiments/link_synergy.py` (38×38 super-additivity matrix).
- `--d-init-list "d0,d1,..."` — explicit per-asset initial conditions (length n_assets),
  for deterministically grouping assets into synchronized failure "waves" (high-synergy
  clusters that fail together → the reactive must bunch the catastrophic cut while the
  clairvoyant staggers it). Default: sampled `Uniform(0.3, 0.8)`. Both keep generation fully
  reproducible (no post-hoc JSON edits).

## Instance JSON schema (schema_version: 5)

Required fields: `n_assets`, `network`, `generation_seed`, `d_init`, `alpha0`, `beta`,
`mu_h`, `sigma_h`, `asset_lengths_m`, `c_ren`, `c_rep`, `years`, `dt`, `T_tail`, `gamma`, `d_fail`,
`eta_ren`, `eta_load`, `restrict_degrad_multiplier`, `delta_repair`, `vot`, `traffic_cost_factor`, `risk_base`.

Optional field `asset_links`: list of Sioux Falls bidirectional-link indices used as assets
(each asset = one link). If present, `configs.build_experiment` passes it to
`load_sioux_falls(asset_links=...)` and `n_assets = len(asset_links)`. Absent ⇒ first
`n_assets` links.

`T_tail` is the evaluation tail length in **years** (default = 1× `e_fail_mean`); `configs.py`
converts it to epochs and adds it past the planning horizon `T = round(years / dt)`.

## `experiments/configs.py`

`input_dim = 5 * env.config.n_assets` (line ~213) — correct, 5N not 4N.

## Instance acceptance audit (2026-10-12)

Every new instance (or instance family) passes `experiments/instance_audit.py` before a batch is
dispatched on it; the checks are the problems that cost batches in exp3/exp3b/exp4, each with a
threshold that traces to a decision or a measured failure:

- **C1 connectivity** (graph only, seconds): no single asset and no *pair* of assets splits the
  zone set when closed (strong connectivity with the assets' directed edges removed;
  `env/zone_pairs.py`). The exp4 collapse: ana40 pair (26,33) = 82.7 B/epoch vs 0.02 B alone.
  `configs/gen_exp3_instances.py` refuses to write an instance that fails C1/C2
  (`--allow-structural-fail` overrides); `gen_exp4_*` print the status.
- **C2 parameters**: every asset fails within the horizon, renovations finish well inside it,
  expected concurrent renovations sane (decision #8), risk rule keys present, tcf, lengths/costs.
- **C3 single closures** (2N TAP solves): closure travel over one renovation / c_ren ≤ 5 per
  asset (the decision-#16 hub criterion), first-order travel share in [0.35, 0.75].
- **C4 risk rule**: `risk_base_per_asset` reproduces `closure_anchored_risk_base` on the current
  network (stale rule → FAIL) and holding an asset failed K years costs ≥ one renovation.
- **C5 reference policies** (CRN episodes, training TAP gap): reactive renovate-at-0.8 has
  travel ≥ maintenance ≥ risk, risk share ≤ 0.25 (FAIL > 0.5), no epoch whose travel exceeds
  20× the closed assets' single costs (the pair-blow-up signature), do-nothing ≥ 2× reactive
  (abandonment punished), risk in the evaluation tail ≤ 30 %.
- **C6 non-trivial strategy** (`--clairvoyant`): DP/BCD clairvoyant beats reactive by ≥ 15 %
  (FAIL < 5 %: nothing to learn). **C7** TAP seconds per step (budget planning).

Run `python experiments/instance_audit.py --all-exp3 --episodes 2 --clairvoyant` (report JSON in
`results/_instance_audit/`; exit 1 on any FAIL). Tests: `tests/test_instance_audit.py`.
