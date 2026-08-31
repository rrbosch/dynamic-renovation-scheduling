"""Exp-1 analysis (EXPERIMENTS.md W1): 5-seed multi-seed confirmation on sf20.

Aggregates per-episode discounted costs for the champion set across training seeds,
all evaluated on the SHARED seed-42 CRN scenarios (training.eval_seed = 42; the
protocol of PAPER_PLAN decision #7), and reports:

  * per-seed means + a pooled per-method summary (mean of per-seed means, IQM over
    all seed x episode observations, P90/CVaR10 pooled);
  * a 95% stratified bootstrap CI over (seeds, episodes) — resample seeds with
    replacement, then episodes within each drawn seed;
  * paired Wilcoxon vs a reference method, pairing per (seed, episode) where both
    methods share the seed count, else on episode-matched per-seed means.

Sources are declarative (SOURCES below): online `eval_episodes.csv` (per-epoch rows,
discounted here), snapshot `eval_summary.csv` (already-discounted per-episode rows,
CRN-ordered since the 2026-08-14 fix), or `posthoc_eval/eval_summary.csv`.

Usage (from the repo root, after the exp1 post-mortem evals have been run):
  python experiments/analyze_exp1.py            # table + paired stats
  python experiments/analyze_exp1.py --csv out.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

GAMMA_EPOCH = 0.97 ** 0.5   # instance_sf20: 0.97/yr at dt=0.5
RNG = np.random.default_rng(0)
N_BOOT = 10_000


def ep_costs_from_episodes_csv(path: Path) -> pd.Series:
    df = pd.read_csv(path, usecols=["episode", "t", "cost"])
    df["cost"] = df["cost"].to_numpy() * GAMMA_EPOCH ** df["t"].to_numpy()
    return df.groupby("episode")["cost"].sum()


def ep_costs_from_summary(path: Path) -> pd.Series:
    return pd.read_csv(path).set_index("episode")["disc_cost"]


def last_snapshot_summary(run_dir: Path) -> Path:
    return sorted((run_dir / "snapshots").glob("*/eval_summary.csv"),
                  key=lambda q: int(q.parent.name[2:-1]))[-1]


def load(spec: str) -> pd.Series:
    """spec = '<kind>:<path>' with kind in {online, snapshot, posthoc}."""
    kind, path = spec.split(":", 1)
    p = _ROOT / path
    if kind == "online":
        return ep_costs_from_episodes_csv(p / "eval_episodes.csv")
    if kind == "snapshot":
        return ep_costs_from_summary(last_snapshot_summary(p))
    if kind == "posthoc":
        return ep_costs_from_summary(p / "posthoc_eval" / "eval_summary.csv")
    raise ValueError(kind)


# method -> {seed -> source spec}. s42 cells reuse the screening-campaign runs
# (all evaluated on seed-42 scenarios; snapshot cells re-evaluated after the
# 2026-08-14 CRN-ordering fix).
SOURCES: dict[str, dict[int, str]] = {
    "portfolio": {
        42: "snapshot:results/anchors_sf20/exp0_surr_round5/sf20surr_adp_portfolio_ppo",
        43: "snapshot:results/exp1/sf20e1_portfolio_s43",
        44: "snapshot:results/exp1/sf20e1_portfolio_s44",
        45: "snapshot:results/exp1/sf20e1_portfolio_s45",
        46: "snapshot:results/exp1/sf20e1_portfolio_s46",
    },
    "seqroll_h20": {
        42: "online:results/anchors_sf20/exp0_surr_round5/sf20surr_seqroll_ppo_h20",
        43: "online:results/exp1/sf20e1_seqroll_h20_s43",
        44: "online:results/exp1/sf20e1_seqroll_h20_s44",
        45: "online:results/exp1/sf20e1_seqroll_h20_s45",
        46: "online:results/exp1/sf20e1_seqroll_h20_s46",
    },
    "ppo_surr": {
        42: "online:results/anchors_sf20/exp0_surr/sf20surr_ppo_surr",
        43: "posthoc:results/anchors_sf20/exp0_surr_round5/sf20surr_ppo_surr_s43",
        44: "posthoc:results/anchors_sf20/exp0_surr_round5/sf20surr_ppo_surr_s44",
        45: "online:results/exp1/sf20e1_ppo_surr_s45",
        46: "online:results/exp1/sf20e1_ppo_surr_s46",
    },
    "dcl_h5": {
        42: "snapshot:results/anchors_sf20/exp0_surr/sf20surr_dcl_h5",
        43: "snapshot:results/exp1/sf20e1_dcl_h5_s43",
        44: "snapshot:results/exp1/sf20e1_dcl_h5_s44",
        45: "snapshot:results/exp1/sf20e1_dcl_h5_s45",
        46: "snapshot:results/exp1/sf20e1_dcl_h5_s46",
    },
    "dqn_look": {
        42: "snapshot:results/anchors_sf20/exp0_surr_round4/sf20surr_dqn_look",
        43: "snapshot:results/exp1/sf20e1_dqn_look_s43",
        44: "snapshot:results/exp1/sf20e1_dqn_look_s44",
        45: "snapshot:results/exp1/sf20e1_dqn_look_s45",
        46: "snapshot:results/exp1/sf20e1_dqn_look_s46",
    },
    "valuedensity": {42: "online:results/anchors_sf20/exp0/sf20_optuna_valuedensity"},
    "clairvoyant": {42: "online:results/exp1/sf20e1_clairvoyant50"},
}


def stratified_ci(mat: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float]:
    """95% CI of the grand mean; rows = seeds, cols = episodes. Resample seeds,
    then episodes within each drawn seed."""
    S, E = mat.shape
    means = np.empty(n_boot)
    for b in range(n_boot):
        rows = RNG.integers(0, S, S)
        cols = RNG.integers(0, E, (S, E))
        means[b] = mat[rows[:, None], cols].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def iqm(x: np.ndarray) -> float:
    lo, hi = np.percentile(x, [25, 75])
    sel = x[(x >= lo) & (x <= hi)]
    return float(sel.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default="portfolio", help="reference method for paired deltas")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    data: dict[str, dict[int, pd.Series]] = {}
    for method, seeds in SOURCES.items():
        data[method] = {}
        for seed, spec in seeds.items():
            try:
                data[method][seed] = load(spec)
            except (FileNotFoundError, IndexError) as e:
                print(f"WARN {method} s{seed}: missing ({type(e).__name__}) — skipped")

    rows = []
    for method, per_seed in data.items():
        if not per_seed:
            continue
        common = None
        for s in per_seed.values():
            common = s.index if common is None else common.intersection(s.index)
        mat = np.stack([per_seed[k].loc[common].to_numpy() for k in sorted(per_seed)])
        pooled = mat.ravel()
        lo, hi = stratified_ci(mat) if mat.shape[0] > 1 else (np.nan, np.nan)
        seed_means = {f"s{k}": per_seed[k].loc[common].mean() / 1e6 for k in sorted(per_seed)}
        rows.append({
            "method": method, "n_seeds": mat.shape[0], "n_eps": mat.shape[1],
            "mean_M": pooled.mean() / 1e6, "iqm_M": iqm(pooled) / 1e6,
            "ci95_M": "--" if np.isnan(lo) else f"[{lo/1e6:,.0f}, {hi/1e6:,.0f}]",
            "p90_M": np.percentile(pooled, 90) / 1e6,
            "cvar10_M": pooled[pooled >= np.percentile(pooled, 90)].mean() / 1e6,
            "seed_spread_M": (f"{min(seed_means.values()):,.0f}–{max(seed_means.values()):,.0f}"
                              if len(seed_means) > 1 else "--"),
            **{k: round(v) for k, v in seed_means.items()},
        })
    out = pd.DataFrame(rows).sort_values("mean_M")
    pd.set_option("display.width", 250)
    print(out.to_string(index=False,
                        float_format=lambda v: f"{v:,.0f}"))

    # Paired comparisons vs the reference, per matching seed on shared episodes.
    from scipy.stats import wilcoxon
    ref = data.get(args.ref, {})
    print(f"\nPaired vs {args.ref} (per matching seed, shared-CRN episodes):")
    for method, per_seed in data.items():
        if method == args.ref or not per_seed:
            continue
        deltas, wins, n_tot = [], 0, 0
        pooled_a, pooled_b = [], []
        for seed in sorted(set(per_seed) & set(ref)):
            a, b = per_seed[seed], ref[seed]
            common = a.index.intersection(b.index)
            pooled_a.append(a.loc[common].to_numpy()); pooled_b.append(b.loc[common].to_numpy())
            deltas.append(a.loc[common].mean() / b.loc[common].mean() - 1)
            wins += int((a.loc[common] < b.loc[common]).sum()); n_tot += len(common)
        if not deltas:
            # No shared seeds (single-seed baselines): pair each of the method's
            # seeds against the ref's s42 on shared episodes.
            for seed in sorted(per_seed):
                a = per_seed[seed]; b = ref.get(42)
                if b is None: break
                common = a.index.intersection(b.index)
                pooled_a.append(a.loc[common].to_numpy()); pooled_b.append(b.loc[common].to_numpy())
                deltas.append(a.loc[common].mean() / b.loc[common].mean() - 1)
                wins += int((a.loc[common] < b.loc[common]).sum()); n_tot += len(common)
        if not pooled_a:
            continue
        x, y = np.concatenate(pooled_a), np.concatenate(pooled_b)
        stat, p = wilcoxon(x, y)
        print(f"  {method:14s} delta={100*np.mean(deltas):+6.1f}%  wins {wins}/{n_tot}  "
              f"Wilcoxon p={p:.2g}  (over {len(deltas)} seed pair(s))")

    if args.csv:
        out.to_csv(args.csv, index=False)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
