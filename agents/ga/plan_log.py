"""Plan-revision log (GAConfig.plan_log, 2026-11-13): every round's plan as a diff in agent_metrics.csv.

The agent keeps its current plan on absolute epochs (H, N). When a round at epoch t0 installs a new plan, the
entries at epochs >= t0 that differ from the previous plan are written to the metrics column ``ga_plan_diff`` as
``"t:i:a t:i:a ..."`` (absolute epoch t, asset i, intent action a in {0 none, 1 repair, 2 renovate, 3 restrict}).
The first round's diff is against an all-zero plan, i.e. its non-idle entries. Epochs without a round log ''.
``plans_from_diffs`` rebuilds the plan in force after each round. Size on bcn20 (188 epochs, 20 assets, a round
every epoch): about 0.02-0.1 MB of text per episode.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

COLUMN = 'ga_plan_diff'


def encode_diff(old: np.ndarray, new: np.ndarray, t0: int) -> str:
    """Entries of ``new`` at epochs >= t0 that differ from ``old`` (both (H, N) absolute plans)."""
    tt, ii = np.nonzero(new[t0:] != old[t0:])
    return ' '.join(f'{t + t0}:{i}:{int(new[t + t0, i])}' for t, i in zip(tt.tolist(), ii.tolist()))


def apply_diff(plan: np.ndarray, diff: str) -> None:
    """Apply a ``ga_plan_diff`` string to an absolute plan in place."""
    for tok in diff.split():
        t, i, a = tok.split(':')
        plan[int(t), int(i)] = int(a)


def plans_from_diffs(diffs: list[tuple[int, str]], horizon: int, n_assets: int) -> dict[int, np.ndarray]:
    """{round epoch t0: (horizon, N) plan in force after that round} from [(t, diff)] in epoch order; rows with
    an empty diff that are not rounds should be left out by the caller (see ``plans_from_metrics``)."""
    plan = np.zeros((horizon, n_assets), dtype=np.uint8)
    out = {}
    for t, d in diffs:
        apply_diff(plan, d)
        out[int(t)] = plan.copy()
    return out


def plans_from_metrics(path, episode: int, horizon: int = 188, n_assets: int = 20) -> dict[int, np.ndarray]:
    """Rebuild one episode's plan per round from a run's agent_metrics.csv. A row is a round when its
    ``ga_round_t`` equals its ``t`` (a round with no changes logs an empty diff and is still kept)."""
    rows = []
    with open(Path(path), newline='') as f:
        for r in csv.DictReader(f):
            if int(r['episode']) != int(episode) or COLUMN not in r:
                continue
            t = int(r['t'])
            rt = r.get('ga_round_t')
            if rt not in (None, '') and int(float(rt)) == t:
                rows.append((t, r[COLUMN] or ''))
    rows.sort()
    return plans_from_diffs(rows, horizon, n_assets)
