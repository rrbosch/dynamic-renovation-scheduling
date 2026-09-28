"""Per-task entry point — called once per array element by hpc/submit_array.sh
(or hpc/hq_task.sh on the deprecated HyperQueue path).

Usage:
    python hpc/run_task.py --expe_id=$SLURM_ARRAY_TASK_ID --registry hpc/registries/<name>.json

Reads the registry JSON (default hpc/registry.json), looks up entry[expe_id],
applies any seed/run_name overrides, then runs the experiment with auto-resume
enabled. `--dry-run` prints the resolved entry and exits without running.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from experiments.run import _run_one  # noqa: E402
from utils.logging import enable_timestamped_stdout  # noqa: E402

_REGISTRY_PATH = _project_root / "hpc" / "registries" / "registry.json"  # default; override with --registry


def main() -> None:
    enable_timestamped_stdout()

    parser = argparse.ArgumentParser(description="Run one experiment from a registry JSON")
    parser.add_argument("--expe_id", type=int, required=True,
                        help="0-based index into the registry (= $SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--registry", default=str(_REGISTRY_PATH),
                        help="Path to the registry JSON (default: hpc/registry.json)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the resolved entry for --expe_id and exit without running")
    cli = parser.parse_args()

    registry_path = Path(cli.registry)
    if not registry_path.is_absolute():
        registry_path = _project_root / registry_path
    with open(registry_path) as f:
        registry = json.load(f)

    if cli.expe_id < 0 or cli.expe_id >= len(registry):
        print(f"ERROR: expe_id={cli.expe_id} out of range "
              f"({registry_path.name} has {len(registry)} entries)")
        sys.exit(1)

    entry = registry[cli.expe_id]
    base_config_path = str(_project_root / entry["config"])
    seed_override = entry.get("seed")
    run_name_override = entry.get("run_name")
    posthoc_only = bool(entry.get("posthoc_only", False))

    print(f"[HPC] registry={registry_path.name}  expe_id={cli.expe_id}  config={entry['config']}"
          f"  run_name={run_name_override}  seed={seed_override}"
          f"{'  posthoc_only' if posthoc_only else ''}")

    if cli.dry_run:
        print("[HPC] --dry-run: not executing.")
        return

    if posthoc_only:
        # Eval-only entry (2026-09-28): the run finished training but its
        # in-job post-hoc pass never reached the final agent. Re-run the
        # post-hoc evaluation standalone from the run's saved artifacts
        # (final agent first, snapshots coarse-to-fine under the job's
        # deadline; already-scored entries are kept), then the on-node probes.
        run_posthoc_only(base_config_path, entry, seed_override, run_name_override)
        return

    tmp_path = None
    try:
        if seed_override is not None or run_name_override is not None:
            # Write a patched config to a temp file so _run_one picks up overrides
            with open(base_config_path) as f:
                raw = json.load(f)
            if seed_override is not None:
                raw["seed"] = seed_override
            if run_name_override is not None:
                raw["run_name"] = run_name_override

            # Create temp file alongside the original so relative paths resolve correctly
            tmp_fd, tmp_path = tempfile.mkstemp(
                suffix=".json", dir=str(Path(base_config_path).parent)
            )
            with os.fdopen(tmp_fd, "w") as f:
                json.dump(raw, f)
            config_path = tmp_path
        else:
            config_path = base_config_path

        # Build args namespace matching what _run_one expects
        args = SimpleNamespace(
            config=config_path,
            run_name=None,   # already embedded in config JSON if needed
            workers=None,
            resume=None,
        )
        _run_one(config_path, args, auto_resume=True)

    finally:
        if tmp_path and Path(tmp_path).exists():
            os.unlink(tmp_path)


def run_posthoc_only(base_config_path: str, entry: dict, seed_override, run_name_override) -> None:
    from experiments.evaluate_checkpoints import posthoc_eval
    from experiments.run import run_probes
    with open(base_config_path) as f:
        raw = json.load(f)
    if seed_override is not None:
        raw["seed"] = seed_override
    if run_name_override is not None:
        raw["run_name"] = run_name_override
    tr = raw.get("training") or {}
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".json", dir=str(Path(base_config_path).parent))
    try:
        with os.fdopen(tmp_fd, "w") as f:
            json.dump(raw, f)
        res = posthoc_eval(tmp_path,
                           n_episodes=int(entry.get("n_episodes", tr.get("posthoc_eval_episodes", 50))),
                           save_episodes=True,
                           snapshot_eval_episodes=int(entry.get("snapshot_episodes",
                                                                tr.get("snapshot_eval_episodes", 10))),
                           skip_existing=bool(entry.get("skip_existing", True)),
                           deadline_margin_s=60.0 * float(entry.get("deadline_margin_min", 20.0)),
                           select_on_validation=bool(entry.get(
                               "select_on_validation",
                               tr.get("posthoc_select_on_validation", True))))
        if res is None:
            return
        if bool(tr.get("run_probes", True)):
            _ts = getattr(res["trainer"], "travel_surrogate", None)
            _pk = Path(res["run_dir"]) / "travel_surrogate.pkl"
            if _ts is not None and _pk.exists():
                _ts.load(str(_pk))          # the object the run trained on
            run_probes(res["run_dir"], res["agent"], res["env"], _ts, raw)
    finally:
        if tmp_path and Path(tmp_path).exists():
            os.unlink(tmp_path)


if __name__ == "__main__":
    main()
