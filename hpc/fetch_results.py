"""Fetch finished result namespaces from Snellius to the local results/ tree.

Usage (from the repo root):
    python hpc/fetch_results.py bcnmixed20g sfg_padcfix
    python hpc/fetch_results.py bcnmixed20g --dry-run
    python hpc/fetch_results.py sfg_padcfix --host rbosch@snellius.surf.nl

Steps:
  1. read-only remote check: per namespace, count run dirs and list RL runs that
     lack posthoc_eval_selected/ (also prints squeue for the user);
  2. pack on Snellius, in the home dir:
       cd <remote-root> && tar czf ~/<archive> --exclude='*.pkl' results/<ns> ...
  3. scp the archive into <local-root>/results/, test the gzip stream;
  4. extract over the local tree (adds/updates files only, never deletes;
     members outside results/<ns>/ are refused);
  5. print per-namespace local counts and missing posthoc_eval_selected/.

Needs non-interactive SSH (key loaded in ssh-agent, ~/.ssh/config Host entry).
The remote archive is left in the Snellius home dir; nothing is deleted remotely.
--dry-run runs only step 1 plus a size estimate (du), no packing or download.

Dir classes: "rl" = has eval_curve.csv or snapshots/ (expected to have
posthoc_eval_selected/); "heuristic" = has best_params.json; "other" = rest.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]

REMOTE_CHECK = r"""
cd {root} || exit 3
for ns in {nss}; do
  if [ ! -d "results/$ns" ]; then echo "NS $ns MISSING"; continue; fi
  for d in results/$ns/*/; do
    d=${{d%/}}; n=${{d##*/}}
    if [ -f "$d/eval_curve.csv" ] || [ -d "$d/snapshots" ]; then c=rl
    elif [ -f "$d/best_params.json" ]; then c=heuristic; else c=other; fi
    if [ -d "$d/posthoc_eval_selected" ] || grep -q '"final_val"' "$d/selected.json" 2>/dev/null; then p=1; else p=0; fi
    echo "RUN $ns $n $c $p"
  done
done
"""


def ssh(host: str, cmd: str, check: bool = True) -> str:
    full = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", host, cmd]
    r = subprocess.run(full, capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"ssh failed ({r.returncode}): {cmd[:120]}\n{r.stderr.strip()}")
    return r.stdout


def classify(d: Path) -> str:
    if (d / "eval_curve.csv").is_file() or (d / "snapshots").is_dir():
        return "rl"
    if (d / "best_params.json").is_file():
        return "heuristic"
    return "other"


def summarize(rows: list[tuple[str, str, str, bool]], label: str) -> None:
    """rows: (namespace, run, class, has_posthoc_selected)."""
    print(f"\n== {label} ==")
    for ns in sorted({r[0] for r in rows}):
        sub = [r for r in rows if r[0] == ns]
        cnt = {c: sum(r[2] == c for r in sub) for c in ("rl", "heuristic", "other")}
        miss = [r[1] for r in sub if r[2] == "rl" and not r[3]]
        print(f"{ns}: {len(sub)} dirs (rl={cnt['rl']}, heuristic={cnt['heuristic']}, "
              f"other={cnt['other']}); rl missing posthoc_eval_selected: {len(miss)}")
        for m in miss:
            print(f"    MISSING posthoc_eval_selected: {m}")


def remote_rows(host: str, root: str, nss: list[str]) -> list[tuple[str, str, str, bool]]:
    out = ssh(host, REMOTE_CHECK.format(root=root, nss=" ".join(map(shlex.quote, nss))))
    rows = []
    for line in out.splitlines():
        p = line.split()
        if p[:1] == ["NS"]:
            print(f"WARNING: remote namespace missing: {p[1]}")
        elif p[:1] == ["RUN"] and len(p) == 5:
            rows.append((p[1], p[2], p[3], p[4] == "1"))
    return rows


def local_rows(nss: list[str], local_root: Path) -> list[tuple[str, str, str, bool]]:
    rows = []
    for ns in nss:
        base = local_root / "results" / ns
        for d in sorted(p for p in base.glob("*") if p.is_dir()):
            sel = d / "selected.json"
            final_won = sel.exists() and '"final_val"' in sel.read_text()   # final agent selected: posthoc_eval/
            rows.append((ns, d.name, classify(d), (d / "posthoc_eval_selected").is_dir() or final_won))
    return rows


def gzip_test(path: Path) -> None:
    with gzip.open(path, "rb") as f:
        while f.read(1 << 24):
            pass


def safe_extract(archive: Path, dest: Path, nss: list[str]) -> int:
    allowed = tuple(f"results/{ns}/" for ns in nss) + tuple(f"results/{ns}" for ns in nss)
    n = 0
    with tarfile.open(archive, "r:gz") as tf:
        members = []
        for m in tf.getmembers():
            name = str(PurePosixPath(m.name))
            if not name.startswith(allowed) or ".." in PurePosixPath(name).parts:
                print(f"skip unexpected member: {m.name}")
                continue
            members.append(m)
        tf.extractall(dest, members=members, filter="data")
        n = len(members)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("namespaces", nargs="+")
    ap.add_argument("--host", default="snellius", help="ssh host or alias (default: snellius)")
    ap.add_argument("--remote-root", default="~/Code_v2")
    ap.add_argument("--local-root", type=Path, default=REPO)
    ap.add_argument("--archive", help="archive name (default rl_<ns+ns>_<YYYYMMDD>.tar.gz)")
    ap.add_argument("--max-gb", type=float, default=5.0, help="ask before downloading more than this")
    ap.add_argument("--yes", action="store_true", help="do not ask, even above --max-gb")
    ap.add_argument("--dry-run", action="store_true", help="remote checks + size estimate only")
    ap.add_argument("--exclude", action="append", default=[],
                    help="extra tar --exclude pattern (e.g. a run dir still being written); repeatable")
    a = ap.parse_args()

    nss = a.namespaces
    for ns in nss:
        if "/" in ns or ns.startswith(".") or not ns:
            sys.exit(f"bad namespace: {ns!r}")
    root = a.remote_root
    archive = a.archive or f"rl_{'+'.join(nss)}_{dt.date.today():%Y%m%d}.tar.gz"
    paths = " ".join(shlex.quote(f"results/{ns}") for ns in nss)

    print(ssh(a.host, "hostname; whoami").strip())
    print(ssh(a.host, "squeue -u $USER", check=False).rstrip())
    summarize(remote_rows(a.host, root, nss), f"remote {a.host}:{root}")

    if a.dry_run:
        du = ssh(a.host, f"cd {root} && du -sh --exclude='*.pkl' {paths}", check=False)
        print("\nsize without *.pkl (uncompressed):\n" + du.rstrip())
        print(f"\n[dry-run] would pack ~/{archive} and extract into {a.local_root / 'results'}")
        return

    print(f"\npacking ~/{archive} on {a.host} ...")
    excl = " ".join(f"--exclude={shlex.quote(x)}" for x in a.exclude)
    ssh(a.host, f"cd {root} && tar czf ~/{shlex.quote(archive)} --exclude='*.pkl' {excl} {paths}")
    size = int(ssh(a.host, f"stat -c %s ~/{shlex.quote(archive)}").strip())
    print(f"archive size: {size / 1e9:.3f} GB")
    if size > a.max_gb * 1e9 and not a.yes:
        if input(f"> {a.max_gb} GB. Download? [y/N] ").strip().lower() != "y":
            sys.exit(f"stopped; archive left at {a.host}:~/{archive}")

    dest_dir = a.local_root / "results"
    local_archive = dest_dir / archive
    print(f"downloading to {local_archive} ...")
    r = subprocess.run(["scp", "-o", "BatchMode=yes", f"{a.host}:~/{archive}", str(local_archive)])
    if r.returncode != 0:
        sys.exit("scp failed")
    if local_archive.stat().st_size != size:
        sys.exit(f"size mismatch: local {local_archive.stat().st_size} vs remote {size}")
    gzip_test(local_archive)
    print("gzip test OK")

    n = safe_extract(local_archive, a.local_root, nss)
    print(f"extracted {n} members into {a.local_root}")
    summarize(local_rows(nss, a.local_root), f"local {dest_dir}")
    print(f"\nlocal archive kept: {local_archive}\nremote archive kept: {a.host}:~/{archive}")


if __name__ == "__main__":
    main()
