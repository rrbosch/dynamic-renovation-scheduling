"""Build a `<tag>_sync.tar.gz` of the code tree for a Snellius upload.

Contents = every git-TRACKED file at its current working-tree state (so a
tested-but-uncommitted edit is included and the manifest says so), minus
folders Snellius never needs (`.claude/`, `docs/`, `vis/` by default). Results,
logs, caches and virtualenvs are git-ignored and therefore never packed.
Paths are stored relative to the repo root, so on Snellius:

    tar -xzf <tag>_sync.tar.gz -C ~/Code_v2/

overlays the tree in place (it never deletes files that were removed here).
Text files (.py .sh .json .md .txt .cff .yaml .yml .toml .cfg .ini) are
normalised to LF so shell scripts run under bash. A `SYNC_MANIFEST.txt` at the
archive root records tag, date, commit, dirty files and the per-folder counts.

Usage:
    python hpc/make_sync.py exp3b-ladder-v2            # -> exp3b-ladder-v2_sync.tar.gz (repo root)
    python hpc/make_sync.py exp3b-ladder-v2 --out ..   # write elsewhere
    python hpc/make_sync.py exp3b-ladder-v2 --include docs vis   # keep excluded folders
"""
from __future__ import annotations

import argparse
import datetime as _dt
import io
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_TOP = {'.claude', 'docs', 'vis'}
TEXT_EXT = {'.py', '.sh', '.json', '.md', '.txt', '.cff', '.yaml', '.yml',
            '.toml', '.cfg', '.ini', '.editorconfig', '.gitattributes', '.gitignore'}


def _git(*args: str) -> str:
    return subprocess.run(['git', *args], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout


def tracked_files(include: set[str]) -> list[str]:
    files = _git('ls-files', '-z').split('\0')
    excl = EXCLUDE_TOP - include
    out = []
    for f in files:
        if not f:
            continue
        top = f.split('/', 1)[0]
        if top in excl:
            continue
        if not (ROOT / f).is_file():          # deleted in the working tree
            continue
        out.append(f)
    return out


def untracked_files(include: set[str]) -> list[str]:
    """Untracked, not-ignored files (git ls-files --others --exclude-standard), minus the
    excluded top-level folders. 2026-10-21: the synthesis paper's work is uncommitted by
    rule (RL sessions never commit it) but must ship with the code it runs on."""
    excl = EXCLUDE_TOP - include
    out = []
    for f in _git('ls-files', '-z', '--others', '--exclude-standard').split('\0'):
        if f and f.split('/', 1)[0] not in excl and (ROOT / f).is_file():
            out.append(f)
    return out


def extra_files(paths: list[str]) -> list[str]:
    """Explicit files or folders (e.g. git-ignored results the runs read, results/syn3_so)."""
    out = []
    for p in paths:
        q = ROOT / p
        if q.is_dir():
            out += [str(f.relative_to(ROOT)).replace('\\', '/') for f in sorted(q.rglob('*')) if f.is_file()]
        elif q.is_file():
            out.append(p.replace('\\', '/'))
        else:
            raise SystemExit(f'--extra {p}: no such file or folder')
    return out


def _payload(path: Path) -> bytes:
    data = path.read_bytes()
    suffix = path.suffix.lower() or path.name
    if suffix in TEXT_EXT and b'\r\n' in data:
        data = data.replace(b'\r\n', b'\n')
    return data


def build(tag: str, out_dir: Path, include: set[str], untracked: bool = False,
          extra: list[str] | None = None, only: bool = False) -> Path:
    files = [] if only else tracked_files(include)
    n_tracked = len(files)
    unt = untracked_files(include) if (untracked and not only) else []
    ext = extra_files(extra or [])
    files = sorted(set(files) | set(unt) | set(ext))
    commit = _git('rev-parse', '--short', 'HEAD').strip()
    dirty = [ln for ln in _git('status', '--porcelain').splitlines() if ln.strip()]
    counts = Counter(f.split('/', 1)[0] if '/' in f else '(root)' for f in files)
    manifest = io.StringIO()
    manifest.write(f"sync tag:   {tag}\n")
    manifest.write(f"built:      {_dt.datetime.now().isoformat(timespec='seconds')}\n")
    manifest.write(f"commit:     {commit}{' (+ uncommitted changes below)' if dirty else ' (clean tree)'}\n")
    manifest.write(f"files:      {len(files)} ({n_tracked} tracked + {len(unt)} untracked + {len(ext)} extra)\n")
    manifest.write("per folder: " + ', '.join(f"{k} {v}" for k, v in sorted(counts.items())) + "\n")
    manifest.write("excluded:   " + ', '.join(sorted(EXCLUDE_TOP - include)) + "\n")
    if only:
        manifest.write("DELTA:      only the --extra files (--only); the rest of ~/Code_v2 is left as it is\n")
    manifest.write("extract:    tar -xzf " + f"{tag}_sync.tar.gz -C ~/Code_v2/\n")
    if dirty:
        manifest.write("\nuncommitted (git status --porcelain):\n" + '\n'.join(dirty) + '\n')
    manifest_bytes = manifest.getvalue().encode('utf-8')

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{tag}_sync.tar.gz"
    with tarfile.open(out, 'w:gz') as tar:
        info = tarfile.TarInfo('SYNC_MANIFEST.txt')
        info.size = len(manifest_bytes)
        info.mtime = int(_dt.datetime.now().timestamp())
        tar.addfile(info, io.BytesIO(manifest_bytes))
        for f in sorted(files):
            p = ROOT / f
            data = _payload(p)
            info = tarfile.TarInfo(f)
            info.size = len(data)
            info.mtime = int(p.stat().st_mtime)
            info.mode = 0o755 if f.endswith('.sh') else 0o644
            tar.addfile(info, io.BytesIO(data))
    return out, len(files), commit, dirty, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('tag', help='batch/content tag, e.g. exp3b-ladder-v2')
    ap.add_argument('--out', default=str(ROOT), help='output directory (default: repo root)')
    ap.add_argument('--untracked', action='store_true',
                    help='also pack untracked, not-ignored files (uncommitted synthesis work)')
    ap.add_argument('--extra', nargs='*', default=[],
                    help='explicit (possibly git-ignored) files or folders to pack, e.g. results/syn3_so')
    ap.add_argument('--only', action='store_true',
                    help='delta bundle: pack ONLY the --extra files (2026-11-02, synthesis: leaves the RL '
                         "session's code on Snellius untouched)")
    ap.add_argument('--include', nargs='*', default=[],
                    help=f'normally-excluded top-level folders to keep ({sorted(EXCLUDE_TOP)})')
    a = ap.parse_args()
    if a.only and not a.extra:
        raise SystemExit('--only needs --extra files')
    out, n, commit, dirty, counts = build(a.tag, Path(a.out), set(a.include), a.untracked, a.extra, a.only)
    mb = out.stat().st_size / 1048576
    print(f"wrote {out}  ({mb:.2f} MB, {n} files, commit {commit}"
          f"{', DIRTY: ' + str(len(dirty)) + ' uncommitted' if dirty else ', clean'})")
    print("folders: " + ', '.join(f"{k} {v}" for k, v in sorted(counts.items())))
    print(f"on Snellius:  tar -xzf {out.name} -C ~/Code_v2/")


if __name__ == '__main__':
    main()
