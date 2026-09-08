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


def _payload(path: Path) -> bytes:
    data = path.read_bytes()
    suffix = path.suffix.lower() or path.name
    if suffix in TEXT_EXT and b'\r\n' in data:
        data = data.replace(b'\r\n', b'\n')
    return data


def build(tag: str, out_dir: Path, include: set[str]) -> Path:
    files = tracked_files(include)
    commit = _git('rev-parse', '--short', 'HEAD').strip()
    dirty = [ln for ln in _git('status', '--porcelain').splitlines() if ln.strip()]
    counts = Counter(f.split('/', 1)[0] if '/' in f else '(root)' for f in files)
    manifest = io.StringIO()
    manifest.write(f"sync tag:   {tag}\n")
    manifest.write(f"built:      {_dt.datetime.now().isoformat(timespec='seconds')}\n")
    manifest.write(f"commit:     {commit}{' (+ uncommitted changes below)' if dirty else ' (clean tree)'}\n")
    manifest.write(f"files:      {len(files)}\n")
    manifest.write("per folder: " + ', '.join(f"{k} {v}" for k, v in sorted(counts.items())) + "\n")
    manifest.write("excluded:   " + ', '.join(sorted(EXCLUDE_TOP - include)) + "\n")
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
    ap.add_argument('--include', nargs='*', default=[],
                    help=f'normally-excluded top-level folders to keep ({sorted(EXCLUDE_TOP)})')
    a = ap.parse_args()
    out, n, commit, dirty, counts = build(a.tag, Path(a.out), set(a.include))
    mb = out.stat().st_size / 1048576
    print(f"wrote {out}  ({mb:.2f} MB, {n} files, commit {commit}"
          f"{', DIRTY: ' + str(len(dirty)) + ' uncommitted' if dirty else ', clean'})")
    print("folders: " + ', '.join(f"{k} {v}" for k, v in sorted(counts.items())))
    print(f"on Snellius:  tar -xzf {out.name} -C ~/Code_v2/")


if __name__ == '__main__':
    main()
