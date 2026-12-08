"""Is the zone-cut guard a no-op on the Bcn instances? Counts asset pairs and triples whose joint closure splits
the zone set (2026-12-08). A guard can only bind on a closed set containing such a pair or triple (or larger)."""
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from env.network import load_network          # noqa: E402
from agents.heuristics import ZoneCutGuard     # noqa: E402

for inst in sys.argv[1:]:
    d = json.loads((ROOT / 'instances' / f'instance_{inst}.json').read_text())
    net = load_network(d['network'], n_assets=d['n_assets'], asset_links=d.get('asset_links'))
    g = ZoneCutGuard(net)
    t0 = time.time()
    N = d['n_assets']
    singles = [i for i in range(N) if g.splits([i])]
    pairs = [p for p in itertools.combinations(range(N), 2) if g.splits(list(p))]
    triples = sum(g.splits(list(t)) for t in itertools.combinations(range(N), 3)) if N <= 80 else None
    print(f'{inst}: N={N} cutting singles {len(singles)}, pairs {len(pairs)}, triples {triples} '
          f'({time.time() - t0:.0f}s)', flush=True)
