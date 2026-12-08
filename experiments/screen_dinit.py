"""d_init screen for the Bcn instances (decision #35, 2026-12-08): the Bcn20 (bcnmixed20g) procedure, made repeatable.

Port of the scratch screen that selected bcnmixed20g candidate 49 (RL Paper notes/bcn_gamma_2026-11-12/scripts/
bg_screen.py, note bcn-gamma-safereactive-2026-11-12.md). Same procedure, so Bcn20/40/80 are comparable:

  stage 1 (this script, `run` / `merge`): N_CAND candidate d_init vectors, every asset iid uniform on [0, 1) (numpy
      default_rng(CAND_SEED), 500 candidates, seed 0 for Bcn20); each rolled out N_ROLL times (10 for Bcn20) under
      SafeReactive = the repo ReactiveAgent(threshold 1.0) + the zone-cut guard, exact traffic (Algorithm B, strict
      gap) and the additive (no-secondary-effects) travel of the same trajectory; phase 'bg_screen', seed 42.
      Ranking statistic: exact / additive total cost (closure coupling under the untuned policy).
  stage 2 (configs/gen_paper_exp.py --screen-floors): the top 3 by exact / additive get a DP/BCD floor and
      SafeReactive on test episodes 0-2; the instance takes the candidate with the highest floor-vs-SafeReactive
      ratio of means (Bcn20: Robbert chose 49 at 1.94x over 86 at 1.95x, a 0.01x difference; recorded as such).

Usage (repo root):
  python -P experiments/screen_dinit.py run instances/instance_bcnmixed40g.json results/_screen/bcn40g_part0.json \\
         --n-cand 500 --n-roll 10 --workers 128 --chunk 0 --n-chunks 1
  python -P experiments/screen_dinit.py merge results/_screen/bcn40g_part*.json --out results/_screen/bcn40g.json
  python -P experiments/screen_dinit.py top results/_screen/bcn40g.json --k 10
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

PHASE, SEED = 'bg_screen', 42
_W: dict = {}


def _init(inst_p: str, rel_gap):
    from experiments.apply_risk_rule import build_env
    from env.mdp import compute_additive_travel_lut
    from agents.heuristics import ReactiveAgent, attach_zone_guard, zone_guard_for
    env, inst = build_env(Path(inst_p), tap_backend='algb')
    if rel_gap is not None and hasattr(env.tap_fn, 'set_rel_gap'):
        env.tap_fn.set_rel_gap(float(rel_gap))
    if zone_guard_for(env.network) is None:
        raise SystemExit('instance must set heuristic_safeguard = zone_cut')
    ct_ren, ct_res = compute_additive_travel_lut(env)
    agent = attach_zone_guard(ReactiveAgent(threshold=1.0, env_config=env.config), env.network)
    _W.update(env=env, inst=inst, ct_ren=np.asarray(ct_ren), ct_res=np.asarray(ct_res), agent=agent,
              guard=zone_guard_for(env.network))


def _rollout(task):
    cand, d, k = task
    env, inst, agent, g = _W['env'], _W['inst'], _W['agent'], _W['guard']
    object.__setattr__(env.config, 'd_init', np.asarray(d, dtype=float))
    cfg = env.config
    T = int(cfg.T)
    horizon = T + int(round(float(inst.get('T_tail', 0.0)) / float(cfg.dt)))
    w = (float(inst.get('gamma', 0.97)) ** float(inst.get('dt', 0.5))) ** np.arange(horizon)
    env.begin_episode(PHASE, k, base_seed=SEED)
    s = env.reset()
    d0 = g.deferrals
    tot = np.zeros(3); add_tr = 0.0; ongoing = np.zeros(horizon); grid = 0; nren = 0
    t0 = time.time()
    for t in range(horizon):
        a = np.asarray(agent.act(s))
        sp = env.post_decision_state(s, a, check=False)
        h = np.asarray(sp.h) > 0
        ell = (np.asarray(sp.ell) > 0) & ~h
        K = np.flatnonzero(h)
        ongoing[t] = len(K)
        add_tr += w[t] * (_W['ct_ren'][h].sum() + _W['ct_res'][ell].sum())
        if len(K) > 1:
            grid += int(g.splits(K.tolist()))
        nren += int((a == 2).sum())
        s, _c, _ = env.step(s, a)
        tot += w[t] * np.asarray(env.last_cost_breakdown, float)
    return {'cand': cand, 'episode': k, 'exact': float(tot.sum()), 'travel': float(tot[0]), 'maint': float(tot[1]),
            'risk': float(tot[2]), 'additive': float(add_tr + tot[1] + tot[2]), 'travel_add': float(add_tr),
            'ongoing_T': float(ongoing[:T].mean()), 'ongoing_all': float(ongoing.mean()),
            'ongoing_max': int(ongoing.max()), 'deferrals': int(g.deferrals - d0), 'gridlock_steps': grid,
            'n_ren': nren, 'seconds': time.time() - t0}


def summarise(res: dict) -> dict:
    for cd in res['candidates']:
        e = cd['episodes']
        if not e:
            continue
        f = lambda k: float(np.mean([x[k] for x in e]))                                   # noqa: E731
        sd = lambda k: float(np.std([x[k] for x in e], ddof=1)) if len(e) > 1 else float('nan')  # noqa: E731
        cd['summary'] = {'n': len(e), 'exact_mean': f('exact'), 'exact_std': sd('exact'), 'add_mean': f('additive'),
                         'add_std': sd('additive'), 'ratio_total': f('exact') / f('additive'),
                         'ratio_travel': f('travel') / f('travel_add'),
                         'ratio_median': float(np.median([x['exact'] / x['additive'] for x in e])),
                         'ongoing_T': f('ongoing_T'), 'ongoing_all': f('ongoing_all'), 'deferrals': f('deferrals'),
                         'gridlock_eps': int(sum(x['gridlock_steps'] > 0 for x in e)), 'risk_mean': f('risk'),
                         'travel_mean': f('travel'), 'maint_mean': f('maint'), 'seconds': f('seconds')}
    return res


def load(p: Path) -> dict:
    raw = gzip.open(p).read() if p.suffix == '.gz' else p.read_bytes()
    return json.loads(raw)


def cmd_run(a) -> None:
    import multiprocessing as mp
    n = json.loads(Path(a.instance).read_text())['n_assets']
    cands = np.random.default_rng(a.cand_seed).uniform(0.0, 1.0, size=(a.n_cand, n))   # = bg_screen.py
    mine = [c for c in range(a.n_cand) if c % a.n_chunks == a.chunk]
    tasks = [(c, cands[c].tolist(), k) for k in range(a.n_roll) for c in mine]          # episode-major
    res = {'instance': a.instance, 'policy': 'SafeReactive (repo ReactiveAgent d = 1.0 + ZoneCutGuard)',
           'phase': PHASE, 'seed': SEED, 'n_roll': a.n_roll, 'n_cand': a.n_cand, 'cand_seed': a.cand_seed,
           'rel_gap': a.rel_gap, 'chunk': [a.chunk, a.n_chunks],
           'candidates': [{'cand': c, 'd_init': cands[c].tolist(), 'episodes': []} for c in range(a.n_cand)]}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); done = 0
    with mp.get_context('spawn').Pool(a.workers, initializer=_init, initargs=(a.instance, a.rel_gap)) as pool:
        for r in pool.imap_unordered(_rollout, tasks, chunksize=1):
            res['candidates'][r['cand']]['episodes'].append(r); done += 1
            if done % max(1, a.workers) == 0 or done == len(tasks):
                res['elapsed_s'] = time.time() - t0
                out.write_text(json.dumps(summarise(res)))
                print(f'{done}/{len(tasks)} rollouts, {time.time() - t0:.0f}s', flush=True)
    out.write_text(json.dumps(summarise(res)))


def cmd_merge(a) -> None:
    parts = [load(Path(p)) for p in a.parts]
    res = parts[0]
    for p in parts[1:]:
        for c, cp in zip(res['candidates'], p['candidates']):
            assert c['cand'] == cp['cand'] and np.allclose(c['d_init'], cp['d_init']), 'parts from different screens'
            c['episodes'] += cp['episodes']
    res.pop('chunk', None)
    Path(a.out).write_text(json.dumps(summarise(res)))
    n = sum(len(c['episodes']) for c in res['candidates'])
    print(f'merged {len(parts)} parts: {n} rollouts -> {a.out}')


def ranked(res: dict) -> list[dict]:
    full = [c for c in res['candidates'] if c.get('summary', {}).get('n', 0) >= res['n_roll']]
    return sorted(full, key=lambda c: (-c['summary']['ratio_total'], c['cand']))


def cmd_top(a) -> None:
    res = load(Path(a.screen))
    S = [c['summary'] for c in res['candidates'] if 'summary' in c]
    print(f"{len(S)} candidates screened; median s/rollout {np.median([s['seconds'] for s in S]):.0f}; "
          f"gridlock episodes {sum(s['gridlock_eps'] for s in S)}")
    for c in ranked(res)[:a.k]:
        s = c['summary']
        print(f"  cand {c['cand']:3d}: exact {s['exact_mean'] / 1e9:.3f} B, additive {s['add_mean'] / 1e9:.3f} B, "
              f"ratio {s['ratio_total']:.3f}, ongoing {s['ongoing_all']:.2f}, deferrals {s['deferrals']:.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('instance'); r.add_argument('out')
    r.add_argument('--n-cand', type=int, default=500); r.add_argument('--n-roll', type=int, default=10)
    r.add_argument('--workers', type=int, default=16); r.add_argument('--cand-seed', type=int, default=0)
    r.add_argument('--rel-gap', type=float, default=None)
    r.add_argument('--chunk', type=int, default=0); r.add_argument('--n-chunks', type=int, default=1)
    m = sub.add_parser('merge')
    m.add_argument('parts', nargs='+'); m.add_argument('--out', required=True)
    t = sub.add_parser('top')
    t.add_argument('screen'); t.add_argument('--k', type=int, default=10)
    a = ap.parse_args()
    {'run': cmd_run, 'merge': cmd_merge, 'top': cmd_top}[a.cmd](a)


if __name__ == '__main__':
    main()
