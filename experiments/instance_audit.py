"""Instance acceptance audit (2026-10-12): the checks every new instance must pass
before a batch is dispatched on it.

Each problem found in exp3/exp3b/exp4 became a check with a threshold:

  C1  connectivity    no single asset and no PAIR of assets splits the zone set when
                      closed (exp4: ana40 pair (26,33) = 82.7 B/epoch; decision #16
                      had removed single bridges only)                     FAIL
  C2  parameters      every asset fails within the horizon, renovations finish well
                      inside it, the expected number of concurrent renovations is
                      sane (decision #8 keeps it ~3-3.5), flags/scalars present  FAIL/WARN
  C3  single closures closing one asset for one expected renovation costs at most
                      X_HUB times its construction (the hub criterion of decision
                      #16; hubs cost 15-148 B/epoch), and the first-order travel
                      share sits in the target band (decision #16: tcf = 10)     WARN
  C4  risk rule       risk_base_per_asset reproduces the closure-anchored floored
                      rule (decision #15) so abandoning an asset never pays        FAIL
  C5  reference       a plain reactive heuristic (renovate at z >= 0.8) on CRN
      policies        episodes: cost split travel > maintenance > risk, risk share
                      bounded (exp3: 86-94 % risk), no travel spike beyond the sum of
                      the closed assets' single costs (the pair blow-up signature),
                      do-nothing clearly worse than reactive (abandonment is
                      punished), risk in the evaluation tail not dominant       FAIL/WARN
  C6  non-trivial     the perfect-information clairvoyant beats the reactive
      strategy        heuristic by a margin (otherwise the instance has no
                      scheduling problem to learn)                               WARN
  C7  solve time      TAP seconds per step (budget planning)                     WARN

Usage (from the repo root):
  python experiments/instance_audit.py instances/instance_exp3_ana40.json
  python experiments/instance_audit.py --all-exp3 --structural     # C1, C2 only (seconds)
  python experiments/instance_audit.py <inst> --episodes 2 --clairvoyant --clairvoyant-seconds 600
Exit status 1 when any check FAILs. Report: results/_instance_audit/<instance>.json.
Generators call `structural_audit()` and refuse to write an instance that fails C1/C2.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ---- thresholds (each traces to a decision or a measured failure) ------------------
X_HUB_WARN, X_HUB_FAIL = 5.0, 50.0        # closure travel over one renovation / c_ren (hub filter X=5)
TRAVEL_SHARE_BAND = (0.35, 0.75)          # first-order and reactive travel share (decision #16 aims >50 %)
RISK_SHARE_WARN, RISK_SHARE_FAIL = 0.25, 0.50
SPIKE_RATIO = 20.0                        # epoch travel / sum of single-closure costs of the closed assets
SPIKE_MIN_EUR = 1e8                       # ignore spikes below this (TAP noise on tiny closures)
ABANDON_RATIO_WARN = 2.0                  # do-nothing cost / reactive cost (must be clearly > 1)
TAIL_RISK_WARN = 0.30                     # discounted risk in the evaluation tail / total risk
CONCURRENCY_WARN, CONCURRENCY_FAIL_FRAC = 8.0, 0.5    # expected concurrent renovations; FAIL above N/2
GAP_WARN, GAP_FAIL = 0.15, 0.05           # (reactive - clairvoyant) / reactive
TAP_SECONDS_WARN = 1.0
RISK_RULE_TOL = 1e-6


def _status(ok, warn=None):
    if not ok:
        return 'FAIL'
    if warn is not None and not warn:
        return 'WARN'
    return 'PASS'


class Report:
    def __init__(self, instance: str):
        self.instance = instance
        self.checks: list[dict] = []
        self.facts: dict = {}

    def add(self, name, status, value=None, threshold=None, note=''):
        self.checks.append({'check': name, 'status': status, 'value': value,
                            'threshold': threshold, 'note': note})
        return status

    @property
    def worst(self):
        order = {'PASS': 0, 'SKIP': 0, 'WARN': 1, 'FAIL': 2}
        return max((c['status'] for c in self.checks), key=lambda s: order[s], default='PASS')

    def to_dict(self):
        return {'instance': self.instance, 'worst': self.worst, 'checks': self.checks, 'facts': self.facts}

    def print(self):
        print(f'\n=== instance audit: {self.instance}  ->  {self.worst}')
        for c in self.checks:
            v = c['value']
            vs = (f'{v:.4g}' if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))
            print(f"  [{c['status']:4s}] {c['check']:28s} {vs[:40]:40s} {c['note']}")


# ---------------------------------------------------------------------------
# C1 / C2: structural (graph + parameters), seconds, no TAP
# ---------------------------------------------------------------------------

def structural_audit(inst_path, report: Report | None = None, net=None, inst=None) -> Report:
    from env.zone_pairs import n_zone_components, zone_splitting_pairs, _asset_edge_sets
    inst_path = Path(inst_path)
    inst = inst or json.loads(inst_path.read_text())
    rep = report or Report(inst_path.stem)
    if net is None:
        if inst.get('network', 'anaheim') == 'anaheim':
            from env.network import load_anaheim as _load
        else:
            from env.network import load_sioux_falls as _load
        net = _load(n_assets=inst['n_assets'], asset_links=inst.get('asset_links'))
    n = int(inst['n_assets'])

    # C1 connectivity
    base = n_zone_components(net, [])
    sets = _asset_edge_sets(net)
    singles = [i for i, s in enumerate(sets) if n_zone_components(net, s) > base]
    rep.add('C1 single-asset zone cut', _status(not singles), singles,
            'none', 'assets whose closure alone disconnects zones (decision #16 bridges)')
    pairs = zone_splitting_pairs(net)
    rep.add('C1 pair zone cut', _status(not pairs), pairs, 'none',
            'asset pairs whose joint closure splits the zones (exp4 collapse cause)')
    rep.facts['zone_pairs'] = pairs

    # C2 parameters
    dt = float(inst['dt']); years = float(inst['years']); T = int(round(years / dt))
    alpha0 = np.asarray(inst['alpha0'], float); beta = np.asarray(inst['beta'], float)
    d_init = np.asarray(inst.get('d_init', np.zeros(n)), float) if inst.get('d_init') is not None else np.zeros(n)
    d_fail = float(inst.get('d_fail', 1.0))
    mu = np.broadcast_to(np.asarray(inst['mu_h'], float), (n,))
    life_epochs = (d_fail - d_init) / np.maximum(alpha0 / beta * dt, 1e-12)   # expected epochs to first failure
    full_life = d_fail / np.maximum(alpha0 / beta * dt, 1e-12)                 # from new
    ren_epochs = 1.0 / np.maximum(mu * dt, 1e-12)
    rep.facts.update({'T': T, 'first_failure_years': (life_epochs * dt).tolist(),
                      'renovation_epochs': ren_epochs.tolist()})
    rep.add('C2 every asset fails in horizon', _status(bool((life_epochs < T).all())),
            float(life_epochs.max() * dt), f'< {years:.0f} y',
            'max expected years to first failure (an asset that never fails is dead weight)')
    rep.add('C2 renovation duration', _status(bool((ren_epochs <= T / 4).all()), bool((ren_epochs >= 1).all())),
            float(ren_epochs.max()), f'<= T/4 = {T / 4:.0f} epochs',
            'max expected renovation length; WARN if under one epoch')
    conc = float(np.sum(ren_epochs / (full_life + ren_epochs)))
    rep.add('C2 expected concurrency', _status(conc <= CONCURRENCY_FAIL_FRAC * n, conc <= CONCURRENCY_WARN),
            conc, f'<= {CONCURRENCY_WARN} (FAIL > N/2)',
            'sum over assets of renovation epochs / (life + renovation) epochs (decision #8: ~3-3.5)')
    rep.facts['expected_concurrency'] = conc
    missing = [k for k in ('risk_base_per_asset', 'risk_rule') if inst.get(k) is None]
    rep.add('C2 risk rule present', _status(not missing), missing, 'both keys',
            'decision #15 per-asset risk base written by experiments/apply_risk_rule.py')
    tcf = float(inst.get('traffic_cost_factor', 1.0))
    rep.add('C2 traffic cost factor', _status(tcf > 0, tcf >= 5.0), tcf, '>= 5 (decision #16: 10)',
            'daily expansion of the modelled peak hour')
    rep.add('C2 lengths and costs', _status(bool((np.asarray(inst['asset_lengths_m'], float) > 0).all()
                                                and (np.asarray(inst['c_ren'], float) > 0).all())),
            None, '> 0', '')
    return rep


# ---------------------------------------------------------------------------
# C3 / C4: single-closure pricing + risk rule (2N TAP solves)
# ---------------------------------------------------------------------------

def pricing_audit(env, inst, rep: Report) -> tuple[np.ndarray, np.ndarray]:
    from env.mdp import closure_anchored_risk_base, compute_additive_travel_lut
    cfg = env.config
    n = cfg.n_assets
    t0 = time.time()
    ct_ren, ct_res = compute_additive_travel_lut(env)
    rep.facts['single_closure_solve_s'] = (time.time() - t0) / (2 * n)
    dt = float(cfg.dt)
    mu = np.broadcast_to(np.asarray(cfg.mu_h, float), (n,))
    dur = 1.0 / (mu * dt)
    c_ren = np.asarray(cfg.c_ren, float)
    q = ct_ren * dur / c_ren                      # closure travel over one renovation / construction
    rep.facts.update({'single_closure_cost_per_epoch': ct_ren.tolist(), 'q_closure_over_c_ren': q.tolist()})
    worst = int(np.argmax(q))
    rep.add('C3 hub criterion (max q)', _status(float(q.max()) <= X_HUB_FAIL, float(q.max()) <= X_HUB_WARN),
            float(q.max()), f'<= {X_HUB_WARN} (FAIL > {X_HUB_FAIL})',
            f'asset {worst}: closure travel over one renovation / c_ren (decision #16 hub filter)')
    # first-order split over one life cycle per asset: construction once, closure travel for dur epochs,
    # risk none (ideal policy)
    alpha0 = np.asarray(cfg.alpha0, float); beta = np.asarray(cfg.beta, float)
    life = 1.0 / np.maximum(alpha0 / beta * dt, 1e-12)
    travel_rate = np.sum(ct_ren * dur / (life + dur))
    maint_rate = np.sum(c_ren / (life + dur))
    share = travel_rate / max(travel_rate + maint_rate, 1e-9)
    rep.facts['first_order_travel_share'] = float(share)
    rep.add('C3 first-order travel share', _status(True, TRAVEL_SHARE_BAND[0] <= share <= TRAVEL_SHARE_BAND[1]),
            float(share), f'in {TRAVEL_SHARE_BAND}', 'travel / (travel + maintenance) per life cycle, risk-free policy')
    # C4 risk rule reproduction
    if inst.get('risk_base_per_asset') is not None:
        rule = inst.get('risk_rule') or {}
        r, info = closure_anchored_risk_base(env, k_years=float(rule.get('k_years', 4.0)),
                                             floor=rule.get('floor'), single_closure_cost=ct_ren)
        stored = np.asarray(inst['risk_base_per_asset'], float)
        rel = float(np.max(np.abs(stored - r) / np.maximum(r, 1e-9)))
        rep.add('C4 risk rule reproduced', _status(rel <= RISK_RULE_TOL), rel, f'<= {RISK_RULE_TOL}',
                f'max rel. error of stored risk_base_per_asset vs the rule on the current network ({info["n_lifted"]} lifted)')
        # abandonment economics: holding failed K epochs >= one renovation incl. closure
        K = int(info['k_epochs']); S = K * (K + 1) / 2
        hold = stored * np.asarray(cfg.asset_lengths_m, float) * dt * S
        R = np.asarray(info['renovation_cost_incl_closure'], float)
        ratio = float(np.min(hold / np.maximum(R, 1e-9)))
        rep.add('C4 abandonment never pays', _status(ratio >= 1.0 - 1e-6), ratio, '>= 1',
                f'min over assets of (risk of holding failed {K} epochs) / (renovation + closure travel)')
    else:
        rep.add('C4 risk rule reproduced', 'FAIL', None, '', 'no risk_base_per_asset in the instance')
    return ct_ren, ct_res


# ---------------------------------------------------------------------------
# C5 / C6 / C7: reference-policy rollouts on CRN episodes (exact env)
# ---------------------------------------------------------------------------

def _rollout(env, agent, phase, k, seed, horizon, ct_ren, ct_res, on_start=None):
    """One episode of `agent` on `env`: per-epoch cost rows (t, c_travel, c_maint, c_risk,
    additive_estimate) and the discounted totals."""
    from env.mdp import InfraEnv
    env.begin_episode(phase, k, seed)
    if on_start is not None:
        on_start(phase, k, seed, env, horizon)
    s = env.reset()
    gamma = float(env.config.gamma)
    rows = []
    t_solve = 0.0
    for t in range(horizon):
        a = np.asarray(agent.act(s))
        closed = (s.h > 0) | (a == InfraEnv.ACTION_RENOVATE)
        restricted = ((s.ell > 0) | (a == InfraEnv.ACTION_RESTRICT)) & ~closed
        additive = float(ct_ren[closed].sum() + ct_res[restricted].sum())
        t0 = time.time()
        s, c, _done = env.step(s, a)
        t_solve += time.time() - t0
        ct, cm, cr = env.last_cost_breakdown
        rows.append((t, ct, cm, cr, additive, int(((s.d >= env.config.d_fail) & (s.h <= 0)).sum())))
    R = np.array(rows, float)
    disc = gamma ** R[:, 0]
    return {'rows': R, 'disc_total': float(np.sum(disc * R[:, 1:4].sum(1))),
            'disc_travel': float(np.sum(disc * R[:, 1])), 'disc_maint': float(np.sum(disc * R[:, 2])),
            'disc_risk': float(np.sum(disc * R[:, 3])), 'sec_per_step': t_solve / horizon}


def rollout_audit(env, inst, rep: Report, ct_ren, ct_res, n_episodes=2, seed=42,
                  clairvoyant_seconds: float | None = None, tap_gap: float | None = 0.01) -> dict:
    from agents.heuristics import ReactiveAgent
    cfg = env.config
    T = int(cfg.T)
    tail = int(round(float(inst.get('T_tail', 0.0)) / float(cfg.dt)))
    horizon = T + tail
    strict = None
    if tap_gap is not None and hasattr(env.tap_fn, 'set_rel_gap'):
        strict = getattr(env.tap_fn, 'rel_gap_tol', None)
        env.tap_fn.set_rel_gap(float(tap_gap))
    agents = {
        'reactive': ReactiveAgent(threshold=0.8, env_config=cfg),
        'do_nothing': ReactiveAgent(threshold=10.0, env_config=cfg),
    }
    out = {}
    try:
        for name, ag in agents.items():
            eps = [_rollout(env, ag, 'audit', k, seed, horizon, ct_ren, ct_res) for k in range(n_episodes)]
            out[name] = eps
        if clairvoyant_seconds:
            from agents.clairvoyant import ClairvoyantAgent
            # Warm-started from the same reactive heuristic, so the clairvoyant plan is
            # never worse than reactive (its cost is clamped to the best start) and the
            # gap measures what perfect information + coordination add on top. A short
            # budget UNDER-states the gap (BCD stops early): raise --clairvoyant-seconds
            # before reading a small gap as "trivial instance".
            cl = ClairvoyantAgent(use_dp=True, time_budget_s=float(clairvoyant_seconds),
                                  warm_start_spec={'agent_type': 'reactive',
                                                   'extra': {'threshold': 0.8}})
            out['clairvoyant'] = [_rollout(env, cl, 'audit', k, seed, horizon, ct_ren, ct_res,
                                           on_start=cl.on_episode_start) for k in range(n_episodes)]
    finally:
        if strict is not None:
            env.tap_fn.set_rel_gap(float(strict))

    def _mean(key, eps):
        return float(np.mean([e[key] for e in eps]))

    rx = out['reactive']
    tot = _mean('disc_total', rx)
    tr, ma, rk = _mean('disc_travel', rx), _mean('disc_maint', rx), _mean('disc_risk', rx)
    shares = (tr / tot, ma / tot, rk / tot)
    rep.facts['reactive'] = {'disc_total': tot, 'shares_travel_maint_risk': shares,
                             'failed_asset_epochs_per_ep': float(np.mean([e['rows'][:, 5].sum() for e in rx]))}
    rep.add('C5 reactive cost ordering', _status(True, shares[0] >= shares[1] >= shares[2]),
            tuple(round(x, 3) for x in shares), 'travel >= maintenance >= risk',
            f'discounted shares over {n_episodes} CRN episodes, reactive renovate-at-0.8')
    rep.add('C5 reactive risk share', _status(shares[2] <= RISK_SHARE_FAIL, shares[2] <= RISK_SHARE_WARN),
            float(shares[2]), f'<= {RISK_SHARE_WARN} (FAIL > {RISK_SHARE_FAIL})', '')
    # travel spikes: epoch travel far above the additive estimate from the closed assets' single costs
    spikes = []
    for e_i, e in enumerate(rx):
        R = e['rows']
        ratio = R[:, 1] / np.maximum(R[:, 4], 1.0)
        bad = np.flatnonzero((ratio > SPIKE_RATIO) & (R[:, 1] > SPIKE_MIN_EUR))
        spikes += [(e_i, int(t), float(R[t, 1]), float(ratio[t])) for t in bad]
    worst = max(spikes, key=lambda s: s[2]) if spikes else None
    rep.add('C5 travel spikes (synergy)', _status(not spikes), len(spikes),
            f'0 epochs with travel > {SPIKE_RATIO:.0f}x the closed assets\' single costs',
            (f'worst: episode {worst[0]} epoch {worst[1]} {worst[2] / 1e9:.1f} B/epoch, {worst[3]:.0f}x additive'
             if worst else 'no catastrophic closure combination met'))
    rep.facts['travel_spikes'] = spikes[:50]
    # abandonment is punished
    dn = _mean('disc_total', out['do_nothing'])
    rep.add('C5 do-nothing / reactive', _status(dn > tot, dn / tot >= ABANDON_RATIO_WARN), float(dn / tot),
            f'>= {ABANDON_RATIO_WARN}', f'do-nothing {dn / 1e9:.2f} B vs reactive {tot / 1e9:.2f} B (discounted)')
    # tail dominance
    tail_risk = []
    for e in rx:
        R = e['rows']; disc = float(cfg.gamma) ** R[:, 0]
        tot_r = float(np.sum(disc * R[:, 3])); tl = float(np.sum((disc * R[:, 3])[R[:, 0] >= T]))
        tail_risk.append(tl / tot_r if tot_r > 0 else 0.0)
    tail_share = float(np.mean(tail_risk))
    rep.add('C5 tail risk share', _status(True, tail_share <= TAIL_RISK_WARN or rk / tot < 0.05), tail_share,
            f'<= {TAIL_RISK_WARN}', f'risk accrued in the {tail}-epoch evaluation tail / total risk (reactive)')
    # C6 non-trivial strategy
    if 'clairvoyant' in out:
        cv = _mean('disc_total', out['clairvoyant'])
        gap = (tot - cv) / tot
        rep.facts['clairvoyant'] = {'disc_total': cv, 'gap_vs_reactive': gap,
                                    'shares_travel_maint_risk': (_mean('disc_travel', out['clairvoyant']) / cv,
                                                                 _mean('disc_maint', out['clairvoyant']) / cv,
                                                                 _mean('disc_risk', out['clairvoyant']) / cv)}
        rep.add('C6 clairvoyant gap', _status(gap >= GAP_FAIL, gap >= GAP_WARN), float(gap),
                f'>= {GAP_WARN} (FAIL < {GAP_FAIL})',
                f'(reactive - clairvoyant) / reactive on the same {n_episodes} CRN episodes; '
                f'clairvoyant {cv / 1e9:.2f} B ({clairvoyant_seconds:.0f} s per episode)')
    else:
        rep.add('C6 clairvoyant gap', 'SKIP', None, '', 'run with --clairvoyant')
    # C7 solve time
    sps = float(np.mean([e['sec_per_step'] for e in rx]))
    rep.add('C7 TAP seconds per step', _status(True, sps <= TAP_SECONDS_WARN), sps, f'<= {TAP_SECONDS_WARN}',
            f'at rel. gap {tap_gap}; an episode of {horizon} epochs takes {sps * horizon / 60:.1f} min')
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def audit(inst_path, *, structural_only=False, n_episodes=2, seed=42, clairvoyant_seconds=None,
          tap_gap=0.01, tap_backend='fast', out_dir=None, verbose=True) -> Report:
    inst_path = Path(inst_path)
    inst = json.loads(inst_path.read_text())
    rep = Report(inst_path.stem)
    if structural_only:
        structural_audit(inst_path, rep, inst=inst)
    else:
        from experiments.apply_risk_rule import build_env
        env, _ = build_env(inst_path, tap_backend=tap_backend)
        structural_audit(inst_path, rep, net=env.network, inst=inst)
        ct_ren, ct_res = pricing_audit(env, inst, rep)
        if n_episodes > 0:
            rollout_audit(env, inst, rep, ct_ren, ct_res, n_episodes=n_episodes, seed=seed,
                          clairvoyant_seconds=clairvoyant_seconds, tap_gap=tap_gap)
    if verbose:
        rep.print()
    out_dir = Path(out_dir) if out_dir else _ROOT / 'results' / '_instance_audit'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'{inst_path.stem}.json').write_text(json.dumps(rep.to_dict(), indent=1, default=str))
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('instances', nargs='*', help='instance JSON files')
    ap.add_argument('--all-exp3', action='store_true', help='the eight instances/instance_exp3_*.json')
    ap.add_argument('--structural', action='store_true', help='C1 + C2 only (no TAP, seconds)')
    ap.add_argument('--episodes', type=int, default=2, help='CRN episodes per reference policy (0 = skip C5-C7)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--clairvoyant', action='store_true', help='also run the DP/BCD clairvoyant (C6)')
    ap.add_argument('--clairvoyant-seconds', type=float, default=600.0, help='time budget per episode')
    ap.add_argument('--tap-gap', type=float, default=0.01, help='TAP rel. gap for the rollouts (training tolerance)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    paths = [Path(p) for p in a.instances]
    if a.all_exp3:
        paths += sorted((_ROOT / 'instances').glob('instance_exp3_*.json'))
    if not paths:
        ap.error('give instance files or --all-exp3')
    worst = 'PASS'
    for p in paths:
        rep = audit(p, structural_only=a.structural, n_episodes=a.episodes, seed=a.seed,
                    clairvoyant_seconds=(a.clairvoyant_seconds if a.clairvoyant else None),
                    tap_gap=a.tap_gap, out_dir=a.out)
        if rep.worst == 'FAIL':
            worst = 'FAIL'
    sys.exit(1 if worst == 'FAIL' else 0)


if __name__ == '__main__':
    main()
