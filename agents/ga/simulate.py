"""Vectorized batch plan simulator — the GA's fitness hot path (DESIGN.md §2.2).

Rolls B intended plans (genomes) through S scenarios simultaneously as
(B, S, N)-shaped array operations per epoch, mirroring the environment's
semantics op-for-op:

* feasibility projection of intended genes onto the realized per-scenario state
  (infeasible -> ACTION_NONE), exactly as ``clairvoyant.simulate_intended`` and
  the evaluation harness require;
* pre-decision maintenance + risk costs (``InfraEnv.maint_risk_cost``);
* post-decision state (``InfraEnv.post_decision_state``);
* closure pattern kappa of the post-decision state (``travel_model.closure_config``);
* the stochastic transition (``InfraEnv.stochastic_transition``): Gamma
  degradation + Wiener renovation progress, or the markov chain (uniform /
  escalating hazard, deterministic drift or geometric completion), with the
  completion resets and the n_fail update, fed from the noise bank.

Faithfulness to ``env.step`` is regression-tested in tests/test_ga.py for both
dynamics families.

Travel costs are *not* computed here. The simulator returns, per individual,
the discounted maint+risk sum plus the sparse pattern-weight vector
w(kappa) = sum of gamma^k over the (scenario, epoch) instances where the
pattern occurs — the PLBE evaluator turns those into exact-or-estimated travel
via the global pattern cache. All-nominal instances are skipped outright
(their travel is exactly 0).

Per-asset attribution scores (discounted maint+risk exactly; travel via the F1
single-closure marginals, used ONLY to split a pattern's cost among the closed
assets for operator site biasing) are accumulated as a free by-product.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from env.mdp import InfraEnv, State
from agents.ga.patterns import PatternTable

_NONE = InfraEnv.ACTION_NONE
_REPAIR = InfraEnv.ACTION_REPAIR
_RENOVATE = InfraEnv.ACTION_RENOVATE
_RESTRICT = InfraEnv.ACTION_RESTRICT


@dataclass
class SimResult:
    """Raw (un-normalized) sums over the simulated scenario slice.

    mr_sum       (B,)  sum over scenarios of the discounted maint+risk cost
    pattern_w    list of B dicts {pattern id: sum of gamma^k over instances}
                 (all-nominal pattern excluded — its travel is exactly 0)
    attr_sum     (B, N) per-asset attribution: discounted maint+risk (exact)
                 + discounted F1-marginal travel, summed over scenarios
    n_scen       number of scenarios simulated (the slice width)
    """
    mr_sum: np.ndarray
    pattern_w: list
    attr_sum: np.ndarray
    n_scen: int


def simulate_batch(
    genomes: np.ndarray,
    root: State,
    bank,
    lo: int,
    hi: int,
    cfg,
    table: PatternTable,
    f1_lut: tuple[np.ndarray, np.ndarray],
) -> SimResult:
    """Simulate genomes (B, H, N) over the bank's scenarios [lo, hi) from ``root``.

    ``cfg`` is the EnvConfig; ``bank`` any agents.ga.scenarios bank (its
    ``dyn`` selects the transition family); ``f1_lut`` = (ct_ren, ct_res)
    additive marginals used for attribution only. Discounting is gamma^k
    relative to the round's root epoch (a common gamma^t0 prefactor cannot
    change rankings).
    """
    genomes = np.asarray(genomes)
    B, H, N = genomes.shape
    if H != bank.horizon:
        raise ValueError(f"genome horizon {H} != bank horizon {bank.horizon}")
    dyn = bank.dyn
    sl = bank.slices(lo, hi)
    S = hi - lo
    ct_ren, ct_res = f1_lut

    c_ren = np.asarray(cfg.c_ren, dtype=float)
    c_rep = np.asarray(cfg.c_rep, dtype=float)
    risk_unit = cfg.risk_rate() * np.asarray(cfg.asset_lengths_m, dtype=float) * cfg.dt
    allow_repair = bool(cfg.allow_repair)
    allow_restrict = bool(cfg.allow_restrict)
    d_fail = float(cfg.d_fail)
    delta = float(cfg.delta_repair)
    gamma = float(cfg.gamma)
    markov = dyn.kind == 'markov'
    inv_K = 1.0 / dyn.K if markov else 0.0

    # State arrays (B, S, N), broadcast from the shared root.
    d = np.broadcast_to(root.d, (B, S, N)).copy()
    h = np.broadcast_to(root.h, (B, S, N)).copy()
    ell = np.broadcast_to(root.ell, (B, S, N)).copy()
    r = np.broadcast_to(root.r, (B, S, N)).copy()
    nf = np.broadcast_to(root.n_fail, (B, S, N)).copy()

    mr_sum = np.zeros(B)
    attr_sum = np.zeros((B, N))
    # Batch-local sparse pattern accumulation (mapped to global ids at the end).
    local_ids: dict[bytes, int] = {}
    local_rows: list[np.ndarray] = []
    W = np.zeros((B, 64))                                # grown on demand
    b_of_inst = np.repeat(np.arange(B), S)               # (B*S,)

    disc = 1.0
    for k in range(H):
        a = np.broadcast_to(genomes[:, k, :][:, None, :], (B, S, N)).copy()

        # --- feasibility projection (InfraEnv.feasible_actions rules) ---
        under_ren = h > 0.0
        bad_repair = (a == _REPAIR) & (under_ren | (r != 0) | (not allow_repair))
        bad_renovate = (a == _RENOVATE) & under_ren
        bad_restrict = (a == _RESTRICT) & (under_ren | (ell != 0) | (not allow_restrict))
        a[bad_repair | bad_renovate | bad_restrict] = _NONE

        ren = a == _RENOVATE
        rep = a == _REPAIR
        res = a == _RESTRICT

        # --- pre-decision cost (InfraEnv.maint_risk_cost) ---
        failed_pre = (d >= d_fail) & (h == 0.0)
        maint_pa = c_ren * ren + c_rep * rep                       # (B, S, N)
        risk_pa = risk_unit * nf * failed_pre
        mr_sum += disc * (maint_pa + risk_pa).sum(axis=(1, 2))
        attr_sum += disc * (maint_pa + risk_pa).sum(axis=1)

        # --- post-decision state (InfraEnv.post_decision_state) ---
        h_post = np.where(ren, 1.0, h)
        d_post = np.where(rep, np.maximum(0.0, d - delta), d)
        r_post = np.where(rep, 1.0, r)
        ell_post = np.where(res, 1.0, ell)

        # --- closure pattern of s_post (travel_model.closure_config) ---
        renov = h_post > 0.0
        restr = ell_post > 0.0
        kappa = np.where(renov, 2, np.where(restr, 1, 0)).astype(np.uint8)
        attr_sum += disc * (np.where(renov, ct_ren, 0.0)
                            + np.where(restr & ~renov, ct_res, 0.0)).sum(axis=1)

        flat = kappa.reshape(B * S, N)
        active = flat.any(axis=1)
        if active.any():
            uniq, inv = np.unique(flat[active], axis=0, return_inverse=True)
            inv = np.asarray(inv).reshape(-1)   # numpy 2.x shape-compat
            lids = np.empty(len(uniq), dtype=np.int64)
            for j, row in enumerate(uniq):
                key = row.tobytes()
                lid = local_ids.get(key)
                if lid is None:
                    lid = len(local_rows)
                    local_ids[key] = lid
                    local_rows.append(row)
                lids[j] = lid
            if len(local_rows) > W.shape[1]:
                grown = np.zeros((B, max(2 * W.shape[1], len(local_rows))))
                grown[:, :W.shape[1]] = W
                W = grown
            np.add.at(W, (b_of_inst[active], lids[inv]), disc)

        # --- stochastic transition (InfraEnv.stochastic_transition) ---
        if markov:
            pc = dyn.markov_pc(d_post, ell_post)
            adv = sl.u[:, k, :][None, :, :] < pc
            d_new = np.minimum(1.0, d_post + adv * inv_K)
            d_new = np.where(d_new >= 1.0 - 1e-9, 1.0, d_new)       # absorbing snap
        else:
            incr = np.where(ell_post > 0.0,
                            sl.incr1[:, k, :][None, :, :],
                            sl.incr0[:, k, :][None, :, :])
            d_new = np.minimum(1.0, d_post + incr)
        d_new = np.where(h_post > 0.0, d_post, d_new)   # frozen under renovation
        if not markov or dyn.wiener_ren:
            wiener = -dyn.mu_dt + dyn.sig_sqdt * sl.eps[:, k, :]      # (S, N)
            h_new = np.where(h_post > 0.0, h_post + wiener[None, :, :], h_post)
        elif dyn.geometric_ren:
            done = ndtr(sl.eps[:, k, :]) < dyn.q_geo                  # (S, N)
            h_new = np.where((h_post > 0.0) & done[None, :, :], 0.0, h_post)
        else:
            h_new = np.where(h_post > 0.0, h_post - dyn.mu_dt, h_post)
        completed = (h_post > 0.0) & (h_new <= 0.0)
        d_new = np.where(completed, 0.0, d_new)
        ell_new = np.where(completed, 0.0, ell_post)
        r_new = np.where(completed, 0.0, r_post)
        h_new = np.where(h_new <= 0.0, 0.0, h_new)
        still_failed = (d_new >= d_fail) & (h_new == 0.0)
        nf_new = np.where(still_failed, nf + 1.0, 0.0)

        d, h, ell, r, nf = d_new, h_new, ell_new, r_new, nf_new
        disc *= gamma

    # Map batch-local pattern ids to global table ids; emit per-individual dicts.
    if local_rows:
        gid_of_lid = np.array([table.id_for(row) for row in local_rows])
        pattern_w = []
        for b in range(B):
            nz = np.nonzero(W[b, :len(local_rows)])[0]
            pattern_w.append({int(gid_of_lid[l]): float(W[b, l]) for l in nz})
    else:
        pattern_w = [{} for _ in range(B)]

    return SimResult(mr_sum=mr_sum, pattern_w=pattern_w,
                     attr_sum=attr_sum, n_scen=S)


def closure_trajectory(env: InfraEnv, root: State, genome: np.ndarray,
                       u: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """(H, N) uint8 closure classes realized by one intended plan under one
    deterministic noise path, using the env's own pure methods (any dynamics).
    Used by the constructive seed to price a partial plan's patterns."""
    from env.travel_model import closure_config
    H, N = genome.shape
    state = root.copy()
    idx = np.arange(N)
    out = np.zeros((H, N), dtype=np.uint8)
    for t in range(H):
        a = genome[t].astype(int)
        feas = env.feasible_actions(state)
        a = np.where(feas[idx, a], a, _NONE)
        s_post = env.post_decision_state(state, a, check=False)
        out[t] = closure_config(s_post)
        state, _ = env.stochastic_transition(s_post, t + 1, (u[t], eps[t]))
        state.t = t + 1
    return out
