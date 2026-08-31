"""Deep Controlled Learning training loop (approximate policy iteration).

Runs `n_rounds` of: (1) collect a fresh ON-POLICY dataset under the current
policy (warm-up L steps, then label visited states with the rollout-improvement
oracle and step forward under the label); (2) train the classifier from scratch;
(3) the trained classifier becomes the base/rollout policy for the next round.

Mirrors PPOTrainer: dispatched from `build_experiment`, owns the loop, exposes
`train` / `evaluate` / checkpoint hooks with the same signatures `run.py` expects.
The optional truncated-rollout VFA bootstrap (DCL's compute shortcut, active only
when `rollout_horizon` is set) is owned here and passed to the oracle.
"""
from __future__ import annotations

import math
import os
import json
import shutil
import time
from dataclasses import dataclass

import numpy as np

try:
    from tqdm import tqdm
except ImportError:                       # progress bar is cosmetic; degrade gracefully
    def tqdm(iterable=None, **kwargs):
        if iterable is not None:
            return iterable

        class _Null:
            def update(self, *a, **k): pass
            def __enter__(self): return self
            def __exit__(self, *a): return False
        return _Null()

from env.mdp import InfraEnv


# ---------------------------------------------------------------------------
# Module-level collection helpers (top-level so they pickle for `spawn` workers)
# ---------------------------------------------------------------------------

def _init_worker():
    """Pin BLAS/OpenMP/torch to a single thread inside each collection worker, so
    the parallelism stays at the PROCESS layer (one layer at a time, .claude/CLAUDE.md §8
    rule 4). Without this, 16 worker processes each running multi-threaded xgboost
    `predict` (the round>=1 base policy) would oversubscribe the 16 cores."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _collect_one_episode(agent, env, oracle, value_fn, round_idx, global_ep,
                         n_collect, eval_length, gamma, base_seed):
    """Collect one on-policy episode: label `n_collect` states (starting at t=0)
    with the rollout oracle and step forward under the label. Returns
    (states, labels, vf_states, vf_targets). Keyed on (base_seed, GLOBAL episode
    index) so the result is independent of worker assignment AND of how each
    worker's env was constructed.

    No burn-in: this is a finite-horizon MDP, so labelling starts at t=0 to cover
    the full horizon the deployed classifier sees (see
    docs/dcl_faithful_vs_hybrid.md)."""
    env.begin_episode("dcl_collect", round_idx * 1_000_000 + global_ep, base_seed)
    s = env.reset()
    t = 0

    states, labels, ep_states, ep_costs = [], [], [], []
    for _ in range(n_collect):
        if t >= eval_length:
            break
        label = oracle.act(s)
        states.append(s.copy())
        labels.append(label.copy())
        ep_states.append(s.copy())
        s, cost, _ = env.step(s, label)
        ep_costs.append(cost)
        t += 1

    vf_states, vf_targets = [], []
    if value_fn is not None and ep_states:
        # n-step return-to-go under the improved policy; bootstrap with the VFA
        # when we stopped before the horizon end, else 0 at the end.
        G = 0.0 if t >= eval_length else float(value_fn.predict([s])[0])
        for st, c in zip(reversed(ep_states), reversed(ep_costs)):
            G = c + gamma * G
            vf_states.append(st)
            vf_targets.append(G)
    return states, labels, vf_states, vf_targets


def _run_dcl_collect_episode(args):
    """Worker entry: reconstruct env + oracle from the pickled agent, then collect
    one episode. Module-level for `spawn` pickling (mirrors `_run_train_episode`).
    Returns (states, labels, vf_states, vf_targets, surrogate_delta_or_None)."""
    (agent, env_config, network, tap_backend, base_seed, round_idx, global_ep,
     dcl_cfg, value_fn, n_collect, eval_length, gamma, travel_surrogate) = args
    from env.tap import make_tap
    env = InfraEnv(network, make_tap(network, backend=tap_backend), env_config,
                   rng_seed=base_seed)
    # Point the policy at this worker's fresh env so the oracle's rollouts and the
    # warm-up share one (config-identical) env instance.
    agent.policy.env = env
    agent.policy.cfg = env.config
    agent.policy.set_predict_threads(1)        # avoid xgboost thread oversubscription
    if travel_surrogate is not None:
        # Frozen snapshot (counters cleared by __getstate__): rebind the exact
        # solver to THIS worker's env/TAP and harvest its exact step solves.
        from env.travel_model import ExactTravel, make_label_sink
        travel_surrogate.attach_exact(ExactTravel.from_env(env))
        env.set_travel_label_sink(make_label_sink(travel_surrogate))
    oracle = agent.policy.make_oracle(agent, dcl_cfg, base_seed + round_idx, value_fn,
                                      travel_model=travel_surrogate)
    st, lb, vs, vt = _collect_one_episode(agent, env, oracle, value_fn, round_idx,
                                          global_ep, n_collect, eval_length, gamma,
                                          base_seed)
    delta = travel_surrogate.collect_worker_delta() if travel_surrogate is not None else None
    return st, lb, vs, vt, delta


@dataclass
class DCLConfig:
    # Approximate-policy-iteration loop
    n_rounds: int = 3
    samples_per_round: int = 2000          # labelled (state, action) pairs per round
    collect_steps: int = 0                 # per-episode labelled cap; 0 = to episode end
    # Mini-batch rounds: when > 0, labelled (state, action) pairs accumulate in
    # a FIFO buffer of this capacity (in labelled STATES) and the classifier is
    # refit each round on the WHOLE buffer instead of only the round's fresh
    # data. Pair with a ~10x smaller samples_per_round: rounds get ~10x cheaper
    # (more policy-iteration steps per budget) while the classifier still sees
    # the same data volume — a sliding window over the last ~capacity/round
    # policies' oracle labels (mildly off-policy, like a replay buffer; the
    # logged clf_oos_* metrics stay computed on the FRESH rows only, so they
    # keep measuring true on-policy generalization). 0 = off (canonical DCL).
    label_buffer_capacity: int = 0
    # Buffer retention policy (mini-batch rounds): 'fifo' evicts oldest;
    # 'reservoir' keeps a uniform sample over the whole label stream (seeded,
    # deterministic); 'balanced' evicts the states with the FEWEST non-none
    # labels first (oldest among ties) — protects the rare acting states that
    # carry the cost signal.
    label_buffer_policy: str = 'fifo'
    # Recency weighting for the buffered classifier fit: each state's rows are
    # weighted decay^(current_round - entry_round). 1.0 = uniform (off). The
    # run-4 diagnosis was that UNWEIGHTED stale labels dilute the fit.
    buffer_recency_decay: float = 1.0
    # Apply the recency weights only once the buffer has reached capacity
    # (round-5 fix: decay 0.7 on an UNDER-capacity buffer shrank the effective
    # dataset toward the fresh rows and lost to unweighted FIFO — 5663M vs
    # 5055M. Pair with a capacity small enough to actually fill, ~2-3 rounds).
    decay_only_when_full: bool = False
    # Rollout-improvement oracle
    rollout_horizon: int | None = None     # None = full rollout (value-function-free)
    n_rollouts: int = 30
    rollout_selection: str = 'fixed'       # 'fixed' | 'wilcoxon' | 'sequential_halving'
    sh_budget_per_arm: int | None = None
    p_threshold: float = 0.02
    min_rollouts: int = 20
    max_rollouts: int = 100
    rollout_batch: int = 5
    action_threshold: float = 0.0
    initial_action: str = 'policy'
    # Optional VFA tail bootstrap (only built/used when rollout_horizon is set)
    value_fn_kind: str = 'xgboost'
    finite_horizon: bool = True
    # Evaluation / infra
    eval_interval: int = 1                 # evaluate every N rounds
    n_eval_episodes: int = 10
    time_budget: float = 86400.0
    T_tail: float = 10.0
    seed: int = 0
    # CRN base seed for the reporting "evaluation" phase; None (legacy) = `seed`.
    # Exp-1 convention: 42, so different training seeds share eval scenarios.
    eval_seed: int | None = None
    config_hash: str = ''
    n_workers: int = 1                     # process pool for collection + eval
    tap_backend: str = 'fast'              # for env reconstruction in workers
    # Post-mortem evaluation (item 6): when snapshot_interval_seconds > 0, write a
    # history-kept agent-only snapshot per round (wall-clock gated) to
    # results/<run>/snapshots/t_<elapsed>s/; defer_eval skips the in-loop eval.
    snapshot_interval_seconds: float = 0.0
    defer_eval: bool = False


class DCLTrainer:
    def __init__(self, agent, env: InfraEnv, config: DCLConfig, logger,
                 travel_surrogate=None, surrogate_schedule=None):
        self.agent = agent                  # DCLAgent (policy = decomposition)
        self.env = env
        self.config = config
        self.logger = logger
        self.seed = config.seed
        self.eval_seed = config.seed if config.eval_seed is None else int(config.eval_seed)
        self.value_fn = self._build_value_fn() if config.rollout_horizon is not None else None
        # On-policy travel surrogate (report §3.4 mechanism 1; wired by
        # build_experiment): the oracle's rollouts evaluate c_travel with this
        # model while the collection env stays exact (its solves feed the label
        # store via the env sink). The schedule runs the demand-driven x/y
        # labeling + gated refit once per ROUND (the DCL analogue of the
        # per-episode schedule). None ⇒ no behaviour change. With n_workers > 1
        # each collection worker gets a frozen snapshot (counters cleared) and
        # returns its harvested labels + demand counts, merged in episode order
        # after the pool — invariant across n_workers > 1 (ordered imap).
        self.travel_surrogate = travel_surrogate
        self.surrogate_schedule = surrogate_schedule
        self._last_checkpoint_dir: str | None = None
        self._last_snapshot_wall: float = 0.0
        # Mini-batch rounds: FIFO buffer of labelled (state, joint-action)
        # pairs across rounds (config.label_buffer_capacity > 0). Checkpointed
        # for bit-identical resume.
        self._label_buf_states: list = []
        self._label_buf_labels: list = []
        self._label_buf_rounds: list = []     # entry round per state (recency decay)
        self._label_buf_seen: int = 0         # stream length (reservoir policy)
        # TAP backend for env reconstruction in spawn workers. Prefer the config
        # value; fall back to the tag build_experiment stamps on the env.
        self._tap_backend = config.tap_backend or getattr(env, '_tap_backend_name', 'fast')

    def _build_value_fn(self):
        if self.config.value_fn_kind == 'neural':
            from agents.fn.value_fn import NeuralValueFn
            return NeuralValueFn(finite_horizon=self.config.finite_horizon)
        from agents.fn.value_fn import XGBoostValueFn
        return XGBoostValueFn(finite_horizon=self.config.finite_horizon)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def train(self, start_ep: int = 0, already_elapsed: float = 0.0) -> None:
        cfg = self.config
        t_start = time.monotonic()
        decomposition = self.agent.policy

        rnd = start_ep - 1  # defensive: keep `rnd` bound if the loop body never runs
        for rnd in range(start_ep, cfg.n_rounds):
            elapsed = already_elapsed + (time.monotonic() - t_start)
            if cfg.time_budget and elapsed >= cfg.time_budget:
                print(f"[DCL] Time budget reached after {rnd} rounds.")
                break

            # Surrogate maintenance at the round boundary (report §4.0): label
            # the most-requested configs from last round's oracle queries, then
            # refit on the full store — so this round's oracle sees the freshest
            # model. Round 0: not yet fitted → the surrogate serves via its
            # fallback until min_labels is reached.
            # Fidelity annealing (2026-08-24): decay the exact-promotion
            # threshold z per round so the oracle transitions F2 -> exact:
            # z_round = max(promote_min, promote_initial * promote_decay**rnd).
            _ts = self.travel_surrogate
            if _ts is not None and getattr(_ts, 'promote_initial', None):
                _z = max(int(_ts.promote_min),
                         int(round(_ts.promote_initial * _ts.promote_decay ** rnd)))
                if _z != _ts.promote_after:
                    print(f"[fidelity-anneal] round {rnd}: promote_after -> {_z}")
                _ts.promote_after = _z
            if self.surrogate_schedule is not None:
                self.surrogate_schedule.run_now()

            # Base/rollout policy for this round = current deployed agent (round 0
            # acts via the heuristic; round >= 1 via the trained classifier).
            oracle = decomposition.make_oracle(
                self.agent, cfg, seed=self.seed + rnd, value_fn=self.value_fn,
                travel_model=self.travel_surrogate)

            states, labels, vf_states, vf_targets = self._collect_dataset(oracle, rnd)
            print(f"[DCL] Round {rnd}: collected {len(states)} labelled states "
                  f"(selection={cfg.rollout_selection}, "
                  f"horizon={cfg.rollout_horizon}).")

            # CPI-style blending: freeze the CURRENT classifier as pi_old before
            # the refit overwrites it; agent.act() then mixes pi_old / pi_new
            # per decision with prob (1 - alpha) / alpha (deterministic keyed coin).
            if getattr(self.agent, 'cpi_alpha', 0.0) > 0:
                decomposition.snapshot_prev()

            # Train the classifier from scratch — on this round's fresh dataset
            # (canonical DCL), or on the FIFO label buffer (mini-batch rounds).
            if cfg.label_buffer_capacity > 0:
                # Fresh-only OOS first: the buffer mixes older policies' data,
                # so scoring it would blur the on-policy generalization signal.
                fresh_oos = decomposition.score(states, np.stack(labels))
                self._buffer_insert(states, labels, rnd, cfg)
                weights = None
                if cfg.buffer_recency_decay < 1.0 and (
                        not cfg.decay_only_when_full
                        or len(self._label_buf_states) >= cfg.label_buffer_capacity):
                    ages = rnd - np.asarray(self._label_buf_rounds, dtype=float)
                    weights = cfg.buffer_recency_decay ** ages
                decomposition.fit(self._label_buf_states,
                                  np.stack(self._label_buf_labels),
                                  state_weights=weights)
                decomposition.last_fit_metrics.update(fresh_oos)
                decomposition.last_fit_metrics['clf_buffer_states'] = \
                    len(self._label_buf_states)
            else:
                decomposition.fit(states, np.stack(labels))

            # Classifier accuracy diagnostics (see _BaseDecomposition.fit):
            # oos_* = previous round's classifier scored on THIS round's fresh
            # on-policy rows (true generalization); train_* = new classifier on
            # the rows it was fit on. Logged every round, also under defer_eval.
            round_log = {'round': rnd, 'n_labelled': len(states),
                         **getattr(decomposition, 'last_fit_metrics', {})}
            if 'clf_train_acc' in round_log:
                _oos = (f"oos {round_log['clf_oos_acc']:.3f}"
                        f"/bal {round_log['clf_oos_balanced_acc']:.3f} | "
                        if 'clf_oos_acc' in round_log else '')
                print(f"[DCL] Round {rnd}: classifier {_oos}"
                      f"train {round_log['clf_train_acc']:.3f}"
                      f"/bal {round_log['clf_train_balanced_acc']:.3f} "
                      f"({round_log['clf_rows']} rows, "
                      f"{100 * round_log['clf_frac_nonzero_label']:.1f}% non-none)")

            # Fit the optional VFA (pre-decision cost-to-go) for the next round's
            # truncation bootstrap. Its fit metrics (validation prmse + rank
            # error) join the round log.
            if self.value_fn is not None and vf_states:
                self.value_fn.fit_targets(vf_states, np.asarray(vf_targets, dtype=float))
                round_log.update({f'vfa_{k}': v for k, v in
                                  getattr(self.value_fn, 'last_fit_metrics', {}).items()})

            if not cfg.defer_eval and ((rnd + 1) % cfg.eval_interval == 0 or rnd == cfg.n_rounds - 1):
                results = self.evaluate(cfg.n_eval_episodes)
                elapsed = already_elapsed + (time.monotonic() - t_start)
                round_log['mean_cost'] = results['mean_cost']
                round_log['std_cost'] = results['std_cost']
                print(f"[DCL] Round {rnd:3d} | {elapsed:6.0f}s | "
                      f"mean_cost={results['mean_cost']:.2f} ± {results['std_cost']:.2f}")
            self.logger.log_step(rnd + 1, round_log)

            self._save_checkpoint(rnd, already_elapsed + (time.monotonic() - t_start))
            self._maybe_snapshot(rnd, t_start, already_elapsed)

        self._maybe_snapshot(rnd, t_start, already_elapsed, final=True)
        self._mark_complete()

    def _buffer_insert(self, states, labels, rnd: int, cfg) -> None:
        """Insert this round's labelled states under the configured retention
        policy. Deterministic (reservoir uses a philox stream keyed on
        (seed, round))."""
        S, L, R = self._label_buf_states, self._label_buf_labels, self._label_buf_rounds
        cap = cfg.label_buffer_capacity
        if cfg.label_buffer_policy == 'reservoir':
            from env.noise import keyed_philox
            rng = keyed_philox("dclbuf", self.seed, rnd)
            for s, lab in zip(states, labels):
                self._label_buf_seen += 1
                if len(S) < cap:
                    S.append(s); L.append(lab); R.append(rnd)
                else:
                    j = int(rng.integers(0, self._label_buf_seen))
                    if j < cap:
                        S[j], L[j], R[j] = s, lab, rnd
        elif cfg.label_buffer_policy == 'balanced':
            S.extend(states); L.extend(labels); R.extend([rnd] * len(states))
            overflow = len(S) - cap
            if overflow > 0:
                nn = [int(np.count_nonzero(lab)) for lab in L]
                # evict fewest-non-none first, oldest among ties (stable order)
                order = sorted(range(len(S)), key=lambda i: (nn[i], R[i], i))
                drop = set(order[:overflow])
                self._label_buf_states = [s for i, s in enumerate(S) if i not in drop]
                self._label_buf_labels = [l for i, l in enumerate(L) if i not in drop]
                self._label_buf_rounds = [r for i, r in enumerate(R) if i not in drop]
        else:                                           # 'fifo'
            S.extend(states); L.extend(labels); R.extend([rnd] * len(states))
            overflow = len(S) - cap
            if overflow > 0:
                del S[:overflow]; del L[:overflow]; del R[:overflow]

    # ------------------------------------------------------------------
    # Dataset collection
    # ------------------------------------------------------------------
    def _collect_dataset(self, oracle, round_idx: int):
        """Collect this round's on-policy dataset over a FIXED number of episodes
        (so the result is a pure function of (seed, round) — identical for any
        `n_workers`, including the serial path). Returns (states, labels,
        vf_states, vf_targets); the vf_* lists are empty when no VFA is used.

        Each episode warms up under the current policy then labels `n_collect`
        states with the oracle. Episodes are independent → embarrassingly parallel
        across `n_workers` (DCL's "W threads")."""
        cfg = self.config
        gamma = self.env.config.gamma
        eval_length = self.env.config.T + int(cfg.T_tail / self.env.config.dt)
        cap = cfg.collect_steps if cfg.collect_steps > 0 else eval_length
        # No burn-in (finite horizon): every episode labels from t=0. Per-episode yield is fixed.
        n_collect = max(1, min(cap, eval_length))
        n_episodes = max(1, math.ceil(cfg.samples_per_round / n_collect))

        # WITHIN-ROUND demand labeling (exp0_surr run-3 fix): the round's oracle
        # rolls out the freshly-trained classifier — a policy whose closure
        # configs the surrogate has never been trained on (its labels come from
        # the PREVIOUS policy's episodes). Refitting only at round boundaries
        # let that distribution shift degrade round 1 (5.9G → 8.1G). Now the
        # x/y rule runs INSIDE the round: every `label_every_episodes` (x)
        # collection episodes, exactly-label the top-y most-demanded configs of
        # the CURRENT oracle and refit — the oracle sees the fresh model
        # immediately (serial: live master reference; parallel: next chunk's
        # worker snapshots). Chunk size = x → identical labeling points for the
        # serial and parallel paths.
        chunk = (self.surrogate_schedule.every_episodes
                 if self.surrogate_schedule is not None else n_episodes)

        results = []
        if cfg.n_workers > 1:
            from multiprocessing import get_context
            ctx = get_context('spawn')
            with ctx.Pool(processes=cfg.n_workers, initializer=_init_worker) as pool, \
                 tqdm(total=n_episodes, desc=f"DCL round {round_idx} collect",
                      unit="ep") as bar:
                for e0 in range(0, n_episodes, chunk):
                    args_list = [
                        (self.agent, self.env.config, self.env.network,
                         self._tap_backend, self.seed, round_idx, e, cfg,
                         self.value_fn, n_collect, eval_length, gamma,
                         self.travel_surrogate)
                        for e in range(e0, min(e0 + chunk, n_episodes))
                    ]
                    # imap (not imap_unordered) preserves order → deterministic
                    # concat AND deterministic surrogate-delta merge order.
                    for r in pool.imap(_run_dcl_collect_episode, args_list):
                        results.append(r)
                        bar.update(1)
                    if self.travel_surrogate is not None:
                        for r in results[e0:]:
                            if r[4] is not None:
                                self.travel_surrogate.merge_worker_delta(r[4])
                        self.surrogate_schedule.run_now()
        else:
            for e in tqdm(range(n_episodes),
                          desc=f"DCL round {round_idx} collect", unit="ep"):
                results.append(_collect_one_episode(
                    self.agent, self.env, oracle, self.value_fn, round_idx, e,
                    n_collect, eval_length, gamma, self.seed) + (None,))
                if (self.surrogate_schedule is not None
                        and (e + 1) % chunk == 0):
                    self.surrogate_schedule.run_now()

        states, labels, vf_states, vf_targets = [], [], [], []
        for st, lb, vs, vt, surr_delta in results:
            states += st
            labels += lb
            vf_states += vs
            vf_targets += vt
        return states, labels, vf_states, vf_targets

    # ------------------------------------------------------------------
    # Evaluation (classifier-only; mirrors Trainer/PPOTrainer.evaluate)
    # ------------------------------------------------------------------
    def evaluate(self, n_episodes: int | None = None, resume: bool = False,
                 save_episodes: bool = False, env: InfraEnv | None = None) -> dict:
        if n_episodes is None:
            n_episodes = self.config.n_eval_episodes
        env = env or self.env
        gamma = env.config.gamma
        tail_epochs = int(self.config.T_tail / env.config.dt)
        eval_length = env.config.T + tail_epochs
        agent = self.agent
        persist = bool(save_episodes)

        completed = 0
        prior_costs: list[float] = []
        if resume and persist:
            completed = self.logger.count_completed_eval_episodes()
            if completed > 0:
                prior_costs = self.logger.load_eval_episode_costs(gamma)
        remaining = n_episodes - completed
        if remaining <= 0:
            episode_costs = prior_costs[:n_episodes]
            return {'mean_cost': float(np.mean(episode_costs)),
                    'std_cost': float(np.std(episode_costs)), 'episodes': []}

        if persist:
            self.logger.start_eval(append=(completed > 0))

        episode_costs, episodes = [], []
        if self.config.n_workers > 1 and env is self.env:
            # Parallel eval — reuse the standard episode worker (shared-CRN keying,
            # full T+tail horizon). Each worker reconstructs its own env.
            from multiprocessing import get_context
            from training.trainer import _run_eval_episode
            args_list = [
                (agent, env.config, env.network, self._tap_backend,
                 self.eval_seed, completed + i, eval_length)
                for i in range(remaining)
            ]
            ctx = get_context('spawn')
            _by_idx: dict[int, tuple[float, list]] = {}
            with ctx.Pool(processes=self.config.n_workers, initializer=_init_worker) as pool:
                for ep_idx, cost, ep_data in tqdm(
                    pool.imap_unordered(_run_eval_episode, args_list),
                    total=remaining, desc="Evaluating", unit="ep",
                ):
                    if persist:
                        self.logger.append_episode(ep_idx, ep_data)
                        self.logger.append_agent_metrics(ep_idx, ep_data)
                    _by_idx[ep_idx] = (cost, ep_data)
            # CRN-episode order (see Trainer.evaluate): position i == CRN episode i.
            for _idx in sorted(_by_idx):
                cost, ep_data = _by_idx[_idx]
                episode_costs.append(cost)
                episodes.append(ep_data)
        else:
            for i in tqdm(range(remaining), desc="Evaluating", unit="ep"):
                ep_idx = completed + i
                env.begin_episode("evaluation", ep_idx, self.eval_seed)   # shared CRN across agents
                state = env.reset()
                total_cost = 0.0
                ep_data = []
                for t in range(eval_length):
                    action = agent.act(state)
                    _m = dict(getattr(agent, 'step_metrics', None) or {})
                    next_state, cost, done = env.step(state, action)
                    c_travel, c_maint, c_risk = env.last_cost_breakdown
                    total_cost += (gamma ** t) * cost
                    ep_data.append({'t': t, 'state': state.copy(), 'action': action,
                                    'cost': cost, 'c_travel': c_travel, 'c_maint': c_maint,
                                    'c_risk': c_risk, 'agent_metrics': _m})
                    state = next_state
                    # No break on done: simulate the full T + tail horizon.
                if persist:
                    self.logger.append_episode(ep_idx, ep_data)
                    self.logger.append_agent_metrics(ep_idx, ep_data)
                episode_costs.append(total_cost)
                episodes.append(ep_data)

        all_costs = prior_costs + episode_costs
        return {'mean_cost': float(np.mean(all_costs)),
                'std_cost': float(np.std(all_costs)), 'episodes': episodes}

    # ------------------------------------------------------------------
    # Checkpoint save / load (round-based; reuses Trainer's ep_<N> layout so
    # run.py auto-resume finds it)
    # ------------------------------------------------------------------
    def _save_checkpoint(self, rnd: int, elapsed: float) -> None:
        ckpt_dir = os.path.join(str(self.logger.run_dir), 'checkpoints', f'ep_{rnd}')
        agent_dir = os.path.join(ckpt_dir, 'agent')
        os.makedirs(agent_dir, exist_ok=True)

        metadata = {'episode': rnd, 'elapsed_seconds': elapsed,
                    'config_hash': self.config.config_hash}
        meta_path = os.path.join(ckpt_dir, 'metadata.json')
        with open(meta_path, 'w') as f:
            json.dump(metadata, f)
        shutil.copy2(meta_path, os.path.join(ckpt_dir, 'metadata_backup.json'))

        self.agent.save(agent_dir)
        if self.value_fn is not None:
            self.value_fn.save(os.path.join(ckpt_dir, 'value_fn.pkl'))
        if self.travel_surrogate is not None:
            self.travel_surrogate.save(os.path.join(ckpt_dir, 'travel_surrogate.pkl'))
        if self.config.label_buffer_capacity > 0:
            import pickle
            tmp = os.path.join(ckpt_dir, 'label_buffer.pkl.tmp')
            with open(tmp, 'wb') as f:
                pickle.dump({'states': self._label_buf_states,
                             'labels': self._label_buf_labels,
                             'rounds': self._label_buf_rounds,
                             'seen': self._label_buf_seen}, f)
            os.replace(tmp, os.path.join(ckpt_dir, 'label_buffer.pkl'))

        if self._last_checkpoint_dir and os.path.exists(self._last_checkpoint_dir) \
                and self._last_checkpoint_dir != ckpt_dir:
            shutil.rmtree(self._last_checkpoint_dir, ignore_errors=True)
        self._last_checkpoint_dir = ckpt_dir
        print(f"[Checkpoint] DCL round {rnd} -> {ckpt_dir}")

    def _save_snapshot(self, rnd: int, elapsed: float) -> None:
        """History-kept agent-only snapshot for post-mortem eval (see Trainer._save_snapshot)."""
        snap_dir = os.path.join(str(self.logger.run_dir), 'snapshots', f't_{int(elapsed)}s')
        agent_dir = os.path.join(snap_dir, 'agent')
        os.makedirs(agent_dir, exist_ok=True)
        self.agent.save(agent_dir)
        with open(os.path.join(snap_dir, 'meta.json'), 'w') as f:
            json.dump({'episode': int(rnd), 'elapsed_seconds': round(float(elapsed), 1),
                       'config_hash': self.config.config_hash}, f)

    def _maybe_snapshot(self, rnd: int, t_start: float, already_elapsed: float,
                        final: bool = False) -> None:
        if self.config.snapshot_interval_seconds <= 0:
            return
        elapsed = already_elapsed + (time.monotonic() - t_start)
        if final or (elapsed - self._last_snapshot_wall >= self.config.snapshot_interval_seconds):
            self._save_snapshot(rnd, elapsed)
            self._last_snapshot_wall = elapsed

    def _mark_complete(self) -> None:
        if self._last_checkpoint_dir is None:
            return
        meta_path = os.path.join(self._last_checkpoint_dir, 'metadata.json')
        try:
            with open(meta_path) as f:
                metadata = json.load(f)
            metadata['complete'] = True
            with open(meta_path, 'w') as f:
                json.dump(metadata, f)
            shutil.copy2(meta_path, meta_path.replace('metadata.json', 'metadata_backup.json'))
        except OSError:
            pass

    def load_checkpoint(self, checkpoint_dir: str) -> int:
        with open(os.path.join(checkpoint_dir, 'metadata.json')) as f:
            metadata = json.load(f)
        rnd = metadata['episode']
        self.agent.load(os.path.join(checkpoint_dir, 'agent'))
        vf_path = os.path.join(checkpoint_dir, 'value_fn.pkl')
        if self.value_fn is not None and os.path.exists(vf_path):
            self.value_fn.load(vf_path)
        sur_path = os.path.join(checkpoint_dir, 'travel_surrogate.pkl')
        if self.travel_surrogate is not None and os.path.exists(sur_path):
            self.travel_surrogate.load(sur_path)
        buf_path = os.path.join(checkpoint_dir, 'label_buffer.pkl')
        if self.config.label_buffer_capacity > 0 and os.path.exists(buf_path):
            import pickle
            with open(buf_path, 'rb') as f:
                d = pickle.load(f)
            self._label_buf_states = d['states']
            self._label_buf_labels = d['labels']
            self._label_buf_rounds = d.get('rounds', [0] * len(d['states']))
            self._label_buf_seen = d.get('seen', len(d['states']))
        self._last_checkpoint_dir = checkpoint_dir
        print(f"[Checkpoint] DCL resumed from round {rnd}")
        return rnd + 1
