"""PPO training loop."""
from __future__ import annotations

import os
import time
import sys
import numpy as np
from dataclasses import dataclass
from typing import TYPE_CHECKING
from tqdm import tqdm

from env.mdp import InfraEnv
from env.zone_pairs import pair_hit
from agents.ppo import PPOAgent, RolloutBuffer

if TYPE_CHECKING:
    from utils.logging import RunLogger
    from agents.base import Agent


# ---------------------------------------------------------------------------
# Module-level episode collection (shared by the sequential path and spawn
# workers; module-level so it pickles)
# ---------------------------------------------------------------------------

def _collect_ppo_rollout(agent: PPOAgent, env: InfraEnv, phase: str,
                         episode_idx: int, base_seed: int | None,
                         restart=None, keep_states: bool = False) -> RolloutBuffer:
    """One on-policy episode -> RolloutBuffer with GAE computed.

    restart = (State, t, archived_action, entry_id) (Go-Explore, training/goexplore.py):
    the episode starts from that archived state instead of reset(), its noise keyed
    on (phase, episode_idx, base_seed) as usual, and its FIRST action is drawn under
    the "do something else" rule. keep_states: store pre-decision State copies in
    the buffer (archive candidates). Both default off: the ordinary path is unchanged."""
    env.begin_episode(phase, episode_idx, base_seed)
    buf = RolloutBuffer()
    done = False
    first_action = None
    if restart is None:
        state = env.reset()
    else:
        from training.goexplore import restart_first_action
        s0, t0, archived_action, entry_id = restart
        state = s0.copy(); state.t = int(t0)
        env.set_state(state, int(t0))
        env._episode_ready = False
        buf.restart_entry = entry_id
        rng = np.random.default_rng([int(base_seed or 0), int(episode_idx), 0x60E7])
        first_action = restart_first_action(agent, state, archived_action, rng)

    while not done:
        # The agent returns the (N, 4) mask the action was drawn under (equals
        # env.feasible_actions(state) unless the pair mask is on) — stored, never
        # recomputed, so update_ppo scores exactly the sampling distribution.
        if first_action is not None:
            action, log_prob, value, mask = first_action
            first_action = None
        else:
            action, log_prob, value, mask = agent.act_with_info(state)
        if keep_states:
            buf.state_objs.append(state.copy())
        # = action, except the coordination actor's stored code (PADC_CO)
        env_action = agent.executed_action(action)
        buf.pair_hits += int(pair_hit((state.h > 0) | (env_action == 2), agent.pair_partner))
        next_state, cost, done = env.step(state, env_action)
        buf.append(
            state_feat=agent._state_to_tensor(state).squeeze(0).numpy(),
            action=action,
            mask=mask,
            reward=agent.training_reward(state, env_action, cost),   # -cost unless SYMLOG / RISKX / DECOMP
            log_prob=log_prob,
            value=value,
        )
        if agent.critic_mode == 'asset':
            buf.comp_rewards.append(agent.cost_components(state, env_action, cost))
        state = next_state

    agent.finish_rollout(buf, env.config.gamma)       # = compute_gae(0.0, ...) unless DECOMP
    return buf


def _episodes_to_frames(episodes):
    """evaluate()'s step records -> per-episode arrays (same layout as
    process_results._eval_episode_frames) without a CSV round trip."""
    out = []
    for ep in episodes:
        if not ep:
            continue
        fr = {'t': np.array([int(s['t']) for s in ep]),
              'cost': np.array([float(s['cost']) for s in ep]),
              'a': np.stack([np.asarray(s['action']) for s in ep]).astype(float)}
        for f_ in ('d', 'h', 'ell', 'r', 'n_fail'):
            fr[f_] = np.stack([np.asarray(getattr(s['state'], f_), dtype=float)
                               for s in ep])
        out.append(fr)
    return out


def _run_ppo_episode(args):
    """Spawn-worker entry: reconstruct the collection env (real or curriculum),
    rebind the surrogate snapshot, collect one episode. Returns
    (RolloutBuffer, surrogate_delta_or_None)."""
    (agent, env_config, network, tap_backend, curriculum, additive_lut,
     travel_surrogate, phase, episode_idx, base_seed) = args[:10]
    train_rel_gap = args[10] if len(args) > 10 else None   # W8: relaxed training TAP
    restart = args[11] if len(args) > 11 else None          # Go-Explore restart tuple
    keep_states = bool(args[12]) if len(args) > 12 else False
    from env.mdp import InfraEnv
    if curriculum:
        from env.tap import NullTAP
        env = InfraEnv(network, NullTAP(), env_config, rng_seed=base_seed)
        if travel_surrogate is not None:
            # F2 curriculum: the surrogate snapshot IS the travel model. No
            # exact solver in phase-1 workers (no sink; the promote z-rule is
            # inactive here — demand counts still return via the delta).
            env.set_travel_model(travel_surrogate)
        elif additive_lut is not None:
            env._additive_travel = additive_lut       # legacy F1 curriculum
    else:
        from env.tap import make_tap
        env = InfraEnv(network, make_tap(network, backend=tap_backend,
                                         rel_gap_tol=train_rel_gap),
                       env_config, rng_seed=base_seed)
        if travel_surrogate is not None:
            # Real env: harvest its exact solves into the worker's delta.
            from env.travel_model import ExactTravel, make_label_sink
            travel_surrogate.attach_exact(ExactTravel.from_env(env))
            env.set_travel_label_sink(make_label_sink(travel_surrogate))
    buf = _collect_ppo_rollout(agent, env, phase, episode_idx, base_seed,
                               restart=restart, keep_states=keep_states)
    delta = (travel_surrogate.collect_worker_delta()
             if travel_surrogate is not None else None)
    return buf, delta


def snapshot_interval(cfg, elapsed: float) -> float:
    """Snapshot cadence (s) at `elapsed` training seconds: the dense cadence
    before snapshot_dense_until_seconds when it is set, else the normal one."""
    if cfg.snapshot_dense_interval_seconds > 0 and elapsed < cfg.snapshot_dense_until_seconds:
        return cfg.snapshot_dense_interval_seconds
    return cfg.snapshot_interval_seconds


@dataclass(frozen=True)
class PPOConfig:
    n_episodes: int = 1000
    eval_interval: int = 50
    n_eval_episodes: int = 10
    time_budget: float = 3600.0
    T_tail: float = 10.0          # eval tail horizon in years (epochs = T_tail/dt); matches Trainer
    # CRN base seed for the full-env "evaluation" phase; None (legacy) = the env's own
    # construction seed. Exp-1 convention: 42, so runs with different training seeds
    # share eval scenarios. The internal "curriculum_eval" diagnostic is unaffected.
    eval_seed: int | None = None
    # Episodes collected per PPO update (Phases 1 & 2). With update_interval
    # k > 1 the k episodes are collected under FROZEN policy weights and merged
    # into ONE update_ppo batch (RolloutBuffer.merge) — standard PPO batching.
    # This is also the parallel collection batch: with n_workers > 1 the k
    # episodes run in spawn workers (mirrors Trainer._train_parallel; episode
    # noise stays keyed on (phase, seed, global_ep) → parallelism-invariant).
    # NOTE: like ADP's update_interval, this is a LEARNING hyperparameter
    # (fewer, larger updates), not just a performance knob.
    update_interval: int = 1
    n_workers: int = 1
    # Phase 0
    curriculum_phase0_episodes: int = 0      # 0 = skip Phase 0
    # Phase-0 warm-start mode: "bc" = behavioral-cloning actor (cross-entropy to the heuristic
    # action) + normal critic regression (warms BOTH heads directly); "ppo" = advantage-weighted
    # PPO update on heuristic trajectories (the older, weaker imitation). Runs on the curriculum
    # env either way (additive-travel after item 4, so the critic term sees a real cost signal).
    curriculum_phase0_mode: str = "bc"
    # Phase-0 collection env: False (legacy) = the simplified curriculum env;
    # True = the REAL (exact-TAP) env — the surrogate-curriculum design
    # (report §3.3): Phase-0 heuristic episodes at F3 seed the surrogate's
    # on-policy label store via the env's label sink. BC itself barely cares
    # about the env fidelity (the heuristic's actions depend on the state, not
    # on travel costs) — the labels are the point.
    # 2026-09-07 (user directive): F1 is retired — PT ALWAYS collects on the
    # exact env (default flipped to True), so PT is the same stage in every
    # arm regardless of whether a surrogate/TS phase follows.
    curriculum_phase0_on_real_env: bool = True
    # Phase 1 (dynamic exit)
    curriculum_phase1_plateau_window: int = 5    # # eval checkpoints to look back
    curriculum_phase1_plateau_tol: float = 0.01  # relative improvement < tol → plateau
    # Phase 1 force-graduation caps (item 4): guarantee Phase 2 (real env) always gets time.
    # Phases 0+1 together get at most this fraction of time_budget before force-graduating;
    # and/or a hard cap on Phase-1 episodes. 0 disables that particular cap.
    curriculum_phase_budget_frac: float = 0.5
    curriculum_phase1_max_episodes: int = 0
    # W8 (Exp-3): phases 0 (PT) and 1 (TS) graduate when their TRAINING signal
    # has not strictly improved for this many wall-clock seconds (0 = legacy
    # fixed-episode / eval-plateau behavior). Phase 0's signal is the BC loss;
    # phase 1's is an EMA (0.9) of the batch mean episode reward -- PPO's clip
    # loss is not a monotone progress measure, so "no improvement in training
    # loss" is operationalized as the on-policy training objective itself.
    # The curriculum_phase_budget_frac deadline stays as the safety cap.
    phase_loss_plateau_seconds: float = 0.0
    # Phase 2
    curriculum_reset_critic: bool = False
    # Continuation (2026-12-08, decision #35: 48 h runs, extensions up to 5 days): the run dir of a
    # finished run whose <run>/resume/ (agent incl. optimizer moments + resume_state.json) this run
    # continues. Phase 2 resumes at the saved episode index and elapsed time; HT / Phase 0 / Phase 1
    # are skipped; time_budget is the TOTAL budget (e.g. 5 days). None = a fresh run.
    continue_from: str | None = None
    # W8 CV curriculum: semi-deterministic dynamics rung ladder in Phase 2.
    # det_blend_rungs = r > 1 activates rung blends b + (1-b)*(1 - i/(r-1)),
    # b = the instance's TRUE det_blend (composition rule, 2026-09-20; b = 0 ->
    # the legacy {1, .75, .5, .25, 0}); the ladder runs from 1 down to b, never
    # below the truth. Each rung advances on a det_blend_plateau_seconds
    # plateau of the training objective (EMA batch reward, reset per rung) or
    # its deadline cap (remaining budget / rungs remaining). 0 = off (legacy).
    # Collection-only: every evaluate() sees the instance's det_blend (asserted).
    det_blend_rungs: int = 0
    det_blend_plateau_seconds: float = 3600.0
    # 2026-09-09 (user-directed, "fuse CV and TS"):
    # - det_blend_phase: 'T' runs the ladder in Phase 2 on the exact env (above);
    #   'TS' runs it in Phase 1 on the surrogate env — alpha 1 -> 0 while episodes
    #   are cheap, the final alpha=0 TS rung exits on the phase-1 plateau, and
    #   Phase 2 (exact) then trains at alpha=0 for at least
    #   det_blend_t_reserve_frac of the budget (rung caps are computed against
    #   the deadline minus that reserve). Falls back to 'T' when no Phase 1 runs.
    # - det_blend_advance_ev > 0: a rung may leave on its reward plateau only when
    #   the EMA(0.9) of the batch critic explained variance is >= this value —
    #   "advance when the critic has caught up", the ladder's learning-driven
    #   exit (the cap still overrides). 0 = plateau only.
    det_blend_phase: str = 'T'
    det_blend_advance_ev: float = 0.0
    det_blend_t_reserve_frac: float = 0.2
    # 2026-09-07 protocol (user directives):
    # - eval_interval_seconds > 0: in-loop evaluation cadence is WALL-CLOCK
    #   (all phases) instead of every eval_interval episodes.
    # - train_tap_rel_gap: relaxed TAP tolerance for every TRAINING collection
    #   (HT/PT/TS/T, sequential and spawn workers); evaluation always runs at
    #   the strict construction tolerance (evaluate() switches and restores).
    # - phase_probes: at the PT and TS exits run the critic (bias/MAE/corr) +
    #   actor (entropy, agreement with the BC target) probes on exact eval
    #   episodes -> <run>/phase_probes.json.
    eval_interval_seconds: float = 0.0
    train_tap_rel_gap: float | None = None
    phase_probes: bool = False
    # 2026-09-07 (user): evaluation is POST-HOC so costly evals never eat
    # training time. snapshot_interval_seconds > 0 writes agent-only snapshots
    # (snapshots/t_<elapsed>s/, meta.json carries the phase tag) on a
    # wall-clock cadence in every phase AND at the PT/TS exits; defer_eval
    # skips every in-loop evaluate() (training stats are still logged at the
    # cadence). The in-job posthoc eval (run.py -> evaluate_checkpoints.
    # posthoc_eval) then scores all snapshots + the final agent and computes
    # the phase-exit probes from those evaluations.
    snapshot_interval_seconds: float = 0.0
    # 2026-11-03 (exp5-perasset): a denser cadence for the first
    # snapshot_dense_until_seconds of training (the per-asset actor peaked at
    # its first 2 h snapshot on bcn80). 0 = off = the single cadence above.
    snapshot_dense_interval_seconds: float = 0.0
    snapshot_dense_until_seconds: float = 0.0
    defer_eval: bool = False
    # 2026-09-28 (exp3b-ladder-v2 post-mortem; EXPERIMENTS.md W8):
    # - curriculum_ts_warmup_episodes: a Phase-1 (TS) arm WITHOUT a PT stage
    #   starts with only the 2N single-closure seed labels; below
    #   travel_surrogate.min_labels the surrogate is unfitted, and the spawn
    #   workers of the surrogate env have no fallback (the exact fallback is
    #   stripped in SurrogateTravel.__getstate__) -> RuntimeError in the first
    #   batch (every TS_T/CVTS_T run at N <= 40 died at t=0 in both exp3b
    #   batches; N >= 80 seeds >= 100 labels and never saw it). The warm-up
    #   collects this many real-env episodes under the initial policy (label
    #   harvest only, no policy update; repeated until min_labels is reached,
    #   at most 8 rounds) and then fits, so Phase 1 always starts on a fitted
    #   surrogate. 0 = off (then an unfitted surrogate raises in the parent
    #   before Phase 1 instead of in the workers).
    # - harvest_labels_phase2: keep harvesting exact solves into the label
    #   store during Phase 2 (legacy behaviour). The store grows with every
    #   distinct closure pattern (~50-100k per hour at N >= 80) and is pickled
    #   into all n_workers spawn workers every batch, so every surrogate arm
    #   at N >= 40 was OOM-killed ~40 h into Phase 2 (identical death times
    #   across seeds). Phase 2 acts on the exact env and never reads the
    #   surrogate, so the default is off: the store is frozen at the TS exit
    #   (the post-hoc surrogate probe measures that object).
    curriculum_ts_warmup_episodes: int = 16
    harvest_labels_phase2: bool = False
    # 2026-10-07 (exp4-collapse SYMLOG arm): training reward = -symlog(cost /
    # reward_cost_scale) instead of -cost; the scale defaults to the instance's
    # mean c_ren (configs.py). Evaluation, validation selection and every logged
    # cost stay in euros; only the PPO rollout rewards (and hence the critic's
    # targets and the det-blend EMAs) are transformed. 'none' = unchanged.
    reward_transform: str = 'none'
    reward_cost_scale: float | None = None
    # 2026-10-13 (exp4-collapse GOEX arm, training/goexplore.py): surprise-
    # prioritised Go-Explore restarts in Phase 2. Every training transition is
    # scored log(1 + |TD error| / return std) and archived with probability
    # min(1, score / goexplore_store_scale); each collected episode restarts from
    # an archived state with probability goexplore_restart_prob (rank-based
    # priority blended with a goexplore_staleness share of age), its first
    # action constrained to "not more and at least one fewer renovation started"
    # (one forced when the archived action started none); the entry is re-scored
    # from the new first transition. Logged: gox_restarts, gox_archive,
    # gox_prio_mean, gox_age_mean, gox_age_sampled. False = unchanged trainer.
    goexplore: bool = False
    goexplore_restart_prob: float = 0.2
    goexplore_capacity: int = 512
    goexplore_store_scale: float = 1.0
    goexplore_alpha: float = 1.0
    goexplore_staleness: float = 0.1
    # 2026-10-15 (exp4-collapse ANCHOR arm, Wouter's option 4): a frozen copy of
    # the best actor so far is the KL teacher; update_ppo adds
    # beta * KL(pi_anchor || pi_theta) with beta adapted to anchor_kl_target per
    # asset (PPO-penalty rule). The anchor is refreshed when the policy improves:
    # anchor_select='validation' = in-loop validation at the snapshot cadence
    # (anchor_val_episodes CRN episodes on eval_seed + 1000, at the TRAINING TAP
    # tolerance), refreshed on a >= anchor_refresh_min_gain improvement;
    # 'train_ema' = a new best of the EMA(0.9) batch reward (no evaluation).
    # Logged: anchor_kl, anchor_beta, anchor_age_h, anchor_val_M, val_mean_M,
    # anchor_refreshes. False = unchanged trainer.
    anchor: bool = False
    anchor_select: str = 'validation'
    anchor_val_episodes: int = 10
    anchor_refresh_min_gain: float = 0.01
    anchor_kl_target: float = 0.02
    anchor_beta_init: float = 0.5


class _DetBlendLadder:
    """Semi-deterministic dynamics rung ladder (W8 CV curriculum), shared by
    Phase 1 (TS, surrogate env) and Phase 2 (T, exact env).

    Rung blend alpha_i = base + (1 - base) * (1 - i/(rungs-1)), ``base`` = the
    instance's TRUE det_blend (composition rule); rung i advances when its training objective
    (EMA(0.9) of the batch mean reward, reset per rung — the reward scale
    shifts as alpha drops) has not strictly improved for ``plateau_s`` seconds
    AND (if ``ev_gate`` > 0) the EMA(0.9) of the batch critic explained
    variance is >= ``ev_gate``; OR when the rung exceeds its deadline cap
    (remaining time to ``deadline`` at rung entry) / (rungs remaining).
    ``final_rung_exits``: whether the final (alpha = base) rung also exits on plateau/cap
    (Phase-1 ladder: yes — it hands over to Phase 2; Phase-2 ladder: no —
    exact training runs to the budget).
    """

    def __init__(self, rungs: int, plateau_s: float, ev_gate: float,
                 deadline: float | None, final_rung_exits: bool,
                 ph_start, ph_end, tag: str, base: float = 0.0):
        self.rungs = int(rungs)
        self.on = self.rungs > 1
        self.base = float(base)                 # the instance's true det_blend
        if not (0.0 <= self.base <= 1.0):
            raise ValueError(f"det_blend base must be in [0, 1], got {self.base}")
        self.plateau_s = float(plateau_s)
        self.ev_gate = float(ev_gate)
        self.deadline = deadline
        self.final_rung_exits = bool(final_rung_exits)
        self._ph_start, self._ph_end, self.tag = ph_start, ph_end, tag
        self.i = 0
        self.done = False
        self._entry_t = self._cap = None
        self._ema = self._best = self._best_t = self._ev_ema = None

    def alpha(self, i: int | None = None) -> float:
        """Blend applied at rung ``i``: from 1 (rung 0) down to ``base``."""
        i = self.i if i is None else i
        if not self.on:
            return self.base
        frac = max(0.0, 1.0 - i / (self.rungs - 1))
        return self.base + (1.0 - self.base) * frac

    @property
    def final_rung(self) -> bool:
        """True on the last rung (blend == base, the instance's true dynamics)."""
        return (not self.on) or self.i >= self.rungs - 1

    def enter(self, global_ep: int) -> None:
        self._entry_t = time.monotonic()
        self._ph_start(f'rung{self.i}', global_ep, alpha=self.alpha(), ladder=self.tag)
        self._ema = self._best = self._ev_ema = None
        self._best_t = self._entry_t
        remaining = ((self.deadline - self._entry_t) if self.deadline is not None
                     else float('inf'))
        self._cap = remaining / max(1, self.rungs - self.i)
        print(f"[det-blend] rung {self.i}: alpha={self.alpha():.2f} "
              f"(cap {self._cap:.0f}s, plateau {self.plateau_s:.0f}s, "
              f"ev_gate {self.ev_gate:.2f}, phase {self.tag})")

    def observe(self, batch_return: float, critic_ev, global_ep: int) -> bool:
        """Feed one batch; returns True when the ladder is FINISHED (the final
        rung exited — only possible with final_rung_exits)."""
        if not self.on or self.done:
            return False
        final = self.final_rung
        if final and not self.final_rung_exits:
            return False
        self._ema = (batch_return if self._ema is None
                     else 0.9 * self._ema + 0.1 * batch_return)
        if critic_ev is not None:
            ev = float(critic_ev)
            self._ev_ema = ev if self._ev_ema is None else 0.9 * self._ev_ema + 0.1 * ev
        if self._best is None or self._ema > self._best:
            self._best, self._best_t = self._ema, time.monotonic()
        now = time.monotonic()
        plateau = (now - self._best_t > self.plateau_s)
        ev_ok = (self.ev_gate <= 0.0 or
                 (self._ev_ema is not None and self._ev_ema >= self.ev_gate))
        capped = (now - self._entry_t > self._cap)
        if (plateau and ev_ok) or capped:
            reason = 'plateau' if (plateau and ev_ok) else 'cap'
            ev_txt = f" ev={self._ev_ema:.2f}" if self._ev_ema is not None else ""
            self._ph_end(f'rung{self.i}', global_ep, exit=reason,
                         ev=(self._ev_ema if self._ev_ema is not None else None))
            if final:
                self.done = True
                print(f"[det-blend] rung {self.i} (alpha {self.alpha():.2f} = true "
                      f"dynamics) done ({reason}){ev_txt} -> phase {self.tag} exits")
                return True
            self.i += 1
            print(f"[det-blend] rung {self.i - 1} -> {self.i}: "
                  f"alpha {self.alpha(self.i - 1):.2f} -> {self.alpha():.2f} "
                  f"({reason}){ev_txt}")
            self.enter(global_ep)
        return False

    def finish(self, global_ep: int, exit: str = 'budget') -> None:
        if self.on and not self.done:
            self._ph_end(f'rung{self.i}', global_ep, exit=exit)
            self.done = True


class PPOTrainer:
    def __init__(
        self,
        agent: PPOAgent,
        env: InfraEnv,
        config: PPOConfig,
        logger: 'RunLogger',
        curriculum_env: InfraEnv | None = None,
        heuristic_agent: 'Agent | None' = None,
        travel_surrogate=None,
        surrogate_schedule=None,
        ht_tune: dict | None = None,
    ):
        self.agent = agent
        self.env = env
        self.curriculum_env = curriculum_env
        # Composition rule (2026-09-20): the env config built from the instance
        # carries the TRUE det_blend; the curriculum ladder only ever overrides
        # it transiently (>= this value) and evaluate() asserts equality.
        self.true_det_blend = float(getattr(env.config, 'det_blend', 0.0))
        if curriculum_env is not None and \
                float(getattr(curriculum_env.config, 'det_blend', 0.0)) != self.true_det_blend:
            raise ValueError("curriculum env and full env disagree on the instance det_blend "
                             f"({curriculum_env.config.det_blend} vs {self.true_det_blend})")
        self.heuristic_agent = heuristic_agent
        self.config = config
        self.logger = logger
        # On-policy travel surrogate (report §3.3/§4.0; wired by build_experiment
        # when training.travel_surrogate is enabled): `travel_surrogate` is the
        # SurrogateTravel plugged into the Phase-1 curriculum env; the schedule
        # runs the demand-driven x/y labeling + gated refit per Phase-1 episode.
        # Both None by default — no behaviour change.
        self.travel_surrogate = travel_surrogate
        self.surrogate_schedule = surrogate_schedule
        # W8 in-job HT stage: {'seconds', 'n_episodes', 'param_space',
        # 'factory', 'tap_rel_gap'} — Optuna-tunes the BC-target heuristic on
        # the REAL env inside the run's own time budget before Phase 0
        # (per-seed tuning, PAPER_PLAN decision #9). None = off.
        self.ht_tune = ht_tune
        # Go-Explore archive (exp4-collapse GOEX arm); None keeps collection unchanged.
        self.gox = None
        self._gox_last: dict = {}
        if getattr(config, 'goexplore', False):
            from training.goexplore import GoExploreArchive
            self.gox = GoExploreArchive(capacity=config.goexplore_capacity,
                                        store_scale=config.goexplore_store_scale,
                                        alpha=config.goexplore_alpha,
                                        staleness=config.goexplore_staleness,
                                        seed=int(env._base_seed))
            self._gox_rng = np.random.default_rng(int(env._base_seed) + 0x60E8)
        # ANCHOR arm bookkeeping (training/ppo_trainer._anchor_update)
        self._anchor_last: dict = {}
        self._anchor_best: float | None = None
        self._anchor_set_elapsed: float | None = None
        self._last_anchor_val_t: float | None = None
        self._anchor_ema: float | None = None

    # ------------------------------------------------------------------
    # W8 stage HT: in-job Optuna tune of the BC-target heuristic
    # ------------------------------------------------------------------

    def _run_ht_tune(self, t_start: float, already_elapsed: float = 0.0) -> None:
        """Tune the imitation-target heuristic on the REAL env for
        ht_tune['seconds'] wall-clock (counted inside the run's time budget),
        then replace self.heuristic_agent with the best configuration.

        CRN across trials: episode k is keyed ('optuna_trial', k, base_seed)
        with a FIXED base seed, so every trial scores the same scenarios
        (mirrors OptunaHeuristicTrainer). Best params are saved to
        <run_dir>/ht_best_params.json for the tuned-heuristic baseline row.
        """
        import os
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        spec = self.ht_tune
        env = self.env
        base_seed = getattr(env, '_base_seed', 42) or 42
        study = optuna.create_study(
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=int(base_seed)))
        rel = spec.get('tap_rel_gap')
        _restore_gap = None
        if rel is not None and hasattr(env.tap_fn, 'set_rel_gap'):
            _restore_gap = getattr(env.tap_fn, 'rel_gap_tol', None)
            env.tap_fn.set_rel_gap(float(rel))
        n_eps = int(spec.get('n_episodes', 10))
        deadline = t_start + float(spec['seconds']) - already_elapsed
        plateau_s = float(spec.get('plateau_seconds', 0.0))   # 0 = off
        gamma = env.config.gamma
        print(f"[HT] tuning {spec.get('agent_type', 'heuristic')} for "
              f"{spec['seconds']:.0f}s in-budget ({n_eps} CRN eps/trial"
              f"{f', tap_rel_gap={rel}' if rel is not None else ''}"
              f"{f', plateau={plateau_s:.0f}s' if plateau_s > 0 else ''})")

        def _suggest(trial, name, sp):
            t = sp['type']
            if t == 'float':
                return trial.suggest_float(name, sp['low'], sp['high'])
            if t == 'log_float':
                return trial.suggest_float(name, sp['low'], sp['high'], log=True)
            if t == 'int':
                return trial.suggest_int(name, sp['low'], sp['high'])
            return trial.suggest_categorical(name, sp['choices'])

        n_done = 0
        best_val, t_best = float('inf'), time.monotonic()
        _ht_t0 = time.monotonic()
        while time.monotonic() < deadline:
            if plateau_s > 0 and n_done > 0 and                     time.monotonic() - t_best > plateau_s:
                print(f"[HT] plateau: no better parameter set for "
                      f"{plateau_s:.0f}s ({n_done} trials) — stopping early.")
                break
            trial = study.ask()
            params = {k: _suggest(trial, k, sp)
                      for k, sp in spec['param_space'].items()}
            agent = spec['factory'](params)
            total, aborted = 0.0, False
            for k in range(n_eps):
                if time.monotonic() > deadline:
                    aborted = True
                    break
                env.begin_episode('optuna_trial', k, base_seed)
                state = env.reset()
                done, disc, t_i = False, 0.0, 0
                while not done:
                    a = agent.act(state)
                    state, cost, done = env.step(state, a)
                    disc += (gamma ** t_i) * cost
                    t_i += 1
                total += disc
            if aborted:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                break
            val = total / n_eps
            study.tell(trial, val)
            n_done += 1
            if val < best_val:
                best_val, t_best = val, time.monotonic()

        self._phase_events.append({
            'phase': 'HT', 'start_s': already_elapsed + (_ht_t0 - t_start),
            'end_s': already_elapsed + (time.monotonic() - t_start),
            'n_trials': n_done})
        if n_done == 0:
            print("[HT] no completed trial inside the HT window — keeping the "
                  "pre-configured heuristic target.")
        else:
            best = study.best_params
            self.heuristic_agent = spec['factory'](best)
            out = os.path.join(self.logger.run_dir, 'ht_best_params.json')
            import json as _json
            with open(out, 'w') as f:
                _json.dump({**best, '_best_value': study.best_value,
                            '_n_trials': n_done}, f, indent=2)
            print(f"[HT] done: {n_done} trials, best={study.best_value:.4g}, "
                  f"params={best} -> {out}")
        if _restore_gap is not None:
            env.tap_fn.set_rel_gap(float(_restore_gap))

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self, start_ep: int = 0, already_elapsed: float = 0.0) -> None:
        cfg = self.config
        t_start = time.monotonic()
        use_budget = bool(cfg.time_budget)
        global_ep = 0   # global episode counter for logger
        _cont = self._load_continuation() if cfg.continue_from else None
        if _cont is not None:
            global_ep = int(_cont['global_ep'])
            already_elapsed = float(_cont['elapsed_seconds'])

        # Per-stage timing record (W8 budget accounting) -> <run>/phase_timing.json:
        # one entry per HT/PT/TS/T stage (+ det-blend rungs) with elapsed
        # seconds since training start and the episodes trained in the stage.
        self._phase_events = []
        _ph_open = {}
        self._phase_probe_events = []

        # TAP tolerance regime: relaxed during training, strict for evaluation.
        self._strict_gap = getattr(self.env.tap_fn, 'rel_gap_tol', None)
        self._train_gap = (float(cfg.train_tap_rel_gap)
                           if cfg.train_tap_rel_gap else None)
        if self._train_gap is not None and hasattr(self.env.tap_fn, 'set_rel_gap'):
            self.env.tap_fn.set_rel_gap(self._train_gap)
            print(f"[tap] training tolerance {self._train_gap:g} "
                  f"(evaluation at {self._strict_gap})")

        # Post-hoc snapshots (wall-clock cadence + tagged phase exits).
        _last_snap = [already_elapsed]

        def _maybe_snapshot(ep, tag=None):
            elapsed = already_elapsed + (time.monotonic() - t_start)
            interval = snapshot_interval(cfg, elapsed)
            due = (interval > 0 and elapsed - _last_snap[0] >= interval)
            if tag is not None or due:
                self._save_snapshot(ep, elapsed, tag)
                _last_snap[0] = elapsed

        # In-loop eval cadence: wall-clock when eval_interval_seconds > 0.
        _last_eval_t = [time.monotonic()]

        def _eval_due(prev_ge, ge):
            if cfg.eval_interval_seconds > 0:
                if time.monotonic() - _last_eval_t[0] >= cfg.eval_interval_seconds:
                    _last_eval_t[0] = time.monotonic()
                    return True
                return False
            return ge // cfg.eval_interval > prev_ge // cfg.eval_interval

        def _ph_start(tag, ep, **kw):
            _ph_open[tag] = (already_elapsed + (time.monotonic() - t_start), ep, kw)

        def _ph_end(tag, ep, **kw):
            if tag not in _ph_open:
                return
            s0, ep0, kw0 = _ph_open.pop(tag)
            e = already_elapsed + (time.monotonic() - t_start)
            self._phase_events.append({'phase': tag, 'start_s': s0, 'end_s': e,
                                       'episodes': int(ep - ep0),
                                       'eps_per_h': (float(ep - ep0) / ((e - s0) / 3600.0)
                                                     if e > s0 else None),
                                       **kw0, **kw})

        if self.ht_tune is not None and _cont is None:
            self._run_ht_tune(t_start, already_elapsed)

        def _budget_exceeded():
            return use_budget and (already_elapsed + time.monotonic() - t_start) >= cfg.time_budget

        # Curriculum (phases 0+1) force-graduation deadline: guarantee Phase 2 gets time.
        # 0 fraction (or no budget) ⇒ no wall-clock cap.
        _curr_deadline = (cfg.time_budget * cfg.curriculum_phase_budget_frac
                          if use_budget and cfg.curriculum_phase_budget_frac > 0 else None)

        def _curriculum_deadline_passed():
            return _curr_deadline is not None and \
                (already_elapsed + time.monotonic() - t_start) >= _curr_deadline

        # ── Phase 0: heuristic behavioral cloning ───────────────────────────
        phase0_baseline_cost = None
        if cfg.curriculum_phase0_episodes > 0 and self.heuristic_agent is not None \
                and self.curriculum_env is not None and _cont is None:
            # Phase-0 collection env: real (exact-TAP) env when configured — its
            # exact solves seed the surrogate label store (report §3.3).
            phase0_env = self.env if cfg.curriculum_phase0_on_real_env else self.curriculum_env
            print(f"[Curriculum] Phase 0: {cfg.curriculum_phase0_episodes} episodes "
                  f"(heuristic imitation, "
                  f"{'real env' if cfg.curriculum_phase0_on_real_env else 'simplified env'})")
            # baseline on the SAME env PT collects on (exact under the 2026-09-07
            # protocol -> doubles as the tuned-heuristic baseline row)
            phase0_baseline_cost = self._evaluate_heuristic(
                phase0_env, cfg.n_eval_episodes)
            print(f"[Curriculum] Phase 0 heuristic baseline cost: "
                  f"{phase0_baseline_cost:.2f}")

            _pls = cfg.phase_loss_plateau_seconds
            _p0_best, _p0_best_t = float('inf'), time.monotonic()
            _ph_start('PT', global_ep)
            for ep in range(cfg.curriculum_phase0_episodes):
                if _budget_exceeded() or _curriculum_deadline_passed():
                    break
                rollout = self._collect_phase0_rollout(phase0_env, episode_idx=global_ep)
                stats = (self.agent.update_bc(rollout) if cfg.curriculum_phase0_mode == "bc"
                         else self.agent.update_ppo(rollout))
                global_ep += 1
                _maybe_snapshot(global_ep)
                if _pls > 0:
                    # update_bc returns 'l_bc' (agents/ppo.py); before 2026-10-22 this read
                    # 'bc_loss', the signal was always None and PT always left at the
                    # plateau window (1 h) after PT start (PAPER_PLAN decision #24)
                    _sig = stats.get('l_bc', stats.get('bc_loss', stats.get('l_clip')))
                    if _sig is not None and _sig < _p0_best:
                        _p0_best, _p0_best_t = _sig, time.monotonic()
                    elif time.monotonic() - _p0_best_t > _pls:
                        print(f"[Curriculum] Phase 0 graduation: training loss not "
                              f"improved for {_pls:.0f}s (best {_p0_best:.4f}).")
                        break

                if not cfg.defer_eval and _eval_due(global_ep - 1, global_ep):
                    results = self.evaluate(cfg.n_eval_episodes, env=phase0_env)
                    elapsed = time.monotonic() - t_start
                    self.logger.log_step(global_ep, {
                        **stats,
                        'mean_cost': results['mean_cost'],
                        'std_cost': results['std_cost'],
                        'phase': 0,
                        'pair_hits': float(getattr(rollout, 'pair_hits', 0)),
                    })
                    _al = stats.get('l_bc', stats.get('l_clip', 0.0))
                    print(f"[Phase 0/{cfg.curriculum_phase0_mode}] ep {global_ep:5d} | {elapsed:6.0f}s | "
                          f"mean_cost={results['mean_cost']:.2f} "
                          f"(baseline={phase0_baseline_cost:.2f}) | "
                          f"actor_loss={_al:.4f} l_value={stats.get('l_value', 0.0):.4f}")

            print("[Curriculum] Phase 0 done.")
            _ph_end('PT', global_ep)
            if cfg.snapshot_interval_seconds > 0 or cfg.defer_eval:
                _maybe_snapshot(global_ep, tag='PT')      # probed post-hoc
            else:
                self._phase_probe('PT', already_elapsed + (time.monotonic() - t_start))

        # Phase 0 → 1 boundary: first surrogate fit from the Phase-0 label
        # harvest, so Phase 1 starts on F2 instead of the fallback.
        if self.travel_surrogate is not None:
            refitted = self.travel_surrogate.maybe_refit()
            print(f"[Curriculum] Surrogate after Phase 0: "
                  f"{self.travel_surrogate.n_labels} labels, "
                  f"{'fitted' if self.travel_surrogate.fitted else 'NOT fitted (fallback active)'}"
                  f"{' (refit)' if refitted else ''}")

        # ── Phase 1: PPO acts on the simplified/surrogate env; dynamic exit ──
        # curriculum_phase1_max_episodes = -1 skips Phase 1 entirely (W8's
        # HT/PT/T arm: BC warmstart, then straight to the exact env).
        import dataclasses
        _ts_ladder = None
        _ladder_phase = cfg.det_blend_phase
        if _ladder_phase not in ('T', 'TS'):
            raise ValueError(f"det_blend_phase must be 'T' or 'TS', got {_ladder_phase!r}")
        _phase1_runs = (cfg.curriculum_phase1_max_episodes >= 0
                        and self.curriculum_env is not None)
        if _ladder_phase == 'TS' and int(cfg.det_blend_rungs) > 1 and not _phase1_runs:
            print("[det-blend] det_blend_phase='TS' but no Phase 1 runs — "
                  "ladder falls back to Phase 2 (T).")
            _ladder_phase = 'T'
        if cfg.curriculum_phase1_max_episodes < 0 or _cont is not None:
            print("[Curriculum] Phase 1 skipped ("
                  + ("continuation" if _cont is not None else "curriculum_phase1_max_episodes < 0") + ").")
        elif self.curriculum_env is not None:
            self._ts_warmup(global_ep, _ph_start, _ph_end, _budget_exceeded)
            print("[Curriculum] Phase 1: PPO acting on simplified env")
            _ph_start('TS', global_ep)
            phase1_costs = []
            plateau_window = cfg.curriculum_phase1_plateau_window
            plateau_tol = cfg.curriculum_phase1_plateau_tol
            phase1_eps = 0
            _pls = cfg.phase_loss_plateau_seconds
            _p1_ema = _p1_best = None
            _p1_best_t = time.monotonic()
            _p1_base_cfg = self.curriculum_env.config
            _p1_truth = float(_p1_base_cfg.det_blend)        # instance's true blend
            assert _p1_truth == self.true_det_blend, \
                "Phase 1 must start on the instance's real dynamics"
            if _ladder_phase == 'TS' and int(cfg.det_blend_rungs) > 1:
                _ts_deadline = ((t_start - already_elapsed
                                 + cfg.time_budget * (1.0 - cfg.det_blend_t_reserve_frac))
                                if use_budget else None)
                _ts_ladder = _DetBlendLadder(
                    cfg.det_blend_rungs, cfg.det_blend_plateau_seconds,
                    cfg.det_blend_advance_ev, _ts_deadline, final_rung_exits=True,
                    ph_start=_ph_start, ph_end=_ph_end, tag='TS', base=_p1_truth)
                _ts_ladder.enter(global_ep)

            while not _budget_exceeded():
                # Force-graduation caps (item 4): never let Phase 1 consume the whole budget.
                if _curriculum_deadline_passed():
                    print("[Curriculum] Phase 1 force-graduation: curriculum time budget reached.")
                    break
                if cfg.curriculum_phase1_max_episodes > 0 and \
                        phase1_eps >= cfg.curriculum_phase1_max_episodes:
                    print(f"[Curriculum] Phase 1 force-graduation: "
                          f"{phase1_eps} episodes (max {cfg.curriculum_phase1_max_episodes}).")
                    break
                n_batch = cfg.update_interval
                if cfg.curriculum_phase1_max_episodes > 0:
                    n_batch = min(n_batch, cfg.curriculum_phase1_max_episodes - phase1_eps)
                _p1_alpha = _ts_ladder.alpha() if _ts_ladder is not None else _p1_truth
                if _p1_alpha != _p1_truth:
                    self.curriculum_env.config = dataclasses.replace(
                        _p1_base_cfg, det_blend=_p1_alpha)
                try:
                    rollout = self._collect_batch(self.curriculum_env, "curriculum_train",
                                                  global_ep, n_batch)
                finally:
                    self.curriculum_env.config = _p1_base_cfg
                stats = self.agent.update_ppo(rollout)
                _prev_ge = global_ep
                global_ep += n_batch
                phase1_eps += n_batch
                _maybe_snapshot(global_ep)

                if _ts_ladder is not None:
                    _ret = float(np.sum(rollout.rewards)) / n_batch
                    if _ts_ladder.observe(_ret, stats.get('critic_ev'), global_ep):
                        print("[Curriculum] Phase 1 graduation: det-blend ladder "
                              f"finished at the instance's true blend "
                              f"({_p1_truth:.2f}; plateau/cap).")
                        break
                elif _pls > 0:
                    _ret = float(np.sum(rollout.rewards)) / n_batch
                    _p1_ema = _ret if _p1_ema is None else 0.9 * _p1_ema + 0.1 * _ret
                    if _p1_best is None or _p1_ema > _p1_best:
                        _p1_best, _p1_best_t = _p1_ema, time.monotonic()
                    elif time.monotonic() - _p1_best_t > _pls:
                        print(f"[Curriculum] Phase 1 graduation: training objective "
                              f"(EMA batch reward) not improved for {_pls:.0f}s "
                              f"(best {_p1_best:.2f}).")
                        break

                # Demand-driven exact labeling + gated refit (report §4.0):
                # Phase 1 generates no F3 solves of its own; the surrogate's
                # most-requested configs are labeled exactly on the x/y schedule
                # (batch-granular when update_interval > 1, like ADP-parallel).
                if self.surrogate_schedule is not None:
                    for _k in range(n_batch):
                        self.surrogate_schedule.on_episode_end(phase1_eps - n_batch + _k)

                _ph_hits = float(getattr(rollout, 'pair_hits', 0)) / max(1, n_batch)   # per episode
                if cfg.defer_eval and _eval_due(_prev_ge, global_ep):
                    self.logger.log_step(global_ep, {**stats, 'phase': 1,
                                                     'det_blend': _p1_alpha,
                                                     'pair_hits': _ph_hits})
                    print(f"[Phase 1] ep {global_ep:5d} | "
                          f"{time.monotonic() - t_start:6.0f}s | (eval deferred)"
                          f" | det_blend={_p1_alpha:.2f}")
                elif _eval_due(_prev_ge, global_ep):
                    results = self.evaluate(cfg.n_eval_episodes,
                                            env=self.curriculum_env)
                    mean_cost = results['mean_cost']
                    phase1_costs.append(mean_cost)
                    elapsed = time.monotonic() - t_start
                    self.logger.log_step(global_ep, {
                        **stats,
                        'mean_cost': mean_cost,
                        'std_cost': results['std_cost'],
                        'phase': 1,
                        'pair_hits': _ph_hits,
                    })
                    print(f"[Phase 1] ep {global_ep:5d} | {elapsed:6.0f}s | "
                          f"mean_cost={mean_cost:.2f}")

                    # Dynamic exit: plateau AND beats Phase 0 baseline
                    # (legacy rule; superseded by the training-signal plateau
                    # when phase_loss_plateau_seconds > 0)
                    if _pls <= 0 and len(phase1_costs) >= plateau_window:
                        window = phase1_costs[-plateau_window:]
                        rel_improvement = (window[0] - window[-1]) / (abs(window[0]) + 1e-9)
                        plateau = rel_improvement < plateau_tol
                        beats_baseline = (phase0_baseline_cost is None
                                          or mean_cost < phase0_baseline_cost)
                        if plateau and beats_baseline:
                            print(f"[Curriculum] Phase 1 graduation: "
                                  f"improvement={rel_improvement:.4f} < {plateau_tol}, "
                                  f"cost={mean_cost:.2f} < baseline={phase0_baseline_cost:.2f}")
                            break

            self.curriculum_env.config = _p1_base_cfg     # always leave real dynamics
            if _ts_ladder is not None:
                _ts_ladder.finish(global_ep, exit='phase_end')
            print("[Curriculum] Phase 1 done. Transferring to full environment.")
            _ph_end('TS', global_ep)
            if cfg.snapshot_interval_seconds > 0 or cfg.defer_eval:
                _maybe_snapshot(global_ep, tag='TS')
            else:
                self._phase_probe('TS', already_elapsed + (time.monotonic() - t_start))

            if cfg.curriculum_reset_critic:
                self.agent.critic._build()
                import torch
                self.agent._critic_opt = torch.optim.Adam(
                    self.agent.critic._model.parameters(),
                    lr=self.agent._critic_lr,
                )
                print("[Curriculum] Critic reset for Phase 2.")

        # ── Phase 2: full environment ─────────────────────────────────────────
        print("[Curriculum] Phase 2: full environment training.")
        n_episodes = cfg.n_episodes if cfg.n_episodes else sys.maxsize
        phase2_eps = 0
        _ph_start('T', global_ep)

        # W8 CV curriculum (det_blend rung ladder): alpha_i = b + (1-b)(1 - i/(rungs-1))
        # with b the instance's true det_blend (b = 0: {1, .75, .5, .25, 0}). A rung advances when its
        # training objective (EMA(0.9) of batch mean reward, reset per rung —
        # the reward scale shifts as alpha drops) has not strictly improved for
        # det_blend_plateau_seconds, OR when the rung exceeds its deadline cap:
        # (remaining budget at rung entry) / (rungs remaining). The final rung
        # (alpha = b, the true dynamics) has neither exit — plain training to budget end, and
        # the cap guarantees it >= 1/rungs of the phase-2 budget. The blended
        # config exists ONLY around _collect_batch (restore in finally), so
        # update_ppo / logging / evaluate always see real dynamics.
        base_env_cfg = self.env.config
        _t_truth = float(base_env_cfg.det_blend)             # instance's true blend
        assert _t_truth == self.true_det_blend, \
            "Phase 2 must start on the instance's real dynamics"
        # Label-store freeze (2026-09-28): Phase 2 acts on the exact env and
        # never queries the surrogate; harvesting every exact solve here only
        # grows the store (and its per-batch worker pickles) without bound.
        _p2_sink = None
        self._harvest_labels = bool(cfg.harvest_labels_phase2)
        self._n_labels_phase2_start = (self.travel_surrogate.n_labels
                                       if self.travel_surrogate is not None else 0)
        if self.travel_surrogate is not None and not self._harvest_labels:
            _p2_sink = getattr(self.env, '_travel_label_sink', None)
            self.env.set_travel_label_sink(None)
            print(f"[surrogate] label store frozen for Phase 2 at "
                  f"{self._n_labels_phase2_start} labels (harvest_labels_phase2=False)")
        _t_ladder = None
        if _ladder_phase == 'T' and int(cfg.det_blend_rungs) > 1:
            _t_ladder = _DetBlendLadder(
                cfg.det_blend_rungs, cfg.det_blend_plateau_seconds,
                cfg.det_blend_advance_ev,
                (t_start - already_elapsed + cfg.time_budget) if use_budget else None,
                final_rung_exits=False, ph_start=_ph_start, ph_end=_ph_end, tag='T',
                base=_t_truth)
            _t_ladder.enter(global_ep)

        try:
            while phase2_eps < n_episodes:
                if _budget_exceeded():
                    print(f"Time budget reached after {global_ep} total episodes.")
                    break
                n_batch = min(cfg.update_interval, n_episodes - phase2_eps)
                _alpha = _t_ladder.alpha() if _t_ladder is not None else _t_truth
                if _alpha != _t_truth:
                    self.env.config = dataclasses.replace(base_env_cfg,
                                                          det_blend=_alpha)
                try:
                    rollout = self._collect_batch(self.env, "training",
                                                  global_ep, n_batch)
                finally:
                    self.env.config = base_env_cfg
                stats = self.agent.update_ppo(rollout)
                _prev_ge = global_ep
                global_ep += n_batch
                phase2_eps += n_batch
                _maybe_snapshot(global_ep)
                if cfg.anchor:
                    self._anchor_update(already_elapsed + (time.monotonic() - t_start),
                                        rollout, n_batch)

                if _t_ladder is not None and not _t_ladder.final_rung:
                    _ret = float(np.sum(rollout.rewards)) / n_batch
                    _t_ladder.observe(_ret, stats.get('critic_ev'), global_ep)

                _ph_hits = float(getattr(rollout, 'pair_hits', 0)) / max(1, n_batch)   # per episode
                if cfg.defer_eval and _eval_due(_prev_ge, global_ep):
                    self.logger.log_step(global_ep, {**stats, 'phase': 2,
                                                     'det_blend': _alpha,
                                                     'pair_hits': _ph_hits,
                                                     **self._gox_last,
                                                     **self._anchor_last})
                    print(f"[Phase 2] ep {global_ep:5d} | "
                          f"{time.monotonic() - t_start:6.0f}s | (eval deferred) | "
                          f"l_clip={stats['l_clip']:.4f} entropy={stats['entropy']:.4f}")
                elif _eval_due(_prev_ge, global_ep):
                    results = self.evaluate(cfg.n_eval_episodes)
                    elapsed = time.monotonic() - t_start
                    self.logger.log_step(global_ep, {
                        **stats,
                        'mean_cost': results['mean_cost'],
                        'std_cost': results['std_cost'],
                        'phase': 2,
                        'det_blend': _alpha,
                        'pair_hits': _ph_hits,
                        **self._gox_last,
                        **self._anchor_last,
                    })
                    print(f"[Phase 2] ep {global_ep:5d} | {elapsed:6.0f}s | "
                          f"mean_cost={results['mean_cost']:.2f} "
                          f"± {results['std_cost']:.2f} | "
                          f"l_clip={stats['l_clip']:.4f} entropy={stats['entropy']:.4f}")
        finally:
            self.env.config = base_env_cfg      # train() always exits clean
            self._harvest_labels = True
            if _p2_sink is not None:
                self.env.set_travel_label_sink(_p2_sink)
            if (self._train_gap is not None and self._strict_gap is not None
                    and hasattr(self.env.tap_fn, 'set_rel_gap')):
                self.env.tap_fn.set_rel_gap(float(self._strict_gap))
            if _t_ladder is not None:
                _t_ladder.finish(global_ep, exit='budget')
            _ph_end('T', global_ep)
            try:
                import json as _json
                with open(os.path.join(self.logger.run_dir, 'phase_timing.json'),
                          'w') as _f:
                    _json.dump(self._phase_events, _f, indent=2)
            except Exception as _e:          # timing must never fail a run
                print(f"[phase-timing] not written: {_e}")
            self._save_resume_point(global_ep, already_elapsed + (time.monotonic() - t_start),
                                    _alpha_final=(_t_ladder.alpha() if _t_ladder is not None
                                                  else _t_truth))

    # ------------------------------------------------------------------
    # Resume point (2026-11-12): what a later continuation of this run needs
    # ------------------------------------------------------------------

    def _load_continuation(self) -> dict:
        """Load <continue_from>/resume/ (weights, normalisation stats, Adam moments) into the agent and
        return resume_state.json. When the continuation writes into the SAME run dir (the normal case,
        so post-hoc selection sees every snapshot of the run), the first run's evaluation outputs are
        moved to <run>/pre_extension_<h>h/ first, never overwritten."""
        import json as _json
        import shutil as _sh
        from pathlib import Path as _P
        cfg = self.config
        src = _P(cfg.continue_from)
        if not src.is_absolute():
            src = _P(__file__).resolve().parent.parent / src
        rp = src / 'resume'
        if not (rp / 'resume_state.json').exists() or not (rp / 'agent').is_dir():
            raise FileNotFoundError(f'continue_from: no resume point under {rp}')
        state = _json.loads((rp / 'resume_state.json').read_text())
        if state.get('phase') != 'T':
            raise ValueError(f"continue_from: resume point phase {state.get('phase')!r}, expected 'T'")
        if int(cfg.det_blend_rungs) > 1 or self.travel_surrogate is not None:
            raise ValueError('continue_from: not supported for det-blend ladders or surrogate arms')
        if cfg.time_budget and float(cfg.time_budget) <= float(state['elapsed_seconds']):
            raise ValueError(f"continue_from: time_budget {cfg.time_budget:.0f} s <= the "
                             f"{state['elapsed_seconds']:.0f} s already trained")
        run_dir = _P(str(self.logger.run_dir)).resolve()
        if run_dir == src.resolve():
            tag = run_dir / f"pre_extension_{float(state['elapsed_seconds']) / 3600:.0f}h"
            tag.mkdir(exist_ok=True)
            for name in ('posthoc_eval', 'posthoc_eval_selected', 'posthoc_eval_val', 'selected.json',
                         'critic_probe.json', 'eval_episodes.csv'):
                p = run_dir / name
                if p.exists() and not (tag / name).exists():
                    _sh.move(str(p), str(tag / name))
            _sh.copytree(str(rp), str(tag / 'resume'), dirs_exist_ok=True)
        self.agent.load(str(rp / 'agent'))
        if hasattr(self.agent, 'load_optimizers') and not self.agent.load_optimizers(str(rp / 'agent')):
            print('[continue] WARNING: no optimizer state in the resume point; fresh Adam moments')
        print(f"[continue] from {rp}: episode {state['global_ep']}, "
              f"{float(state['elapsed_seconds']) / 3600:.1f} h trained, total budget "
              f"{float(cfg.time_budget or 0) / 3600:.1f} h")
        return state

    def _save_resume_point(self, global_ep: int, elapsed: float, _alpha_final: float) -> None:
        """Write <run>/resume/{agent/, resume_state.json} at the end of Phase 2: the final
        agent (weights, normalisation stats AND optimizer moments) plus the counters a
        continuation needs -- episodes trained (the next training episode index), elapsed
        training seconds, the budget, the det-blend value Phase 2 ended on. Written by
        the trainer itself, so a later post-hoc pass that reloads snapshots cannot change
        it. Never fails a run."""
        try:
            import json as _json
            base = os.path.join(str(self.logger.run_dir), 'resume')
            self.agent.save(os.path.join(base, 'agent'))
            state = {'global_ep': int(global_ep), 'elapsed_seconds': round(float(elapsed), 1),
                     'time_budget': float(self.config.time_budget or 0.0),
                     'phase': 'T', 'det_blend_final': float(_alpha_final),
                     'true_det_blend': float(self.true_det_blend),
                     'written': time.strftime('%Y-%m-%dT%H:%M:%S')}
            with open(os.path.join(base, 'resume_state.json'), 'w') as _f:
                _json.dump(state, _f, indent=2)
            print(f"[resume] resume point saved: {global_ep} episodes, {elapsed / 3600:.1f} h "
                  f"-> {base}")
        except Exception as _e:
            print(f"[resume] resume point not written: {_e}")

    # ------------------------------------------------------------------
    # TS warm-up (2026-09-28): fitted surrogate before Phase 1, always
    # ------------------------------------------------------------------

    def _ts_warmup(self, global_ep: int, _ph_start, _ph_end, _budget_exceeded) -> None:
        """Guarantee a FITTED surrogate before Phase 1 starts on the surrogate
        env. Arms with a PT stage arrive here fitted (PT's exact solves seed the
        store); a TS-only arm has just the 2N single-closure seed labels, which
        is below min_labels at N <= 40. Collect curriculum_ts_warmup_episodes
        real-env episodes under the current policy (label harvest only: the
        policy is not updated, the episode counter does not advance, the noise
        stream is keyed on its own phase name) until the store reaches
        min_labels, then fit. Raises in the parent if the surrogate is still
        unfitted afterwards (previously every spawn worker raised instead)."""
        ts = self.travel_surrogate
        if ts is None or ts.fitted:
            return
        cfg = self.config
        n_warm = int(cfg.curriculum_ts_warmup_episodes)
        if n_warm > 0:
            _ph_start('TSW', global_ep)
            done = 0
            for _round in range(8):
                if _budget_exceeded():
                    break
                self._collect_batch(self.env, "ts_warmup", global_ep + done, n_warm)
                done += n_warm
                if ts.n_labels >= ts.min_labels:
                    break
            if ts.n_labels >= 2:
                ts.fit()
            _ph_end('TSW', global_ep + done, n_labels=int(ts.n_labels))
            print(f"[Curriculum] TS warm-up: {done} real-env episodes harvested "
                  f"-> {ts.n_labels} labels, "
                  f"{'fitted' if ts.fitted else 'NOT fitted'}")
        if not ts.fitted:
            raise RuntimeError(
                f"Phase 1 would start on an UNFITTED surrogate ({ts.n_labels} labels < "
                f"min_labels={ts.min_labels}) whose spawn workers have no fallback; "
                f"set training.curriculum_ts_warmup_episodes > 0 (default 16) or add a "
                f"PT stage.")

    # ------------------------------------------------------------------
    # Rollout collection
    # ------------------------------------------------------------------

    def _collect_rollout(self, env: InfraEnv | None = None,
                         phase: str = "training", episode_idx: int = 0) -> RolloutBuffer:
        env = env or self.env
        return _collect_ppo_rollout(self.agent, env, phase, episode_idx, None)

    def _collect_batch(self, collect_env: InfraEnv, phase: str,
                       start_ep: int, n_batch: int) -> RolloutBuffer:
        """Collect `n_batch` episodes under FROZEN policy weights and merge them
        into one update batch. Episodes are keyed on (phase, seed, global ep) so
        the collected data is identical whether they run sequentially or in
        spawn workers; with n_workers > 1 and n_batch > 1 they run in a pool
        (thread-pinned workers, surrogate snapshot + ordered delta merge —
        mirrors Trainer._train_parallel)."""
        cfg = self.config
        n_batch = max(1, n_batch)
        # Go-Explore (Phase 2 on the exact env only): decide per episode whether
        # it restarts from an archived state; keep State copies for the archive.
        gox_on = (self.gox is not None and collect_env is self.env and phase == "training")
        restarts = [None] * n_batch
        phases = [phase] * n_batch
        sampled_age = []
        if gox_on:
            for i in range(n_batch):
                if len(self.gox) and self._gox_rng.random() < cfg.goexplore_restart_prob:
                    k = self.gox.sample(start_ep + i)
                    if k is not None:
                        s0, t0, a0 = self.gox.entry(k)
                        restarts[i] = (s0, t0, a0, k)
                        phases[i] = "goexplore"            # own CRN noise stream
                        sampled_age.append(start_ep + i - self.gox.scored_ep[k])
        if cfg.n_workers > 1 and n_batch > 1:
            from multiprocessing import get_context
            from training.trainer import _init_worker
            curriculum = collect_env is self.curriculum_env
            # Real-env workers get the surrogate only to harvest labels (PT,
            # TS warm-up); in Phase 2 the store is frozen (harvest gate).
            surr = (self.travel_surrogate
                    if (curriculum or getattr(self, '_harvest_labels', True)) else None)
            additive_lut = None if surr is not None else collect_env._additive_travel
            args_list = [
                (self.agent, collect_env.config, collect_env.network,
                 getattr(self.env, '_tap_backend_name', 'fast'), curriculum,
                 additive_lut, surr, phases[i], start_ep + i, collect_env._base_seed,
                 getattr(self, '_train_gap', None))
                + ((restarts[i], True) if gox_on else ())
                for i in range(n_batch)
            ]
            ctx = get_context('spawn')
            with ctx.Pool(processes=cfg.n_workers, initializer=_init_worker) as pool:
                results = pool.map(_run_ppo_episode, args_list)
            bufs = []
            for buf, delta in results:                 # ordered → deterministic merge
                bufs.append(buf)
                if delta is not None and surr is not None:
                    surr.merge_worker_delta(delta)
        else:
            bufs = [_collect_ppo_rollout(self.agent, collect_env, phases[i],
                                         start_ep + i, None,
                                         restart=restarts[i], keep_states=gox_on)
                    for i in range(n_batch)]
        if gox_on:
            self._gox_update(bufs, collect_env.config.gamma, start_ep + n_batch, sampled_age)
        return bufs[0] if len(bufs) == 1 else RolloutBuffer.merge(bufs)

    def _anchor_update(self, elapsed: float, rollout, n_batch: int) -> None:
        """ANCHOR arm: refresh the KL anchor when the policy improves.
        'validation': at the snapshot cadence, anchor_val_episodes CRN episodes on
        the validation seed (eval_seed + 1000) at the training TAP tolerance; the
        first validation waits one cadence so the random initial policy is never
        the anchor. 'train_ema': a new best of the EMA(0.9) batch reward."""
        cfg = self.config
        cadence = (cfg.snapshot_interval_seconds if cfg.snapshot_interval_seconds > 0
                   else (cfg.eval_interval_seconds if cfg.eval_interval_seconds > 0 else 7200.0))
        if cfg.anchor_select == 'train_ema':
            ret = float(np.sum(rollout.rewards)) / max(1, n_batch)
            self._anchor_ema = ret if self._anchor_ema is None else 0.9 * self._anchor_ema + 0.1 * ret
            score = -self._anchor_ema                     # cost-like: lower is better
        else:
            if self._last_anchor_val_t is None:
                self._last_anchor_val_t = elapsed         # first validation after one cadence
                return
            if elapsed - self._last_anchor_val_t < cadence:
                return
            self._last_anchor_val_t = elapsed
            base = cfg.eval_seed if cfg.eval_seed is not None else int(self.env._base_seed)
            res = self.evaluate(int(cfg.anchor_val_episodes), eval_seed=int(base) + 1000, strict=False)
            score = float(res['mean_cost'])
            self._anchor_last['val_mean_M'] = score / 1e6
        gain = cfg.anchor_refresh_min_gain
        improved = (self._anchor_best is None
                    or (score < self._anchor_best * (1.0 - gain) if self._anchor_best > 0
                        else score < self._anchor_best - gain * abs(self._anchor_best)))
        if improved:
            self._anchor_best = score
            self.agent.set_anchor()
            self._anchor_set_elapsed = elapsed
            self._anchor_last['anchor_val_M'] = score / 1e6
            print(f"[anchor] refreshed at {elapsed / 3600:.1f} h: score {score / 1e6:.0f} M "
                  f"(refresh #{self.agent.anchor_refreshes})")
        self._anchor_last['anchor_refreshes'] = int(self.agent.anchor_refreshes)
        if self._anchor_set_elapsed is not None:
            self._anchor_last['anchor_age_h'] = (elapsed - self._anchor_set_elapsed) / 3600.0

    def _gox_update(self, bufs, gamma: float, ep: int, sampled_age) -> None:
        """Archive maintenance after a batch: re-score the entries that were
        restarted from (TD surprise of the new first transition), offer every
        transition of the batch to the archive, record the metrics to log."""
        from training.goexplore import td_errors
        sigma = float(self.agent._ret_rms.std)
        n_restart = 0
        for buf in bufs:
            if len(buf) == 0:
                continue
            d = td_errors(buf.rewards, buf.values, gamma)
            if buf.restart_entry is not None:
                n_restart += 1
                if buf.restart_entry < len(self.gox):
                    self.gox.rescore(buf.restart_entry, d[0], sigma, ep)
            for t, s in enumerate(buf.state_objs):
                self.gox.maybe_store(s, int(s.t), buf.actions[t], d[t], sigma, ep)
        self._gox_last = {'gox_restarts': n_restart / max(1, len(bufs)),
                          'gox_age_sampled': (float(np.mean(sampled_age)) if sampled_age else 0.0),
                          **self.gox.metrics(ep)}

    def _collect_phase0_rollout(self, env: InfraEnv, episode_idx: int = 0) -> RolloutBuffer:
        """Heuristic acts; PPO evaluates its own log_prob/value for those actions."""
        agent = self.agent
        heuristic = self.heuristic_agent

        env.begin_episode("curriculum_phase0", episode_idx)
        state = env.reset()
        buf = RolloutBuffer()
        done = False

        while not done:
            action = heuristic.act(state)                   # heuristic decides
            mask = agent.mask_for_action(state, action)     # (N, 4) bool (= env mask unless pair_mask)
            log_prob, value = agent.evaluate_action(state, action, mask)
            buf.pair_hits += int(pair_hit((state.h > 0) | (action == 2), agent.pair_partner))
            next_state, cost, done = env.step(state, action)
            buf.append(
                state_feat=agent._state_to_tensor(state).squeeze(0).numpy(),
                action=action,
                mask=mask,
                reward=agent.training_reward(state, action, cost),
                log_prob=log_prob,
                value=value,
            )
            if agent.critic_mode == 'asset':
                buf.comp_rewards.append(agent.cost_components(state, action, cost))
            state = next_state

        agent.finish_rollout(buf, env.config.gamma)
        return buf

    def _evaluate_heuristic(self, env: InfraEnv, n_episodes: int) -> float:
        """Mean discounted cost of the heuristic over n_episodes greedy rollouts.
        Uses the same T + tail_epochs horizon as evaluate() so the Phase-0
        baseline is comparable to the Phase-1 plateau evaluations."""
        heuristic = self.heuristic_agent
        gamma = env.config.gamma
        eval_length = env.config.T + int(self.config.T_tail / env.config.dt)
        costs = []
        from env.travel_model import pause_tracking
        with pause_tracking(self.travel_surrogate):   # eval queries ≠ demand
            for i in range(n_episodes):
                env.begin_episode("curriculum_eval", i)
                state = env.reset()
                total = 0.0
                for t in range(eval_length):
                    action = heuristic.act(state)
                    state, cost, done = env.step(state, action)
                    total += (gamma ** t) * cost
                    # No break on `done`: simulate the full T + tail_epochs horizon.
                costs.append(total)
        return float(np.mean(costs))

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, n_episodes: int | None = None, resume: bool = False,
                 save_episodes: bool = False, env: InfraEnv | None = None,
                 eval_seed: int | None = None, strict: bool = True) -> dict:
        """Shared-CRN evaluation at the STRICT TAP tolerance: when training runs
        relaxed (train_tap_rel_gap), the full env's solver is switched to the
        construction tolerance for the duration of the eval and restored
        afterwards (whatever it was before). strict=False (ANCHOR arm's in-loop
        validation) leaves the tolerance exactly as it is."""
        env_ = env or self.env
        strict_gap = getattr(self, '_strict_gap', None)
        strict_val = strict_gap
        switch = (strict and env_ is self.env and getattr(self, '_train_gap', None) is not None
                  and strict_gap is not None and hasattr(env_.tap_fn, 'set_rel_gap'))
        strict = strict_val
        prev = getattr(env_.tap_fn, 'rel_gap_tol', None) if switch else None
        if switch and prev != strict:
            env_.tap_fn.set_rel_gap(float(strict))
        try:
            return self._evaluate_impl(n_episodes=n_episodes, resume=resume,
                                       save_episodes=save_episodes, env=env,
                                       eval_seed=eval_seed)
        finally:
            if switch and prev is not None and prev != strict:
                env_.tap_fn.set_rel_gap(float(prev))

    def _save_snapshot(self, ep: int, elapsed: float, tag: str | None = None) -> None:
        """Agent-only snapshot for POST-HOC evaluation (mirrors Trainer._save_snapshot):
        results/<run>/snapshots/t_<elapsed>s/{agent/, meta.json [, travel_surrogate.pkl]}.
        meta['phase'] = 'PT' | 'TS' at a stage exit, else 'interval'.

        The surrogate pickle (label store: ~180 MB at N=150 after a long TS
        phase) is written ONLY at the tagged stage-exit snapshots — the
        exp3b-ladder-v2 batch (2026-09-09) wrote it into every 2 h interval
        snapshot, 3.5 GB per TS run, and runs died mid-write on the Snellius
        disk quota. The exact-env evaluation of a PPO actor never reads it;
        the post-hoc surrogate probe uses the run-dir pickle written after
        training. A failing snapshot write is logged and skipped: a snapshot
        must never take the training run down with it.
        """
        import json as _json
        base = os.path.join(str(self.logger.run_dir), 'snapshots')
        snap_dir = os.path.join(base, f't_{int(elapsed)}s')
        bump = 0
        while os.path.exists(snap_dir):                 # same-second collision
            bump += 1
            snap_dir = os.path.join(base, f't_{int(elapsed) + bump}s')
        agent_dir = os.path.join(snap_dir, 'agent')
        try:
            os.makedirs(agent_dir, exist_ok=True)
            self.agent.save(agent_dir)
            if self.travel_surrogate is not None and tag is not None:
                self.travel_surrogate.save(os.path.join(snap_dir, 'travel_surrogate.pkl'))
            with open(os.path.join(snap_dir, 'meta.json'), 'w') as f:
                _json.dump({'episode': int(ep),
                            'elapsed_seconds': round(float(elapsed), 1),
                            'phase': tag or 'interval'}, f)
        except OSError as e:                     # quota / disk full / permissions
            print(f"[snapshot] FAILED at t={elapsed:.0f}s ep={ep} "
                  f"({tag or 'interval'}): {e} -- training continues")
            return
        print(f"[snapshot] t={elapsed:.0f}s ep={ep} ({tag or 'interval'})")

    def _phase_probe(self, tag: str, elapsed_s: float) -> None:
        """In-loop variant of the stage-exit probe (only when evaluation is NOT
        deferred): critic/actor/heuristic-agreement on exact eval episodes ->
        <run>/phase_probes.json. Under defer_eval the tagged snapshot is probed
        post-hoc instead (evaluate_checkpoints.posthoc_eval)."""
        if not self.config.phase_probes:
            return
        try:
            from experiments.process_results import agent_probe
            res = self.evaluate(self.config.n_eval_episodes)
            m = agent_probe(self.agent, self.env, res['episodes'],
                            self.heuristic_agent, self.env.config.gamma)
            if not m:
                return
            m.update({'phase': tag, 'elapsed_s': float(elapsed_s),
                      'mean_cost': float(res['mean_cost'])})
            self._phase_probe_events.append(m)
            import json as _json
            with open(os.path.join(self.logger.run_dir, 'phase_probes.json'), 'w') as f:
                _json.dump(self._phase_probe_events, f, indent=2)
            print(f"[probe:{tag}] mean_cost={res['mean_cost']:.3g} "
                  f"critic bias={m.get('bias_pct', float('nan')):+.1f}% "
                  f"actor H={m.get('actor_entropy', float('nan')):.3f} "
                  f"heur_agree={m.get('heur_agree', float('nan')):.3f}")
        except Exception as e:                       # probes must never fail a run
            print(f"[probe:{tag}] skipped: {e}")

    def _evaluate_impl(self, n_episodes: int | None = None, resume: bool = False,
                       save_episodes: bool = False, env: InfraEnv | None = None,
                       eval_seed: int | None = None) -> dict:
        """Greedy rollout using agent.act() (argmax).

        Signature and persistence protocol mirror ``Trainer.evaluate`` so PPO
        runs are directly comparable (paired CRN) to the value-based agents:

        * Full env  → shared-CRN ``"evaluation"`` phase (omits agent identity →
          identical episodes per seed across all agents) and the full
          ``T + tail_epochs`` horizon (no break on ``done`` at ``t = T``).
        * Curriculum (NullTAP simplified) env → internal ``"curriculum_eval"``
          diagnostic, never persisted.

        When ``save_episodes=True`` each completed episode is written to
        ``eval_episodes.csv`` incrementally via the same ``RunLogger`` calls
        (``start_eval`` / ``append_episode`` / ``append_agent_metrics``) used by
        ``Trainer.evaluate``. ``resume=True`` skips already-completed episodes.
        Returns ``{'mean_cost', 'std_cost', 'episodes'}`` (discounted-per-episode
        costs, per-epoch gamma = gamma_annual ** dt).
        """
        if n_episodes is None:
            n_episodes = self.config.n_eval_episodes
        env = env or self.env
        # W8 CV curriculum tripwire: evaluation must run on the REAL dynamics,
        # i.e. the instance's det_blend (composition rule). Any other value here
        # means a leaked curriculum override — fail loudly.
        assert getattr(env.config, 'det_blend', 0.0) == self.true_det_blend, \
            ("evaluate() must run on real dynamics (det_blend == the instance's "
             f"{self.true_det_blend}, got {getattr(env.config, 'det_blend', 0.0)})")

        # Full env → shared-CRN "evaluation" namespace (paired with ADP/rollout/
        # optuna). Curriculum (NullTAP simplified) env → internal diagnostic.
        is_full_env = env is self.env
        eval_phase = "evaluation" if is_full_env else "curriculum_eval"
        # Only persist for the real (full-env) evaluation; the curriculum
        # diagnostic eval is never written to eval_episodes.csv.
        persist = bool(save_episodes) and is_full_env

        # Evaluation horizon = T + tail_epochs (horizon_rollout), matching the
        # standard Trainer / optuna evaluators so PPO is directly comparable.
        tail_epochs = int(self.config.T_tail / env.config.dt)
        eval_length = env.config.T + tail_epochs

        agent = self.agent
        gamma = env.config.gamma

        # Resume: detect already-completed episodes (same protocol as Trainer).
        completed = 0
        prior_costs: list[float] = []
        if resume and persist:
            completed = self.logger.count_completed_eval_episodes()
            if completed > 0:
                print(f"Resuming evaluation: {completed}/{n_episodes} episodes already done")
                prior_costs = self.logger.load_eval_episode_costs(gamma)
        remaining = n_episodes - completed

        if remaining <= 0:
            episode_costs = prior_costs[:n_episodes]
            return {
                'mean_cost': float(np.mean(episode_costs)),
                'std_cost': float(np.std(episode_costs)),
                'episodes': [],
            }

        if persist:
            self.logger.start_eval(append=(completed > 0))

        episode_costs = []
        episodes = []

        # Pause surrogate demand tracking: whether this is the exact-env eval
        # (surrogate untouched anyway) or the F2 curriculum-env diagnostic
        # (whose costs run through the surrogate), eval queries must not count
        # as demand or trigger promotions (report §4 rule 1).
        from env.travel_model import pause_tracking
        with pause_tracking(self.travel_surrogate):
            for i in tqdm(range(remaining), desc="Evaluating", unit="ep"):
                ep_idx = completed + i
                # Reporting eval: decouple scenarios from the training seed when
                # eval_seed is configured; the curriculum diagnostic keeps the
                # env default (base_seed=None).
                # eval_seed=... overrides the configured CRN base seed for this
                # call only (2026-09-28: VALIDATION episodes for snapshot
                # selection, disjoint from the reporting/test episodes).
                _seed = self.config.eval_seed if eval_seed is None else int(eval_seed)
                env.begin_episode(eval_phase, ep_idx, _seed if is_full_env else None)
                state = env.reset()
                total_cost = 0.0
                ep_data = []

                for t in range(eval_length):
                    action = agent.act(state)
                    _step_metrics = dict(getattr(agent, 'step_metrics', None) or {})
                    next_state, cost, done = env.step(state, action)
                    c_travel, c_maint, c_risk = env.last_cost_breakdown
                    total_cost += (gamma ** t) * cost
                    ep_data.append({
                        't': t, 'state': state.copy(), 'action': action,
                        'cost': cost, 'c_travel': c_travel,
                        'c_maint': c_maint, 'c_risk': c_risk,
                        'agent_metrics': _step_metrics,
                    })
                    state = next_state
                    # No break on `done`: simulate the full T + tail_epochs horizon.

                if persist:
                    self.logger.append_episode(ep_idx, ep_data)
                    self.logger.append_agent_metrics(ep_idx, ep_data)
                episode_costs.append(total_cost)
                episodes.append(ep_data)

        all_costs = prior_costs + episode_costs
        return {
            'mean_cost': float(np.mean(all_costs)),
            'std_cost': float(np.std(all_costs)),
            'episodes': episodes,
        }
