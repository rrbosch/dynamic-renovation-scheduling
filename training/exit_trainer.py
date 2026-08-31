"""Expert Iteration (ExIt) trainer: amortize rollout improvement into the PPO actor.

Round-5 arm A (campaign report §9f). Round 4 showed the two halves separately:
the sequential-MC rollout wrapper improves the frozen ppo_surr champion by a
paired +5.3% (seqroll_ppo, 2733M) — but is ~45 min/episode at eval; and DCL's
attempt to amortize rollout labels into an XGBoost classifier collapses
(dcl_ppo0: 2936M → 4346M) because the from-scratch classifier's imitation gap
exceeds the rollout gain. ExIt closes the loop with an apprentice that has NO
representation gap: the PPO actor IS the expert's base policy, so each
iteration's rollout labels are a small correction learned by warm-started
gradient BC, not a from-scratch re-imitation.

Loop per iteration:
  1. EXPERT   = SequentialMCRolloutAgent (adaptive Wilcoxon, CRN, short
                horizon) wrapped around the CURRENT actor.
  2. COLLECT  n_label_episodes episodes, stepping the env under the expert's
                label (ExIt convention — the improved policy generates the
                data distribution; phase "exit_collect", parallel workers).
  3. AGGREGATE labels across ALL iterations without eviction (true DAgger,
                Ross et al. 2011 — no-regret stability against the round-4
                iteration drift).
  4. APPRENTICE: PPOAgent.bc_fit on the aggregate (actor-only cross-entropy).
  5. GATE     : promote the fine-tuned actor only if it beats the incumbent's
                cached score on a paired-CRN "gate" block; else restore the
                incumbent's weights (accept-if-better — iteration is not
                monotone here, see §9e finding 2; rejected labels stay in the
                aggregate for the next iteration).

References
----------
- Anthony, T., Tian, Z., Barber, D. (2017). "Thinking Fast and Slow with Deep
  Learning and Tree Search." NeurIPS. — Expert iteration.
- Silver, D. et al. (2017). "Mastering the game of Go without human
  knowledge." Nature 550. — Search-improvement + policy distillation loop.
- Ross, S., Gordon, G., Bagnell, J.A. (2011). "A Reduction of Imitation
  Learning and Structured Prediction to No-Regret Online Learning." AISTATS.
  — DAgger label aggregation.
- Kakade, S., Langford, J. (2002). "Approximately Optimal Approximate
  Reinforcement Learning." ICML. — Conservative (gated) policy updates.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import time
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from env.mdp import InfraEnv
from training.trainer import _init_worker, _run_eval_episode


def _make_expert(ppo_agent, env: InfraEnv, cfg: 'ExItConfig', seed: int):
    """Sequential-MC rollout expert around the current actor (the seqroll_ppo
    construction, with the horizon/budget of the ExIt config)."""
    from agents.rollout import SequentialMCRolloutAgent
    return SequentialMCRolloutAgent(
        rollout_policy=ppo_agent,
        env=env,
        n_rollouts=cfg.n_rollouts,
        rollout_horizon=cfg.rollout_horizon,
        seed=seed,
        action_threshold=cfg.action_threshold,
        initial_action='policy',
        selection=cfg.rollout_selection,
        p_threshold=cfg.p_threshold,
        min_rollouts=cfg.min_rollouts,
        max_rollouts=cfg.max_rollouts,
        rollout_batch=cfg.rollout_batch,
    )


def _run_exit_label_episode(args):
    """Worker: one expert-labeled episode. Steps under the expert label
    (phase "exit_collect", keyed on (iteration, global episode) — worker-
    assignment invariant). Returns (states, labels)."""
    (ppo_agent, env_config, network, tap_backend, base_seed, iteration,
     global_ep, exit_cfg, eval_length) = args
    from env.tap import make_tap
    env = InfraEnv(network, make_tap(network, backend=tap_backend), env_config,
                   rng_seed=base_seed)
    ppo_agent._env = env                      # rebind the actor's env handle
    expert = _make_expert(ppo_agent, env, exit_cfg, base_seed + iteration)
    env.begin_episode("exit_collect", iteration * 1_000_000 + global_ep, base_seed)
    s = env.reset()
    states, labels = [], []
    for _ in range(eval_length):
        label = expert.act(s)
        states.append(s.copy())
        labels.append(np.asarray(label, dtype=np.int64))
        s, _, _ = env.step(s, label)
    return states, labels


@dataclass
class ExItConfig:
    n_iterations: int = 5
    n_label_episodes: int = 10       # expert-labeled episodes per iteration
    # Expert (rollout) budget — short horizon is what makes labeling affordable
    rollout_horizon: int | None = 10
    n_rollouts: int = 30
    rollout_selection: str = 'adaptive'
    p_threshold: float = 0.02
    min_rollouts: int = 20
    max_rollouts: int = 100
    rollout_batch: int = 5
    action_threshold: float = 0.5
    # Apprentice (BC) step
    bc_epochs: int = 30
    bc_entropy_coef: float = 1e-3
    # Gate
    gate_episodes: int = 16
    # Bookkeeping (mirrors DCLConfig)
    n_eval_episodes: int = 50
    eval_interval: int = 1
    time_budget: float = 86400.0
    T_tail: float = 10.0
    seed: int = 0
    # CRN base seed for the reporting "evaluation" phase; None (legacy) = `seed`.
    eval_seed: int | None = None
    config_hash: str = ''
    n_workers: int = 1
    snapshot_interval_seconds: float = 0.0
    defer_eval: bool = False
    tap_backend: str = 'fast'


class ExItTrainer:
    """Expert-iteration loop around a (pretrained) PPOAgent."""

    def __init__(self, agent, env: InfraEnv, config: ExItConfig, logger):
        self.agent = agent                     # PPOAgent (apprentice + deployed policy)
        self.env = env
        self.config = config
        self.logger = logger
        self.seed = config.seed
        self.eval_seed = config.seed if config.eval_seed is None else int(config.eval_seed)
        self._tap_backend = config.tap_backend
        self._dagger_states: list = []
        self._dagger_labels: list = []
        self._dagger_iters: list = []          # provenance per label (diagnostics)
        self._gate_incumbent_score: float | None = None
        self._last_checkpoint_dir: str | None = None
        self._last_snapshot_wall: float = 0.0

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self, start_ep: int = 0, already_elapsed: float = 0.0) -> None:
        cfg = self.config
        env = self.env
        t_start = time.monotonic()
        self._last_snapshot_wall = already_elapsed
        tail_epochs = int(cfg.T_tail / env.config.dt)
        eval_length = env.config.T + tail_epochs

        it = start_ep - 1
        for it in range(start_ep, cfg.n_iterations):
            elapsed = already_elapsed + (time.monotonic() - t_start)
            if cfg.time_budget and elapsed >= cfg.time_budget:
                print(f"[ExIt] Time budget reached after {it} iterations.")
                break

            # 0. Incumbent score (once; also after resume)
            if self._gate_incumbent_score is None:
                self._gate_incumbent_score = self._gate_eval()
                print(f"[ExIt] incumbent gate score: {self._gate_incumbent_score:.4e}")

            # 1+2. Expert labeling under the CURRENT actor
            t0 = time.monotonic()
            states, labels = self._collect(it, eval_length)
            print(f"[ExIt] iter {it}: {len(states)} expert labels "
                  f"({time.monotonic() - t0:.0f}s, horizon={cfg.rollout_horizon}).")

            # 3. DAgger aggregation (unbounded)
            self._dagger_states.extend(states)
            self._dagger_labels.extend(labels)
            self._dagger_iters.extend([it] * len(states))

            # 4. Apprentice BC on the aggregate (actor-only; incumbent weights saved first)
            incumbent = copy.deepcopy(self.agent.actor._model.state_dict())
            stats = self.agent.bc_fit(self._dagger_states,
                                      np.stack(self._dagger_labels),
                                      epochs=cfg.bc_epochs,
                                      entropy_coef=cfg.bc_entropy_coef)

            # 5. Gate: accept-if-better on the paired-CRN block
            cand = self._gate_eval()
            promoted = cand <= self._gate_incumbent_score
            if promoted:
                self._gate_incumbent_score = cand
            else:
                self.agent.actor._model.load_state_dict(incumbent)
            print(f"[ExIt] iter {it}: gate candidate={cand:.4e} "
                  f"incumbent={self._gate_incumbent_score:.4e} -> "
                  f"{'PROMOTE' if promoted else 'reject'} "
                  f"(bc_acc={stats['bc_train_acc']:.3f}, "
                  f"acting_acc={stats['bc_train_acc_acting']:.3f})")

            row = {'iteration': it, 'n_labels_new': len(states),
                   'n_labels_total': len(self._dagger_states),
                   'gate_candidate': cand,
                   'gate_incumbent': self._gate_incumbent_score,
                   'gate_promoted': int(promoted), **stats}
            if not cfg.defer_eval and ((it + 1) % cfg.eval_interval == 0
                                       or it == cfg.n_iterations - 1):
                results = self.evaluate(cfg.n_eval_episodes)
                row['mean_cost'] = results['mean_cost']
                row['std_cost'] = results['std_cost']
                print(f"[ExIt] iter {it} | mean_cost={results['mean_cost']:.4e} "
                      f"± {results['std_cost']:.4e}")
            self.logger.log_step(it + 1, row)

            elapsed = already_elapsed + (time.monotonic() - t_start)
            self._save_checkpoint(it, elapsed)
            self._save_snapshot(it, elapsed)   # every iteration (few, valuable)

        self._mark_complete()

    def _collect(self, iteration: int, eval_length: int):
        cfg = self.config
        env = self.env
        if cfg.n_workers > 1:
            from multiprocessing import get_context
            args_list = [
                (self.agent, env.config, env.network, self._tap_backend,
                 self.seed, iteration, i, cfg, eval_length)
                for i in range(cfg.n_label_episodes)
            ]
            ctx = get_context('spawn')
            states, labels = [], []
            with ctx.Pool(processes=cfg.n_workers, initializer=_init_worker) as pool:
                for st, lb in pool.map(_run_exit_label_episode, args_list):
                    states.extend(st)
                    labels.extend(lb)
            return states, labels
        states, labels = [], []
        expert = _make_expert(self.agent, env, cfg, self.seed + iteration)
        for i in tqdm(range(cfg.n_label_episodes), desc="ExIt labeling", unit="ep"):
            env.begin_episode("exit_collect", iteration * 1_000_000 + i, self.seed)
            s = env.reset()
            for _ in range(eval_length):
                label = expert.act(s)
                states.append(s.copy())
                labels.append(np.asarray(label, dtype=np.int64))
                s, _, _ = env.step(s, label)
        return states, labels

    # ------------------------------------------------------------------
    # Gate + evaluation
    # ------------------------------------------------------------------

    def _gate_eval(self) -> float:
        """Mean discounted cost of the CURRENT actor on the paired-CRN gate
        block (phase "gate" — disjoint from exit_collect, rollout, and the
        reporting evaluation)."""
        cfg = self.config
        env = self.env
        tail_epochs = int(cfg.T_tail / env.config.dt)
        eval_length = env.config.T + tail_epochs
        n = cfg.gate_episodes
        if cfg.n_workers > 1:
            from multiprocessing import get_context
            args_list = [(self.agent, env.config, env.network, self._tap_backend,
                          self.seed, i, eval_length, "gate") for i in range(n)]
            ctx = get_context('spawn')
            with ctx.Pool(processes=cfg.n_workers, initializer=_init_worker) as pool:
                costs = [c for _, c, _ in pool.imap_unordered(_run_eval_episode, args_list)]
            return float(np.mean(costs))
        costs = []
        gamma = env.config.gamma
        for i in range(n):
            env.begin_episode("gate", i)
            state = env.reset()
            total = 0.0
            for t in range(eval_length):
                action = self.agent.act(state)
                state, cost, _ = env.step(state, action)
                total += (gamma ** t) * cost
            costs.append(total)
        return float(np.mean(costs))

    def evaluate(self, n_episodes: int | None = None, resume: bool = False,
                 save_episodes: bool = False) -> dict:
        """Shared-CRN evaluation of the deployed actor (mirrors DCLTrainer)."""
        cfg = self.config
        if n_episodes is None:
            n_episodes = cfg.n_eval_episodes
        env = self.env
        gamma = env.config.gamma
        tail_epochs = int(cfg.T_tail / env.config.dt)
        eval_length = env.config.T + tail_epochs
        persist = bool(save_episodes)
        if persist:
            self.logger.start_eval(append=False)
        episode_costs, episodes = [], []
        if cfg.n_workers > 1:
            from multiprocessing import get_context
            args_list = [(self.agent, env.config, env.network, self._tap_backend,
                          self.eval_seed, i, eval_length) for i in range(n_episodes)]
            ctx = get_context('spawn')
            _by_idx: dict[int, tuple[float, list]] = {}
            with ctx.Pool(processes=cfg.n_workers, initializer=_init_worker) as pool:
                for ep_idx, cost, ep_data in tqdm(
                        pool.imap_unordered(_run_eval_episode, args_list),
                        total=n_episodes, desc="Evaluating", unit="ep"):
                    if persist:
                        self.logger.append_episode(ep_idx, ep_data)
                    _by_idx[ep_idx] = (cost, ep_data)
            # CRN-episode order (see Trainer.evaluate): position i == CRN episode i.
            for _idx in sorted(_by_idx):
                cost, ep_data = _by_idx[_idx]
                episode_costs.append(cost)
                episodes.append(ep_data)
        else:
            for i in tqdm(range(n_episodes), desc="Evaluating", unit="ep"):
                env.begin_episode("evaluation", i, self.eval_seed)
                state = env.reset()
                total, ep_data = 0.0, []
                for t in range(eval_length):
                    action = self.agent.act(state)
                    next_state, cost, _ = env.step(state, action)
                    c_travel, c_maint, c_risk = env.last_cost_breakdown
                    total += (gamma ** t) * cost
                    ep_data.append({'t': t, 'state': state.copy(), 'action': action,
                                    'cost': cost, 'c_travel': c_travel,
                                    'c_maint': c_maint, 'c_risk': c_risk,
                                    'agent_metrics': {}})
                    state = next_state
                if persist:
                    self.logger.append_episode(i, ep_data)
                episode_costs.append(total)
                episodes.append(ep_data)
        return {'mean_cost': float(np.mean(episode_costs)),
                'std_cost': float(np.std(episode_costs)), 'episodes': episodes}

    # ------------------------------------------------------------------
    # Persistence (mirrors DCLTrainer's ep_<N> layout so run.py auto-resume works)
    # ------------------------------------------------------------------

    def _save_checkpoint(self, it: int, elapsed: float) -> None:
        import pickle
        ckpt_dir = os.path.join(str(self.logger.run_dir), 'checkpoints', f'ep_{it}')
        agent_dir = os.path.join(ckpt_dir, 'agent')
        os.makedirs(agent_dir, exist_ok=True)
        metadata = {'episode': it, 'elapsed_seconds': elapsed,
                    'config_hash': self.config.config_hash,
                    'gate_incumbent_score': self._gate_incumbent_score}
        meta_path = os.path.join(ckpt_dir, 'metadata.json')
        with open(meta_path, 'w') as f:
            json.dump(metadata, f)
        shutil.copy2(meta_path, os.path.join(ckpt_dir, 'metadata_backup.json'))
        self.agent.save(agent_dir)
        tmp = os.path.join(ckpt_dir, 'dagger.pkl.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump({'states': self._dagger_states,
                         'labels': self._dagger_labels,
                         'iters': self._dagger_iters}, f)
        os.replace(tmp, os.path.join(ckpt_dir, 'dagger.pkl'))
        if self._last_checkpoint_dir and os.path.exists(self._last_checkpoint_dir) \
                and self._last_checkpoint_dir != ckpt_dir:
            shutil.rmtree(self._last_checkpoint_dir, ignore_errors=True)
        self._last_checkpoint_dir = ckpt_dir
        print(f"[Checkpoint] ExIt iteration {it} -> {ckpt_dir}")

    def load_checkpoint(self, checkpoint_dir: str) -> int:
        import pickle
        with open(os.path.join(checkpoint_dir, 'metadata.json')) as f:
            metadata = json.load(f)
        self.agent.load(os.path.join(checkpoint_dir, 'agent'))
        dag_path = os.path.join(checkpoint_dir, 'dagger.pkl')
        if os.path.exists(dag_path):
            with open(dag_path, 'rb') as f:
                d = pickle.load(f)
            self._dagger_states = d['states']
            self._dagger_labels = d['labels']
            self._dagger_iters = d['iters']
        self._gate_incumbent_score = metadata.get('gate_incumbent_score')
        it = metadata['episode']
        print(f"[Checkpoint] ExIt resumed from iteration {it} "
              f"({len(self._dagger_states)} aggregated labels)")
        return it + 1

    def _save_snapshot(self, it: int, elapsed: float) -> None:
        if self.config.snapshot_interval_seconds < 0:
            return
        snap_dir = os.path.join(str(self.logger.run_dir), 'snapshots', f't_{int(elapsed)}s')
        agent_dir = os.path.join(snap_dir, 'agent')
        os.makedirs(agent_dir, exist_ok=True)
        self.agent.save(agent_dir)
        with open(os.path.join(snap_dir, 'meta.json'), 'w') as f:
            json.dump({'episode': int(it), 'elapsed_seconds': round(float(elapsed), 1),
                       'config_hash': self.config.config_hash}, f)

    def _mark_complete(self) -> None:
        if self._last_checkpoint_dir and os.path.exists(self._last_checkpoint_dir):
            meta_path = os.path.join(self._last_checkpoint_dir, 'metadata.json')
            try:
                with open(meta_path) as f:
                    metadata = json.load(f)
                metadata['complete'] = True
                with open(meta_path, 'w') as f:
                    json.dump(metadata, f)
                shutil.copy2(meta_path,
                             os.path.join(self._last_checkpoint_dir, 'metadata_backup.json'))
            except Exception as exc:
                print(f"[Checkpoint] could not mark complete: {exc}")
