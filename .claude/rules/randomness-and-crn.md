---
paths:
  - "env/**"
  - "agents/**"
  - "training/**"
---

# Randomness, phase-keyed noise & common random numbers (CRN)

Deep reference for the environment's stateless RNG. The one-line always-on principle ("no
global random state; environment randomness is stateless and phase-keyed") is in
`.claude/CLAUDE.md` §8; the mechanics are below.

## Noise is supplied by the caller, not drawn inside

`stochastic_transition(s_post, t, noise)` takes `noise = (u, eps)`, each `(N,)`. **All
randomness is stateless and phase-keyed** via `env.noise.keyed_philox(*key_parts)` (blake2b →
Philox); there is **no mutable `env.rng`**. Before each episode the caller invokes
`env.begin_episode(phase, episode_idx, base_seed=None)`, which arms two episode-scoped
generators keyed on `("transition"/"reset", phase, seed, episode_idx)`. `env.step` then pulls
`(u, eps)` from the transition generator and `reset()` samples `d_init` from the reset
generator. The **phase tag** (`"training"`, `"evaluation"`, `"warmstart"`, `"optuna_trial"`,
`"rollout"`, ...) makes streams structurally independent: an agent's internal `"rollout"` sims
can never coincide with the real `"evaluation"` transitions (no clairvoyance). Episodes are a
pure function of `(phase, seed, episode_idx)` → reproducible, resume-safe, and
parallelism-invariant; no env RNG is checkpointed. **Evaluation uses shared CRN across
agents**: the eval key omits agent identity, so every agent sees identical episodes/initial
conditions per seed (paired comparison). `reset()` auto-begins a `"default"` episode if
`begin_episode` was not called (keeps ad-hoc/test use deterministic).

## Rollout agents and CRN

Rollout agents (`MonteCarloRolloutAgent`, `SequentialMCRolloutAgent`, `DCLAgent`) derive
`noise` via `agents.rollout.rollout_noise`, now keyed `("rollout", seed, root-state,
decision-epoch, rollout-index)` on the same `keyed_philox` primitive. Because the key
**excludes the candidate action**, every candidate at a decision step replays identical noise →
**common random numbers (CRN)**. The Gamma uses the inverse-CDF transform
(`scipy.special.gammaincinv`) so a shared uniform maps to the same quantile regardless of the
action-dependent shape — exact CRN with fixed per-asset randomness consumption (no
rejection-sampling desync). Rollout agents hold no mutable rng state (their `save`/`load` are
no-ops).
