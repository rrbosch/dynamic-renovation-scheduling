"""Exp-3 suite (W8): merged multi-link assets + gamma/markov twins.

Locks in: (1) nested asset_links load through the real config path and the
merged asset's closure hits every member edge; (2) both twins run episodes
with CRN reproducibility; (3) sigma_h = 0 makes renovation deterministic in
BOTH dynamics modes (drift duration, identical across CRN episodes); (4) the twins
are paired (same assets, lengths, costs; d_init snapped on the markov side).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
INST_GW = ROOT / 'instances' / 'instance_exp3_ana20.json'
INST_MK = ROOT / 'instances' / 'instance_exp3_ana20_mk.json'

pytestmark = pytest.mark.skipif(not INST_GW.exists(),
                                reason='exp3 instances not generated')


def _make_env(inst_path, backend='null'):
    from env.mdp import InfraEnv
    from env.network import load_anaheim
    from env.tap import make_tap
    from experiments.configs import ExperimentConfig, build_experiment
    cfg = ExperimentConfig.from_json(json.dumps({
        'network': 'anaheim', 'tap_backend': backend, 'seed': 42,
        'run_name': '_exp3_test/reactive', 'instance': str(inst_path),
        'agent': {'agent_type': 'reactive'},
        'training': {'n_episodes': 1, 'n_eval_episodes': 1, 'eval_seed': 42},
    }))
    env, agent, trainer = build_experiment(cfg)
    return env, agent


def test_merged_assets_load_and_close_all_member_edges():
    inst = json.loads(INST_GW.read_text())
    merged = [i for i, g in enumerate(inst['asset_links']) if isinstance(g, list)]
    assert merged, 'ana20 selection should contain merged chains'
    env, _ = _make_env(INST_GW)
    net = env.network
    i = merged[0]
    members = inst['asset_links'][i]
    expect = set(int(e) for l in members for e in net.link_edges[l])
    got = set(int(e) for e in net.asset_edges[i])
    assert got == expect
    # closure factor reaches every member edge
    state = env.reset()
    state.h[:] = 0.0
    state.h[i] = 1.0
    caps = env._effective_capacities(state)
    for e in expect:
        assert caps[e] == pytest.approx(
            net.nominal_capacities[e] * env.config.eta_ren)


def _run(inst_path, steps=40, seed=42):
    env, _ = _make_env(inst_path)
    env.begin_episode('evaluation', 0, 42)
    state = env.reset()
    a = np.zeros(env.config.n_assets, dtype=int)
    ds = []
    for _ in range(steps):
        state, cost, _ = env.step(state, a)
        ds.append(state.d.copy())
    return ds


def test_twins_run_and_markov_moves_on_4_state_grid():
    d_gw = _run(INST_GW)
    d_mk = _run(INST_MK)
    d0 = np.array(json.loads(INST_MK.read_text())['d_init'])
    for d in d_mk:
        off = d * 4
        assert np.all(np.abs(off - np.round(off)) < 1e-6), 'markov twin on 1/4 grid'
    # gamma twin stays continuous (check early, on not-yet-failed assets)
    early = d_gw[2]
    alive = early < 1.0
    assert alive.any()
    off = early[alive] * 4
    assert not np.allclose(off, np.round(off))
    # CRN: same run twice is identical
    d_mk2 = _run(INST_MK)
    np.testing.assert_array_equal(d_mk[-1], d_mk2[-1])


def test_twins_are_paired():
    gw = json.loads(INST_GW.read_text())
    mk = json.loads(INST_MK.read_text())
    assert gw['asset_links'] == mk['asset_links']
    assert gw['asset_lengths_m'] == mk['asset_lengths_m']
    assert gw['c_ren'] == mk['c_ren']
    assert np.all(np.asarray(gw['sigma_h']) == 0.0)
    assert mk['dynamics'] == 'markov'
    assert mk['markov_hazard'] == 'escalating'
    assert mk['markov_n_states'] == 4
    # markov d_init = snapped gamma d_init
    snap = np.minimum(np.round(np.array(gw['d_init']) * 4) / 4, 0.75)
    np.testing.assert_allclose(np.array(mk['d_init']), snap)


@pytest.mark.parametrize('inst_path', [INST_GW, INST_MK])
def test_sigma0_renovation_is_deterministic(inst_path):
    env, _ = _make_env(inst_path)
    cfg = env.config
    env.begin_episode('evaluation', 0, 42)
    state = env.reset()
    i = 0
    a = np.zeros(cfg.n_assets, dtype=int)
    a[i] = 2                                   # renovate asset 0
    state, _, _ = env.step(state, a)
    assert state.h[i] > 0
    a[i] = 0

    def _finish(st, environment):
        n = 1
        while st.h[i] > 0 and n < 500:
            st, _, _ = environment.step(st, a)
            n += 1
        return n

    n1 = _finish(state, env)
    # ~expected duration from the drift (start-of-renovation boundary
    # convention may add one epoch)
    nominal_epochs = int(np.ceil(1.0 / (cfg.mu_h[i] * cfg.dt)))
    assert abs(n1 - nominal_epochs) <= 1, (n1, nominal_epochs)
    # deterministic: a different CRN episode gives the exact same duration
    # (geometric completion would almost surely differ)
    env2, _ = _make_env(inst_path)
    env2.begin_episode('evaluation', 7, 999)
    s2 = env2.reset()
    b = np.zeros(cfg.n_assets, dtype=int)
    b[i] = 2
    s2, _, _ = env2.step(s2, b)
    b[i] = 0
    n2 = 1
    while s2.h[i] > 0 and n2 < 500:
        s2, _, _ = env2.step(s2, b)
        n2 += 1
    assert n2 == n1, (n2, n1)


def test_phase_loss_plateau_graduates_pt_and_ts(monkeypatch, capsys):
    """W8 budgets: PT (phase 0) ends on a BC-loss plateau and TS (phase 1) on
    a training-objective (EMA batch reward) plateau — deterministic via stubbed
    collection/updates, so the wall-clock plateau windows actually elapse."""
    from types import SimpleNamespace
    from experiments.configs import ExperimentConfig, build_experiment
    from training.ppo_trainer import PPOConfig
    assert PPOConfig().phase_loss_plateau_seconds == 0.0   # legacy default

    cfg = ExperimentConfig.from_json(json.dumps({
        'network': 'sioux_falls', 'tap_backend': 'null', 'seed': 42,
        'run_name': '_exp3_test/ppo_plateau',
        'instance': str(ROOT / 'instances' / 'instance_sf20.json'),
        'agent': {'agent_type': 'ppo'},
        'training': {
            'n_episodes': 64, 'eval_interval': 10**9, 'n_eval_episodes': 2,
            'time_budget': 120.0, 'update_interval': 4, 'n_workers': 1,
            'curriculum_phase0_episodes': 10_000_000,
            'curriculum_phase0_mode': 'bc',
            'curriculum_phase0_on_real_env': False,
            'curriculum_additive_travel': False,
            'phase_loss_plateau_seconds': 0.2,
            'eval_seed': 42,
        },
    }))
    env, agent, trainer = build_experiment(cfg)
    assert trainer.config.phase_loss_plateau_seconds == 0.2

    stub_roll = SimpleNamespace(rewards=[-1.0] * 12)
    monkeypatch.setattr(trainer, '_collect_phase0_rollout',
                        lambda *a, **k: stub_roll)
    monkeypatch.setattr(trainer, '_collect_batch',
                        lambda *a, **k: stub_roll)
    monkeypatch.setattr(trainer.agent, 'update_bc',
                        lambda r: {'l_bc': 1.0})        # the key update_bc returns; never improves after ep 1
    monkeypatch.setattr(trainer.agent, 'update_ppo',
                        lambda r: {'l_clip': 0.0, 'l_value': 0.0,
                                   'entropy': 0.0, 'critic_ev': 0.0})
    monkeypatch.setattr(trainer, 'evaluate',
                        lambda *a, **k: {'mean_cost': 1.0, 'std_cost': 0.0})
    monkeypatch.setattr(trainer, '_evaluate_heuristic', lambda *a, **k: 1.0)
    trainer.train()
    out = capsys.readouterr().out
    assert 'Phase 0 graduation: training loss not improved' in out
    assert '(best 1.0000)' in out     # the BC loss was read (None would leave best = inf)
    assert 'Phase 1 graduation: training objective' in out
    assert 'Phase 2: full environment training' in out


def test_surrogate_pickle_and_probes(tmp_path):
    """W8 probes: a surrogate-carrying PPO run persists travel_surrogate.pkl,
    and process_results' surrogate + critic probes produce finite bias/accuracy
    metrics from its artifacts (real sf20 TAP, tiny budget)."""
    import shutil
    from types import SimpleNamespace
    ns = '_exp3_probe_test'
    ns_dir = ROOT / 'results' / ns
    shutil.rmtree(ns_dir, ignore_errors=True)
    cfgd = {
        'network': 'sioux_falls', 'tap_backend': 'fast', 'seed': 42,
        'run_name': f'{ns}/sf20_TS_T_s42',
        'instance': 'instances/instance_sf20.json',
        'agent': {'agent_type': 'ppo'},
        'training': {
            'n_episodes': 60, 'eval_interval': 10**9, 'n_eval_episodes': 2,
            'time_budget': 70.0, 'update_interval': 4, 'n_workers': 1,
            'eval_seed': 42,
            'curriculum_phase0_episodes': 0,
            'curriculum_ts_only': True,
            'phase_loss_plateau_seconds': 8.0,
            'posthoc_eval': True, 'posthoc_eval_episodes': 3,
            'travel_surrogate': {'enabled': True, 'min_labels': 10,
                                 'refit_every': 10, 'label_every_episodes': 1,
                                 'label_top_y': 3, 'promote_after': 0,
                                 'fallback': 'additive',
                                 'feature_set': 'engineered',
                                 'target_transform': 'symlog'},
        },
    }
    cfgp = ROOT / 'configs' / '_probe_test.json'
    cfgp.write_text(json.dumps(cfgd))
    try:
        from experiments.run import _run_one
        _run_one(str(cfgp),
                 SimpleNamespace(run_name=None, resume=None, workers=None),
                 auto_resume=True)
        run_dir = ns_dir / 'sf20_TS_T_s42'
        assert (run_dir / 'travel_surrogate.pkl').exists()
        assert (run_dir / 'agent' / 'ppo_critic.pt').exists()
        assert (run_dir / 'posthoc_eval' / 'eval_episodes.csv').exists()
        # in-job probes ran on-node (the full Snellius pipeline shape)
        assert (run_dir / 'surrogate_probe.json').exists()
        assert (run_dir / 'critic_probe.json').exists()
        sj = json.loads((run_dir / 'surrogate_probe.json').read_text())
        assert sj['n_labels'] >= 10

        # namespace probes AGGREGATE the in-job JSONs (no recomputation)
        from experiments.process_results import probe_surrogate, probe_critic
        srows = probe_surrogate(ns, max_solves=25)
        assert len(srows) == 1
        r = srows[0]
        assert r['source'] == 'in-job'
        assert r['n_labels'] >= 10
        if r['note'] == '':                       # fitted + held-out found
            assert np.isfinite(r['bias_pct']) and np.isfinite(r['mape_pct'])
        crows = probe_critic(ns)
        assert len(crows) == 1
        c = crows[0]
        assert c['source'] == 'in-job'
        assert c['n_states'] >= 3 * 100           # 3 episodes x T epochs
        assert np.isfinite(c['bias_pct']) and np.isfinite(c['mae_pct'])
        assert (ns_dir / 'surrogate_probe.csv').exists()
        assert (ns_dir / 'critic_probe.csv').exists()

        # legacy path: remove the in-job JSONs -> local recomputation works
        (run_dir / 'surrogate_probe.json').unlink()
        (run_dir / 'critic_probe.json').unlink()
        srows = probe_surrogate(ns, max_solves=10)
        assert srows[0]['source'] == 'local'
        crows = probe_critic(ns)
        assert crows[0]['source'] == 'local'
        assert np.isfinite(crows[0]['bias_pct'])
    finally:
        cfgp.unlink(missing_ok=True)
        shutil.rmtree(ns_dir, ignore_errors=True)


def test_protocol_v2_pt_on_exact_probes_relaxed_tap_time_eval(capsys):
    """2026-09-07 protocol: PT collects on the EXACT env (F1 retired), phase
    probes (critic + actor + heuristic agreement) fire at the PT exit, training
    collection runs at the relaxed TAP tolerance while every evaluation runs
    strict, and the in-loop eval cadence is wall-clock based."""
    import shutil
    from types import SimpleNamespace
    from experiments.run import _run_one
    run_dir = ROOT / 'results' / '_exp3_test' / 'protocol_v2'
    shutil.rmtree(run_dir.parent, ignore_errors=True)
    cfgp = ROOT / 'configs' / '_protocol_v2_smoke.json'
    cfgp.write_text(json.dumps({
        'network': 'sioux_falls', 'tap_backend': 'fast', 'seed': 42,
        'run_name': '_exp3_test/protocol_v2',
        'instance': 'instances/instance_sf20.json',
        'agent': {'agent_type': 'ppo'},
        'training': {
            'n_episodes': 100000, 'eval_interval': 10**9, 'n_eval_episodes': 2,
            'eval_interval_seconds': 4.0,           # stats-log cadence
            'time_budget': 40.0, 'update_interval': 4, 'n_workers': 1,
            'eval_seed': 42,
            'curriculum_phase0_episodes': 3,        # PT: 3 BC episodes ...
            'curriculum_phase0_on_real_env': True,  # ... on the EXACT env
            'curriculum_additive_travel': False,
            'curriculum_phase1_max_episodes': -1,   # no TS (HT_PT_T shape)
            'travel_surrogate': {'enabled': False},
            'train_tap_rel_gap': 0.01,
            'phase_probes': True,
            'defer_eval': True,                     # NO in-loop evals ...
            'snapshot_interval_seconds': 6.0,       # ... snapshots instead
            'snapshot_eval_episodes': 2,
            'posthoc_eval': True, 'posthoc_eval_episodes': 3,
            'run_probes': False,
        },
    }))
    try:
        _run_one(str(cfgp),
                 SimpleNamespace(run_name=None, resume=None, workers=None),
                 auto_resume=True)
        out = capsys.readouterr().out
        assert '[tap] training tolerance 0.01' in out
        assert 'real env' in out                       # PT on the exact env
        assert '[probe:PT]' not in out                 # nothing probed in-loop
        assert 'eval deferred' in out                  # no in-loop evaluate()
        # use the evaluator's own finder (requires meta.json): OneDrive can
        # resurrect ghost snapshot dirs from a previous run's rmtree mid-sync
        from experiments.evaluate_checkpoints import _find_snapshots
        found = _find_snapshots(run_dir)
        snaps = [d for _, _, d, _ in found]
        tags = [t for _, _, _, t in found]
        assert 'PT' in tags and tags.count('interval') >= 1, tags   # >=1: batches ~20 s
        # post-hoc: every snapshot + the final agent scored, tagged in the curve
        rows = list(__import__('csv').DictReader(
            (run_dir / 'eval_curve.csv').open(newline='')))
        assert len(rows) == len(snaps) + 1, (len(rows), len(snaps))
        assert rows[-1]['phase'] == 'final' and int(float(rows[-1]['n'])) == 3
        assert any(r['phase'] == 'PT' and int(float(r['n'])) == 3 for r in rows)
        assert all(int(float(r['n'])) == 2 for r in rows if r['phase'] == 'interval')
        # probes computed post-hoc on the PT snapshot (incl. BC-target agreement)
        pp = json.loads((run_dir / 'phase_probes.json').read_text())
        pt = next(e for e in pp if e['phase'] == 'PT')
        for k in ('bias_pct', 'mae_pct', 'pearson', 'actor_entropy',
                  'heur_agree', 'heur_agree_acting', 'renov_per_ep'):
            assert k in pt, k
        assert 0.0 <= pt['heur_agree'] <= 1.0
        assert any(e['phase'] == 'final' for e in pp)
        assert (snaps[0] / 'probe.json').exists()
        # deferred stats logging still produced phase-2 rows at the cadence
        rows = list(__import__('csv').DictReader(
            (run_dir / 'training_log.csv').open(newline='')))
        assert sum(1 for r in rows if r.get('phase') == '2') >= 1, len(rows)
    finally:
        cfgp.unlink(missing_ok=True)
        shutil.rmtree(run_dir.parent, ignore_errors=True)
