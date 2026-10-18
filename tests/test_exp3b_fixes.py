"""exp3b-ladder-v2 post-mortem fixes (2026-09-28; EXPERIMENTS.md W8):

1. TS warm-up: a TS-only arm (no PT) whose 2N seed labels are below
   travel_surrogate.min_labels used to start Phase 1 on an UNFITTED surrogate
   whose spawn workers have no fallback -> RuntimeError in the first batch
   (every TS_T / CVTS_T run at N <= 40 died at t=0 in both exp3b batches).
   Now the trainer harvests real-env episodes and fits before Phase 1.
2. Phase-2 label-store freeze: the exact-env phase harvested every solve into
   the store, which was pickled into all workers every batch -> OOM ~40 h in
   at N >= 40. The store is now frozen at the Phase-2 boundary.
3. Post-hoc order + deadline: final agent first, tagged exits, then interval
   snapshots coarse-to-fine; entries that would cross the job deadline are
   skipped; already-scored entries can be kept (skip_existing).
4. Eval-only registry entries (posthoc_only) for hpc/run_task.py.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _ts_only_cfg(run_name, *, min_labels=100, n_workers=1, budget=40.0,
                 extra_training=None):
    """TS_T-shaped config on sf20 (N=20 -> 40 seed labels < min_labels=100:
    exactly the exp3b failure case) with the null TAP backend."""
    tr = {
        'n_episodes': 200, 'eval_interval': 10**9, 'n_eval_episodes': 2,
        'time_budget': budget, 'update_interval': 4, 'n_workers': n_workers,
        'eval_seed': 42,
        'curriculum_phase0_episodes': 0,
        'curriculum_ts_only': True,
        'curriculum_phase_budget_frac': 0.5,
        'phase_loss_plateau_seconds': 3.0,
        'defer_eval': True, 'snapshot_interval_seconds': 4.0,
        'posthoc_eval': False,
        'travel_surrogate': {'enabled': True, 'min_labels': min_labels,
                             'refit_every': 10, 'label_every_episodes': 1,
                             'label_top_y': 3, 'promote_after': 0,
                             'fallback': 'exact',
                             'feature_set': 'engineered',
                             'target_transform': 'symlog'},
    }
    tr.update(extra_training or {})
    return {
        'network': 'sioux_falls', 'tap_backend': 'null', 'seed': 42,
        'run_name': run_name,
        'instance': 'instances/instance_sf20.json',
        'agent': {'agent_type': 'ppo'},
        'training': tr,
    }


def _build(cfgd):
    from experiments.configs import ExperimentConfig, build_experiment
    return build_experiment(ExperimentConfig.from_json(json.dumps(cfgd)))


@pytest.fixture
def ns_dir():
    d = ROOT / 'results' / '_exp3b_fix_test'
    shutil.rmtree(d, ignore_errors=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_config_defaults_and_passthrough():
    from training.ppo_trainer import PPOConfig
    assert PPOConfig().curriculum_ts_warmup_episodes == 16
    assert PPOConfig().harvest_labels_phase2 is False
    env, agent, trainer = _build(_ts_only_cfg(
        '_exp3b_fix_test/cfg', extra_training={'curriculum_ts_warmup_episodes': 3,
                                               'harvest_labels_phase2': True}))
    assert trainer.config.curriculum_ts_warmup_episodes == 3
    assert trainer.config.harvest_labels_phase2 is True


def test_ts_only_arm_below_min_labels_warms_up_and_trains(ns_dir, capsys):
    """The exp3b failure case: 2N = 40 seed labels < min_labels = 100, no PT.
    Before the fix Phase 1's first batch raised in the workers; now the
    warm-up harvests real-env episodes, fits, and the run completes with a
    frozen store in Phase 2."""
    env, agent, trainer = _build(_ts_only_cfg('_exp3b_fix_test/ts_warm'))
    ts = trainer.travel_surrogate
    assert ts is not None and not ts.fitted and ts.n_labels == 40
    trainer.train()
    out = capsys.readouterr().out
    assert 'TS warm-up' in out and 'fitted' in out
    assert 'Phase 1: PPO acting on simplified env' in out
    assert 'label store frozen for Phase 2' in out
    assert 'Phase 2: full environment training' in out
    assert 'RuntimeError' not in out
    ev = json.loads((ns_dir / 'ts_warm' / 'phase_timing.json').read_text())
    phases = [e['phase'] for e in ev]
    assert phases.index('TSW') < phases.index('TS') < phases.index('T')
    tsw = next(e for e in ev if e['phase'] == 'TSW')
    assert tsw['episodes'] >= 16 and tsw['n_labels'] >= 100
    # the store did not grow during Phase 2 (sequential path: sink detached)
    assert ts.n_labels == trainer._n_labels_phase2_start
    assert getattr(env, '_travel_label_sink', None) is not None   # restored after train()


def test_warmup_off_raises_in_parent_not_workers(ns_dir):
    env, agent, trainer = _build(_ts_only_cfg(
        '_exp3b_fix_test/ts_noWarm',
        extra_training={'curriculum_ts_warmup_episodes': 0}))
    with pytest.raises(RuntimeError, match='UNFITTED surrogate'):
        trainer.train()


def test_arm_with_pt_is_unchanged_by_warmup(ns_dir, capsys):
    """HT_PT_TS_T-shaped: PT seeds the store past min_labels, so the warm-up
    is a no-op (no TSW phase event)."""
    env, agent, trainer = _build(_ts_only_cfg(
        '_exp3b_fix_test/pt_ts', min_labels=10,
        extra_training={'curriculum_phase0_episodes': 6,
                        'curriculum_phase0_mode': 'bc',
                        'curriculum_phase0_on_real_env': True,
                        'curriculum_ts_only': False}))
    trainer.train()
    out = capsys.readouterr().out
    assert 'TS warm-up' not in out
    ev = json.loads((ns_dir / 'pt_ts' / 'phase_timing.json').read_text())
    assert 'TSW' not in [e['phase'] for e in ev]
    assert [e['phase'] for e in ev if e['phase'] in ('PT', 'TS', 'T')] == ['PT', 'TS', 'T']


def test_phase2_legacy_harvest_switch(ns_dir, capsys):
    """harvest_labels_phase2=True restores the old behaviour (store may grow
    in Phase 2; the freeze line is not printed)."""
    env, agent, trainer = _build(_ts_only_cfg(
        '_exp3b_fix_test/ts_legacy', extra_training={'harvest_labels_phase2': True}))
    trainer.train()
    out = capsys.readouterr().out
    assert 'label store frozen' not in out
    assert trainer.travel_surrogate.n_labels >= trainer._n_labels_phase2_start


def test_collect_batch_spawn_path_ships_no_surrogate_when_frozen(ns_dir):
    """Spawn workers of the REAL env receive the surrogate only while
    harvesting: with the gate closed no worker delta reaches the store."""
    env, agent, trainer = _build(_ts_only_cfg('_exp3b_fix_test/spawn', n_workers=2))
    ts = trainer.travel_surrogate
    trainer._harvest_labels = False
    n0 = ts.n_labels
    trainer._collect_batch(trainer.env, 'training', 0, 2)
    assert ts.n_labels == n0
    trainer._harvest_labels = True
    trainer._collect_batch(trainer.env, 'training', 2, 2)
    assert ts.n_labels >= n0        # harvest path is intact (grows on a real TAP)


def test_bisection_order_and_entry_order():
    from experiments.evaluate_checkpoints import _bisection_order, _order_entries
    for n in range(0, 12):
        o = _bisection_order(n)
        assert sorted(o) == list(range(n))
    assert _bisection_order(9)[:3] == [0, 8, 4]
    e = [(100, 1, 'interval', None, None, 10), (0, 0, 'PT', None, None, 50),
         (200, 2, 'interval', None, None, 10), (300, 3, 'final', None, None, 50),
         (150, 1, 'TS', None, None, 50), (250, 2, 'interval', None, None, 10)]
    assert [x[2] + str(x[0]) for x in _order_entries(e)] == \
        ['final300', 'PT0', 'TS150', 'interval100', 'interval250', 'interval200']


def test_posthoc_final_first_deadline_and_skip_existing(ns_dir, monkeypatch, capsys):
    """Standalone post-hoc pass on a finished tiny run: (1) the final agent is
    evaluated first and interval snapshots are skipped once the deadline
    projection fails; (2) a second pass with skip_existing keeps what the
    first pass scored and fills the rest; the curve is chronological."""
    cfgd = _ts_only_cfg('_exp3b_fix_test/ph', budget=30.0)
    env, agent, trainer = _build(cfgd)
    trainer.train()
    trainer.logger.save_agent(agent)
    run_dir = ns_dir / 'ph'
    snaps = sorted((run_dir / 'snapshots').glob('t_*s'))
    assert len(snaps) >= 3
    cfgp = ROOT / 'configs' / '_exp3b_fix_test_ph.json'
    cfgp.write_text(json.dumps(cfgd))
    try:
        from experiments.evaluate_checkpoints import posthoc_eval
        # pass 1: deadline = now + margin + a hair -> only the first entry (the
        # final agent, evaluated before any projection exists) runs
        monkeypatch.setenv('SLURM_JOB_END_TIME', str(time.time() + 900.0 + 1.0))
        res = posthoc_eval(str(cfgp), n_episodes=2, snapshot_eval_episodes=1,
                           save_episodes=True, probes=False)
        assert res['n_done'] == 1
        assert res['n_skipped_deadline'] == len(snaps)
        assert (run_dir / 'posthoc_eval' / 'eval_summary.csv').exists()
        assert not any((d / 'eval_summary.csv').exists() for d in snaps)
        # pass 2: no deadline, skip_existing -> final kept, snapshots scored
        monkeypatch.delenv('SLURM_JOB_END_TIME')
        res = posthoc_eval(str(cfgp), n_episodes=2, snapshot_eval_episodes=1,
                           save_episodes=True, probes=False, skip_existing=True)
        out = capsys.readouterr().out
        assert '[final] kept' in out
        assert res['n_done'] == len(snaps) and res['n_skipped_deadline'] == 0
        rows = [r for r in (run_dir / 'eval_curve.csv').read_text().splitlines()[1:] if r]
        assert len(rows) == len(snaps) + 1
        el = [float(r.split(',')[0]) for r in rows]
        assert el == sorted(el) and rows[-1].endswith(',final')
    finally:
        cfgp.unlink(missing_ok=True)


def test_evaluate_eval_seed_override(ns_dir):
    """trainer.evaluate(eval_seed=...) draws a different CRN episode set than
    the configured test seed (and is reproducible), on the full env only."""
    env, agent, trainer = _build(_ts_only_cfg('_exp3b_fix_test/seed'))
    a = trainer.evaluate(n_episodes=2)['episodes']
    b = trainer.evaluate(n_episodes=2)['episodes']
    c = trainer.evaluate(n_episodes=2, eval_seed=42 + 1000)['episodes']
    d = trainer.evaluate(n_episodes=2, eval_seed=42 + 1000)['episodes']
    da = np.stack([s['state'].d for s in a[0]]); db = np.stack([s['state'].d for s in b[0]])
    dc = np.stack([s['state'].d for s in c[0]]); dd = np.stack([s['state'].d for s in d[0]])
    assert np.array_equal(da, db) and np.array_equal(dc, dd)
    assert not np.array_equal(da, dc)
    e = trainer.evaluate(n_episodes=2, eval_seed=42)['episodes']
    assert np.array_equal(da, np.stack([s['state'].d for s in e[0]]))


def test_posthoc_select_on_validation(ns_dir, capsys):
    """decision #14: snapshots + the final agent are scored on the validation
    seed (eval_meta.json records it), the best one is evaluated on the test
    seed -> posthoc_eval_selected/ + selected.json; the final agent's test
    evaluation is always present; --policy selected in process_results reads
    the selected policy; a second pass with skip_existing re-evaluates nothing
    that was scored on the right seed."""
    cfgd = _ts_only_cfg('_exp3b_fix_test/sel', budget=30.0)
    env, agent, trainer = _build(cfgd)
    trainer.train()
    trainer.logger.save_agent(agent)
    run_dir = ns_dir / 'sel'
    snaps = sorted((run_dir / 'snapshots').glob('t_*s'))
    assert len(snaps) >= 3
    cfgp = ROOT / 'configs' / '_exp3b_fix_test_sel.json'
    cfgp.write_text(json.dumps(cfgd))
    try:
        from experiments.evaluate_checkpoints import posthoc_eval
        res = posthoc_eval(str(cfgp), n_episodes=3, snapshot_eval_episodes=2,
                           save_episodes=True, probes=False, select_on_validation=True)
        sel = res['selected']
        assert sel is not None and sel['validation_seed'] == 1042
        assert sel['n_candidates'] == len(snaps) + 1          # snapshots + final_val
        assert (run_dir / 'posthoc_eval' / 'eval_summary.csv').exists()
        assert json.loads((run_dir / 'posthoc_eval' / 'eval_meta.json').read_text())['eval_seed'] == 42
        for d in snaps:
            m = json.loads((d / 'eval_meta.json').read_text())
            tagged = json.loads((d / 'meta.json').read_text()).get('phase') in ('PT', 'TS')
            assert m['eval_seed'] == 1042 and m['kind'] == 'validation'
            assert m['n'] == (3 if tagged else 2)      # tagged exits keep n_episodes
        sj = json.loads((run_dir / 'selected.json').read_text())
        assert sj['tag'] == sel['tag']
        if sel['tag'] == 'final_val':
            assert sj['test_dir'].endswith('posthoc_eval')
        else:
            assert (run_dir / 'posthoc_eval_selected' / 'eval_summary.csv').exists()
            assert (run_dir / 'posthoc_eval_selected' / 'eval_episodes.csv').exists()
            n_rows = len((run_dir / 'posthoc_eval_selected' / 'eval_summary.csv')
                         .read_text().splitlines()) - 1
            assert n_rows == 3                                  # test episodes, n_episodes
        # process_results: --policy selected reads the selected policy
        from experiments import process_results as pr
        pr.process('_exp3b_fix_test', baseline=None, policy='selected')
        assert (ns_dir / 'summary_selected.csv').exists()
        src = pr._EVAL_SOURCE['sel']
        assert src.startswith('selected')
        pr.process('_exp3b_fix_test', baseline=None, policy='final')
        assert pr._EVAL_SOURCE['sel'] == 'posthoc'
        # second pass: everything kept (validation-seed meta matches), nothing re-run
        capsys.readouterr()
        res2 = posthoc_eval(str(cfgp), n_episodes=3, snapshot_eval_episodes=2,
                            save_episodes=True, probes=False, select_on_validation=True,
                            skip_existing=True)
        assert res2['n_done'] == 0
        assert res2['selected']['tag'] == sel['tag']
    finally:
        cfgp.unlink(missing_ok=True)


def test_run_task_posthoc_only_entry_dry_run(tmp_path):
    reg = tmp_path / 'reg.json'
    reg.write_text(json.dumps([{'config': 'configs/exp3b_ana20_T_s42.json',
                                'run_name': None, 'seed': None,
                                'posthoc_only': True}]))
    r = subprocess.run([sys.executable, str(ROOT / 'hpc' / 'run_task.py'),
                        '--expe_id=0', '--registry', str(reg), '--dry-run'],
                       capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    assert r.returncode == 0, r.stderr
    assert 'posthoc_only' in r.stdout and '--dry-run' in r.stdout


def test_posthoc_provisional_selection_survives_kill(ns_dir, monkeypatch):
    """2026-10-18: a pass killed by the walltime mid-snapshot leaves a PROVISIONAL
    selected.json (best validation entry so far, no test evaluation); process_results
    --policy selected then falls back to the final policy with the source
    'posthoc(selection pending)'; the eval-only re-run (skip_existing) completes
    the record; _PROJ_SAFETY scales the deadline projection."""
    import experiments.evaluate_checkpoints as ec
    cfgd = _ts_only_cfg('_exp3b_fix_test/prov', budget=30.0)
    env, agent, trainer = _build(cfgd)
    trainer.train()
    trainer.logger.save_agent(agent)
    run_dir = ns_dir / 'prov'
    snaps = sorted((run_dir / 'snapshots').glob('t_*s'))
    assert len(snaps) >= 3
    cfgp = ROOT / 'configs' / '_exp3b_fix_test_prov.json'
    cfgp.write_text(json.dumps(cfgd))
    real_cs = ec.cost_summary                # called once per evaluated entry
    calls = []

    def killing_cs(*a, **k):
        calls.append(a)
        if len(calls) == 4:                 # final test, final_val, 1st snapshot, then "walltime"
            raise RuntimeError('walltime')
        return real_cs(*a, **k)
    monkeypatch.setattr(ec, 'cost_summary', killing_cs)
    try:
        with pytest.raises(RuntimeError):
            ec.posthoc_eval(str(cfgp), n_episodes=3, snapshot_eval_episodes=2,
                            save_episodes=True, probes=False, select_on_validation=True)
        sj = json.loads((run_dir / 'selected.json').read_text())
        assert sj['provisional'] is True and sj['test_dir'] is None
        assert sj['n_candidates'] == 2 and sj['tag'] in ('final_val', 'interval', 'TS', 'PT')
        assert not (run_dir / 'posthoc_eval_selected' / 'eval_summary.csv').exists()
        from experiments import process_results as pr
        pr.process('_exp3b_fix_test', baseline=None, policy='selected')
        assert pr._EVAL_SOURCE['prov'] == 'posthoc(selection pending)'
        monkeypatch.setattr(ec, 'cost_summary', real_cs)
        res = ec.posthoc_eval(str(cfgp), n_episodes=3, snapshot_eval_episodes=2,
                              save_episodes=True, probes=False, select_on_validation=True,
                              skip_existing=True)
        sj = json.loads((run_dir / 'selected.json').read_text())
        assert 'provisional' not in sj and sj['n_candidates'] == len(snaps) + 1
        assert res['selected']['tag'] == sj['tag']
        pr.process('_exp3b_fix_test', baseline=None, policy='selected')
        assert pr._EVAL_SOURCE['prov'].startswith('selected')
        assert ec._PROJ_SAFETY >= 1.0
    finally:
        cfgp.unlink(missing_ok=True)
