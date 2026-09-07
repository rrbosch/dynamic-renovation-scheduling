"""Per-phase wall-clock + throughput from SLURM .out logs (W8 budget accounting).

Parses the timestamped stdout of PPO runs (utils.logging.enable_timestamped_stdout
prefixes every line with [YYYY-MM-DD HH:MM:SS]) and reports, per run and per
curriculum stage HT / PT / TS / T (+ det-blend rungs for CV arms):
start, end, duration (h), episodes, episodes/hour, HT trials.

Future runs also write results/<run>/phase_timing.json directly (PPOTrainer);
this parser covers runs that predate that (exp3 blocks A-C).

Usage:
  python experiments/phase_timing.py --logs "hpc log/exp3" [--out phase_timing.csv]
"""
from __future__ import annotations

import argparse
import csv
import io
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

_TS = re.compile(r'^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\s*(.*)$')
_RUN = re.compile(r'"run_name":\s*"([^"]+)"')
_PHASE_EP = re.compile(r'^\[Phase (\d)(?:/\w+)?\] ep\s+(\d+) \|')
_HT_DONE = re.compile(r'^\[HT\] done: (\d+) trials')
_BUDGET = re.compile(r'^Time budget reached after (\d+) total episodes')
_RUNG_ENTER = re.compile(r'^\[det-blend\] rung (\d+): alpha=([\d.]+)')
_RUNG_MOVE = re.compile(r'^\[det-blend\] rung (\d+) -> (\d+): .*\((plateau|cap)\)')


def _parse_ts(s):
    return datetime.strptime(s, '%Y-%m-%d %H:%M:%S')


def parse_log(path: Path) -> dict | None:
    run = None
    events = []                   # (time, kind, payload)
    last_ep = defaultdict(int)    # phase -> last logged global episode
    for raw in io.open(path, errors='replace'):
        raw = raw.rstrip('\n')
        m = _TS.match(raw)
        if not m:
            if run is None:
                mr = _RUN.search(raw)
                if mr:
                    run = mr.group(1)
            continue
        t, line = _parse_ts(m.group(1)), m.group(2)
        if run is None:
            mr = _RUN.search(line)
            if mr:
                run = mr.group(1)
        if line.startswith('[HT] tuning'):
            events.append((t, 'HT_start', None))
        elif (mh := _HT_DONE.match(line)):
            events.append((t, 'HT_end', int(mh.group(1))))
        elif line.startswith('[Curriculum] Phase 0:'):
            events.append((t, 'PT_start', None))
        elif line.startswith('[Curriculum] Phase 0 done'):
            events.append((t, 'PT_end', None))
        elif line.startswith('[Curriculum] Phase 1: PPO'):
            events.append((t, 'TS_start', None))
        elif line.startswith('[Curriculum] Phase 1 done'):
            events.append((t, 'TS_end', None))
        elif line.startswith('[Curriculum] Phase 2:'):
            events.append((t, 'T_start', None))
        elif (mb := _BUDGET.match(line)):
            events.append((t, 'T_end', int(mb.group(1))))
        elif line.startswith('[posthoc] training done'):
            events.append((t, 'posthoc', None))
        elif (mp := _PHASE_EP.match(line)):
            last_ep[int(mp.group(1))] = int(mp.group(2))
        elif (me := _RUNG_ENTER.match(line)):
            events.append((t, 'rung_enter', (int(me.group(1)), float(me.group(2)))))
        elif (mm := _RUNG_MOVE.match(line)):
            events.append((t, 'rung_move', (int(mm.group(1)), int(mm.group(2)), mm.group(3))))
    if run is None or not events:
        return None
    ev: dict[str, list] = {}
    for t, kind, payload in events:
        ev.setdefault(kind, []).append((t, payload))

    def _first(kind):
        return ev[kind][0][0] if kind in ev else None

    def _last(kind):
        return ev[kind][-1][0] if kind in ev else None

    out = {'run': run, 'log': path.name}
    if 'HT_start' in ev:
        if 'HT_end' in ev:
            out['HT_h'] = (_first('HT_end') - _first('HT_start')).total_seconds() / 3600
            out['HT_trials'] = ev['HT_end'][0][1]
        else:
            out['HT_h'] = ''
            out['HT_trials'] = ''
    # phases with episode counts from the "[Phase k] ep N" lines (global counter);
    # a phase with < eval_interval episodes logs no line -> its count shows 0
    prev_ep = 0
    for tag, ph, s_key, e_key in (('PT', 0, 'PT_start', 'PT_end'),
                                  ('TS', 1, 'TS_start', 'TS_end'),
                                  ('T', 2, 'T_start', 'T_end')):
        if s_key not in ev:
            continue
        s = _first(s_key)
        e = _last(e_key) if e_key in ev else _first('posthoc')
        eps_end = last_ep.get(ph, prev_ep)
        if tag == 'T' and 'T_end' in ev:
            eps_end = ev['T_end'][-1][1]
        eps = max(0, eps_end - prev_ep)
        prev_ep = max(prev_ep, eps_end)
        dur_h = (e - s).total_seconds() / 3600 if e else ''
        out[f'{tag}_h'] = dur_h
        out[f'{tag}_eps'] = eps
        out[f'{tag}_eps_per_h'] = (eps / dur_h if dur_h not in ('', 0) else '')
    if 'rung_enter' in ev:
        enters = ev['rung_enter']
        moves = ev.get('rung_move', [])
        rungs = []
        for k, (t_in, (i, alpha)) in enumerate(enters):
            t_out = (enters[k + 1][0] if k + 1 < len(enters)
                     else (_last('T_end') or _first('posthoc')))
            reason = next((r for (_tm, (a, _b, r)) in moves if a == i), 'end')
            if t_out:
                rungs.append(f"a{alpha:.2f}:{(t_out - t_in).total_seconds() / 3600:.2f}h:{reason}")
            else:
                rungs.append(f"a{alpha:.2f}:?")
        out['rungs'] = ' '.join(rungs)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--logs', required=True, help='directory with rl_*.out files')
    ap.add_argument('--out', default=None, help='CSV path (default <logs>/phase_timing.csv)')
    a = ap.parse_args()
    logs = Path(a.logs)
    rows = [r for r in (parse_log(p) for p in sorted(logs.glob('*.out'))) if r]
    if not rows:
        raise SystemExit(f'no parsable PPO logs under {logs}')
    keys = ['run', 'log', 'HT_h', 'HT_trials', 'PT_h', 'PT_eps', 'PT_eps_per_h',
            'TS_h', 'TS_eps', 'TS_eps_per_h', 'T_h', 'T_eps', 'T_eps_per_h', 'rungs']
    out_p = Path(a.out) if a.out else logs / 'phase_timing.csv'
    with io.open(out_p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    print(f'wrote {out_p} ({len(rows)} runs)')
    agg = defaultdict(list)
    for r in rows:
        agg[r['run'].split('/')[-1].rsplit('_s', 1)[0]].append(r)
    fmt = '{:28s} {:>6s} {:>7s} {:>8s} {:>7s} {:>8s} {:>7s} {:>8s}'
    print(fmt.format('instance_arm', 'HT h', 'PT h', 'PT ep/h', 'TS h', 'TS ep/h',
                     'T h', 'T ep/h'))

    def m(rs, k):
        v = [float(x[k]) for x in rs if x.get(k, '') != '']
        return f'{np.mean(v):.1f}' if v else '-'

    for name, rs in sorted(agg.items()):
        print(fmt.format(name[:28], m(rs, 'HT_h'), m(rs, 'PT_h'), m(rs, 'PT_eps_per_h'),
                         m(rs, 'TS_h'), m(rs, 'TS_eps_per_h'), m(rs, 'T_h'),
                         m(rs, 'T_eps_per_h')))


if __name__ == '__main__':
    main()
