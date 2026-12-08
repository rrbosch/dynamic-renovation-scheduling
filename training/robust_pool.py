"""A process pool that notices dead workers (2026-11-13).

``multiprocessing.Pool`` silently replaces a worker that is killed from outside (SIGKILL by the
cgroup OOM killer, ``os._exit``): the task it was running is lost and ``imap_unordered`` waits for
it forever, so a SLURM job idles until its walltime (synthesis syn5/syn7 MA1 runs: ~50 h x 16 cores
per task). ``robust_imap_unordered`` keeps one persistent worker process per slot, each with its own
pipe, and waits on both the pipes and the process sentinels:

* a worker that dies without answering -> its task is recorded as lost (with the exit code), a
  replacement worker is started if tasks remain, and the other workers keep running;
* an exception inside a task -> recorded with its traceback; the worker stays alive;
* after the last result has been yielded, any recorded failure raises ``WorkerLostError`` (exit
  status != 0, so SLURM marks the job FAILED instead of TIMEOUT). Each failure is also printed to
  stderr when it happens.

Results are yielded in completion order, like ``imap_unordered``; ``fn`` and its arguments must be
picklable (spawn context). Without failures the yielded values are those of ``imap_unordered``.
"""
from __future__ import annotations

import sys
import traceback
from multiprocessing import get_context
from multiprocessing.connection import wait


class WorkerLostError(RuntimeError):
    """One or more tasks did not return a result. ``failures`` = [(label, reason)]."""

    def __init__(self, failures: list[tuple[object, str]], n_tasks: int):
        self.failures = failures
        lines = [f'{len(failures)} of {n_tasks} task(s) produced no result:']
        lines += [f'  task {lab}: {why.strip()}' for lab, why in failures]
        super().__init__('\n'.join(lines))


def _worker_loop(conn, fn, initializer):
    if initializer is not None:
        initializer()
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg is None:
            return
        idx, arg = msg
        try:
            out = ('ok', idx, fn(arg))
        except BaseException:                       # noqa: BLE001 - reported to the parent
            out = ('err', idx, traceback.format_exc())
        conn.send(out)


def robust_imap_unordered(fn, args, n_workers: int, initializer=None, labels=None, ctx=None):
    """Yield ``fn(a)`` for every ``a`` in ``args`` (completion order); see the module docstring.

    ``labels``: how each task is named in failure reports (default: its position in ``args``).
    """
    ctx = ctx or get_context('spawn')
    args = list(args)
    labels = list(labels) if labels is not None else list(range(len(args)))
    todo = list(range(len(args)))[::-1]              # pop() hands out tasks in input order
    workers: dict = {}                               # parent conn -> [process, task index | None]
    failures: list[tuple[object, str]] = []

    def start_worker():
        parent, child = ctx.Pipe(duplex=True)
        p = ctx.Process(target=_worker_loop, args=(child, fn, initializer), daemon=True)
        p.start()
        child.close()
        workers[parent] = [p, None]

    def lost(conn, why):
        p, i = workers.pop(conn)
        p.join(timeout=10)
        reason = f'{why} (worker exit code {p.exitcode}; a negative code is the killing signal, ' \
                 f'e.g. -9 = SIGKILL from the OOM killer)'
        failures.append((labels[i], reason))
        print(f'[robust_pool] task {labels[i]} lost: {reason}', file=sys.stderr, flush=True)
        conn.close()
        if todo:
            start_worker()

    try:
        for _ in range(min(int(n_workers), len(args))):
            start_worker()
        while True:
            for conn, w in list(workers.items()):
                if w[1] is None and todo:
                    i = todo.pop()
                    w[1] = i
                    try:
                        conn.send((i, args[i]))
                    except (BrokenPipeError, EOFError, OSError):
                        lost(conn, 'worker died before it received its task')
            busy = [c for c, w in workers.items() if w[1] is not None]
            if not busy:
                break
            ready = set(wait(busy + [workers[c][0].sentinel for c in busy]))
            for conn in busy:
                p, i = workers[conn]
                if conn not in ready and p.sentinel not in ready:
                    continue
                try:
                    if conn not in ready and not conn.poll():
                        raise EOFError
                    kind, j, payload = conn.recv()
                except (EOFError, OSError):
                    lost(conn, 'worker process died without returning a result')
                    continue
                workers[conn][1] = None
                if kind == 'ok':
                    yield payload
                else:
                    failures.append((labels[j], payload))
                    print(f'[robust_pool] task {labels[j]} raised:\n{payload}', file=sys.stderr, flush=True)
    finally:
        for conn in list(workers):
            try:
                conn.send(None)
            except Exception:                        # noqa: BLE001
                pass
        for conn, (p, _) in list(workers.items()):
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
            conn.close()
    if failures:
        raise WorkerLostError(failures, len(args))
