"""Scale-adaptation performance budget vs the naive history-recompute reference.

Same machine/interpreter/inputs/measurement scope as ``benchmarks/run.py``:
the seed-29 dataset is prebuilt; timed region is one training-batch step
(shared scaled evaluation + one momentum step + statistics commit).

Two statistics strategies are compared under IDENTICAL training math
(:func:`arl.scale.compute_batch_evaluation` / :func:`apply_optimizer`):

* streaming : :class:`arl.scale.ScaleRegistry` — cumulative count/sum/sumsq,
  O(batch) commit, O(tasks) persistent statistics;
* reference : :class:`arl.scale_reference.NaiveHistoryScale` — keeps every
  committed true target, saves a complete deep history snapshot at every
  statistics change and recomputes population moments over all history.

All timing samples are reported.  Persistent state is accounted with a deep
size walk AND tracemalloc current/peak; committed transition counts are
reported alongside byte footprints so growth of committed records is never
hidden by excluding them.
"""
import dataclasses
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

from arl.tasks import build_seed29_dataset
from arl.scale import (
    ScaleRegistry, ScaleTrainState,
    compute_batch_evaluation, apply_optimizer,
)
from arl.scale_reference import NaiveHistoryScale

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = REPO_ROOT / 'reports' / 'scale_bench.json'


def deep_size(obj, memo=None):
    """Approximate recursively-reachable byte size with object-id memoisation."""
    if memo is None:
        memo = set()
    oid = id(obj)
    if oid in memo:
        return 0
    memo.add(oid)
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        for key, value in obj.items():
            size += deep_size(key, memo) + deep_size(value, memo)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for value in obj:
            size += deep_size(value, memo)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            size += deep_size(getattr(obj, field.name), memo)
    elif hasattr(obj, '__dict__'):
        for value in vars(obj).values():
            size += deep_size(value, memo)
    elif hasattr(obj, '__slots__'):
        for name in obj.__slots__:
            if hasattr(obj, name):
                size += deep_size(getattr(obj, name), memo)
    return size


def run_streaming_sequence(batches, batch_ids, units, lr=0.01, beta=0.9):
    registry = ScaleRegistry(units=units)
    state = ScaleTrainState()
    times = []
    for batch_id, batch in zip(batch_ids, batches):
        plan = registry.snapshot()
        start = time.perf_counter()
        evaluation = compute_batch_evaluation(state, batch, plan)
        new_state = apply_optimizer(state, evaluation, plan, lr=lr, beta=beta)
        registry.commit(batch_id, evaluation.targets_by_task())
        times.append(time.perf_counter() - start)
        state = new_state
    return {'state': state, 'stats': registry, 'times': tuple(times)}


def run_naive_timed(batches, batch_ids, units, lr=0.01, beta=0.9):
    stats = NaiveHistoryScale(units=units)
    state = ScaleTrainState()
    times = []
    for batch_id, batch in zip(batch_ids, batches):
        plan = stats.snapshot_plan()
        start = time.perf_counter()
        evaluation = compute_batch_evaluation(state, batch, plan)
        new_state = apply_optimizer(state, evaluation, plan, lr=lr, beta=beta)
        stats.commit(batch_id, evaluation.targets_by_task())
        times.append(time.perf_counter() - start)
        state = new_state
    return {'state': state, 'stats': stats, 'times': tuple(times)}


def _trace_peak(fn):
    tracemalloc.start()
    try:
        result = fn()
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, current, peak


def checkpoint_footprints(dataset, checkpoints=(1, 4, 8, 16)):
    """Measure persistent statistics footprint at committed-history checkpoints."""
    units = dict(zip(dataset.tasks, dataset.units))
    stream = ScaleRegistry(units=units)
    naive = NaiveHistoryScale(units=units)
    sstate = ScaleTrainState()
    nstate = ScaleTrainState()
    rows = []
    for k, (bid, batch) in enumerate(zip(dataset.batch_ids, dataset.batches), start=1):
        sp = stream.snapshot()
        se = compute_batch_evaluation(sstate, batch, sp)
        sstate = apply_optimizer(sstate, se, sp)
        stream.commit(bid, se.targets_by_task())

        np_ = naive.snapshot_plan()
        ne = compute_batch_evaluation(nstate, batch, np_)
        nstate = apply_optimizer(nstate, ne, np_)
        naive.commit(bid, ne.targets_by_task())

        if k in checkpoints:
            rows.append({
                'committed_batches': k,
                'committed_transitions_stream': sum(
                    acc[0] for acc in stream._acc.values()),
                'committed_transitions_naive': naive.persistent_target_count(),
                'stream_accumulators_deep_bytes': deep_size(stream._acc),
                'stream_receipts_deep_bytes': deep_size(stream._receipts),
                'stream_stats_deep_bytes': deep_size(stream),
                'naive_history_archive_deep_bytes': deep_size(naive),
                'naive_history_bytes_only': deep_size(naive.history),
                'naive_archive_bytes_only': deep_size(naive.archive),
                'stream_version': stream.version,
                'naive_version': naive.version,
            })
    return rows


def growth_sweep(episodes_list=(64, 256, 512, 1024), reps=3):
    out = []
    for episodes in episodes_list:
        ds = build_seed29_dataset(episodes=episodes, per_batch=16)
        units = dict(zip(ds.tasks, ds.units))
        s_samples, n_samples = [], []
        for r in range(reps):
            s = run_streaming_sequence(ds.batches, ds.batch_ids, units)
            n = run_naive_timed(ds.batches, ds.batch_ids, units)
            s_samples.extend(s['times'])
            n_samples.extend(n['times'])
        foot = checkpoint_footprints(
            ds, checkpoints=(len(ds.batches),))[-1]
        out.append({
            'episodes_per_task': episodes,
            'tasks': len(ds.tasks),
            'batches': len(ds.batches),
            'transitions': ds.total_transitions,
            'stream_median_seconds': statistics.median(s_samples),
            'naive_median_seconds': statistics.median(n_samples),
            'stream_all_seconds': s_samples,
            'naive_all_seconds': n_samples,
            **foot,
        })
    return out


def run_comparison(episodes=256, reps=7, run_sweep=True):
    dataset = build_seed29_dataset(episodes=episodes, per_batch=16)
    units = dict(zip(dataset.tasks, dataset.units))
    n_batches = len(dataset.batches)

    stream_reps, naive_reps = [], []
    for r in range(reps):
        # Alternate order across repetitions to balance cache/thermal drift.
        if r % 2 == 0:
            s = run_streaming_sequence(dataset.batches, dataset.batch_ids, units)
            n = run_naive_timed(dataset.batches, dataset.batch_ids, units)
        else:
            n = run_naive_timed(dataset.batches, dataset.batch_ids, units)
            s = run_streaming_sequence(dataset.batches, dataset.batch_ids, units)
        stream_reps.append(s['times'])
        naive_reps.append(n['times'])

    stream_samples = [x for rep in stream_reps for x in rep]
    naive_samples = [x for rep in naive_reps for x in rep]
    stream_median = statistics.median(stream_samples)
    naive_median = statistics.median(naive_samples)

    # Paired per-batch-index comparison (averaged over repetitions).
    paired_deltas = []
    per_index = []
    for k in range(n_batches):
        sk = statistics.median(rep[k] for rep in stream_reps)
        nk = statistics.median(rep[k] for rep in naive_reps)
        paired_deltas.append(nk - sk)
        per_index.append({'batch_index': k, 'stream_median': sk,
                          'naive_median': nk, 'naive_minus_stream': nk - sk})

    # Peak/allocated memory over a full traced sequence (inputs prebuilt).
    s_run, s_cur, s_peak = _trace_peak(
        lambda: run_streaming_sequence(dataset.batches, dataset.batch_ids, units))
    n_run, n_cur, n_peak = _trace_peak(
        lambda: run_naive_timed(dataset.batches, dataset.batch_ids, units))

    footprints = checkpoint_footprints(dataset)

    # Production public API timing (transactional submit with receipts/fingerprints).
    from arl.scale import ScaleTrainer
    api_samples = []
    for _ in range(5):
        trainer = ScaleTrainer(units=units)
        for bid, batch in zip(dataset.batch_ids, dataset.batches):
            start = time.perf_counter()
            trainer.submit(bid, batch)
            api_samples.append(time.perf_counter() - start)
    api_median = statistics.median(api_samples)

    time_pass = stream_median <= naive_median
    memory_pass = s_peak <= n_peak
    result = {
        'scenario': {'seed': dataset.seed, 'tasks': len(dataset.tasks),
                      'episodes_per_task': episodes, 'units': list(dataset.units),
                      'batches': n_batches, 'transitions': dataset.total_transitions,
                      'repetitions': reps},
        'timing': {
            'stream_median_seconds': stream_median,
            'naive_median_seconds': naive_median,
            'stream_median_of_sequence_medians': statistics.median(
                statistics.median(rep) for rep in stream_reps),
            'naive_median_of_sequence_medians': statistics.median(
                statistics.median(rep) for rep in naive_reps),
            'paired_median_naive_minus_stream': statistics.median(paired_deltas),
            'per_batch_index': per_index,
            'stream_all_samples_seconds': stream_samples,
            'naive_all_samples_seconds': naive_samples,
            'time_budget_pass': time_pass,
        },
        'memory': {
            'stream_tracemalloc_peak_bytes': s_peak,
            'naive_tracemalloc_peak_bytes': n_peak,
            'stream_tracemalloc_current_bytes': s_cur,
            'naive_tracemalloc_current_bytes': n_cur,
            'memory_budget_pass': memory_pass,
        },
        'persistent_footprint_checkpoints': footprints,
        'production_submit_api': {
            'samples': api_samples, 'median_seconds': api_median},
        'budget_pass': bool(time_pass and memory_pass),
    }
    if run_sweep:
        result['growth_sweep'] = growth_sweep()
    return result


def main():
    result = run_comparison()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True))
    t, m = result['timing'], result['memory']
    print('=== scale performance budget (seed 29, 3 tasks x 256 episodes) ===')
    print(f"transitions={result['scenario']['transitions']} batches={result['scenario']['batches']}")
    print(f"median step seconds  streaming={t['stream_median_seconds']:.9f} "
          f"naive-history={t['naive_median_seconds']:.9f} "
          f"-> time budget {'PASS' if t['time_budget_pass'] else 'FAIL'}")
    print(f"paired median delta (naive-stream)={t['paired_median_naive_minus_stream']:+.9f} s")
    print(f"tracemalloc peak    streaming={m['stream_tracemalloc_peak_bytes']} B "
          f"naive={m['naive_tracemalloc_peak_bytes']} B "
          f"-> memory budget {'PASS' if m['memory_budget_pass'] else 'FAIL'}")
    print(f"production ScaleTrainer.submit median={result['production_submit_api']['median_seconds']:.9f} s")
    print('persistent footprint checkpoints (bytes):')
    for row in result['persistent_footprint_checkpoints']:
        print(f"  k={row['committed_batches']:2d} transitions={row['committed_transitions_stream']:5d} "
              f"stream_stats={row['stream_stats_deep_bytes']:7d} "
              f"naive_history+archive={row['naive_history_archive_deep_bytes']:8d} "
              f"(archive={row['naive_archive_bytes_only']:8d})")
    if 'growth_sweep' in result:
        print('growth sweep:')
        for row in result['growth_sweep']:
            print(f"  E/task={row['episodes_per_task']:4d} N={row['transitions']:6d} "
                  f"med stream={row['stream_median_seconds']:.6f} naive={row['naive_median_seconds']:.6f} "
                  f"persist stream={row['stream_stats_deep_bytes']:7d} naive={row['naive_history_archive_deep_bytes']:9d}")
    print('report written to', REPORT_PATH)
    return 0 if result['budget_pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
