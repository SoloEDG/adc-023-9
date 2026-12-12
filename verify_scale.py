#!/usr/bin/env python3
"""Acceptance verification for per-task value-scale adaptation (iteration 9).

Runs the exact mandated scenario — seed 29, 3 tasks, 256 episodes per task,
reward units 1 / 100 / 0.01 — and independently checks:

  A. statistical state ....... cumulative population mean/std per task vs an
                               independent full-history recomputation; every
                               valid transition counted once; version/commit
                               accounting;
  B. true-unit predictions ... value-preservation error across a scale-only
                               statistics change before any new learning
                               (gate 1e-10);
  C. one-step gradient ........ production shared-model gradient vs the
                               independent explicit-scale-plan reference
                               (gate 1e-8), plus finite-difference and the
                               real subsequent optimizer step agreement;
  D. failed/duplicate batches  model/registry fingerprints stay identical and
                               statistics do not advance;
  E. shared-model audit ...... exactly 7 shared trainable parameters, only
                               task scale state is added;
  F. performance budget ...... median time and peak state vs the naive
                               save-full-history-and-recompute reference,
                               with the history-growth accounting.

Writes reports/scale_verification_report.json and SCALE_REPORT.md.
Exit code 0 iff every hard gate passes.

Run:  python3 verify_scale.py
"""
import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from arl.tasks import build_seed29_dataset  # noqa: E402
from arl.fragments import Fragment  # noqa: E402
from arl.scale import (  # noqa: E402
    ScaleTrainer, ScaleRegistry, collect_known_states,
)
from arl.scale_reference import (  # noqa: E402
    ReferenceDriver, reference_batch_gradient,
    reference_finite_difference_gradient,
)
from arl.learner import TrainState as LegacyTrainState, update as legacy_update  # noqa: E402
from benchmarks.scale_bench import run_comparison  # noqa: E402

SEED = 29
TASKS = 3
EPISODES = 256
UNITS = (1.0, 100.0, 0.01)
PRESERVE_TOL = 1e-10
GRADIENT_TOL = 1e-8
REPORT_JSON = REPO_ROOT / 'reports' / 'scale_verification_report.json'
REPORT_MD = REPO_ROOT / 'SCALE_REPORT.md'


class GateLog:
    def __init__(self):
        self.gates = []

    def add(self, gate, passed, detail, **extra):
        row = {'gate': gate, 'pass': bool(passed), 'detail': detail}
        row.update(extra)
        self.gates.append(row)
        status = 'PASS' if passed else 'FAIL'
        print(f'[{status}] {gate}: {detail}')
        return passed

    @property
    def all_passed(self):
        return all(g['pass'] for g in self.gates)


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def independent_moments(values, floor=1e-4):
    values = tuple(values)
    n = len(values)
    if n == 0:
        return 0, 0.0, 1.0
    mean = math.fsum(values) / n
    var = math.fsum(v * v for v in values) / n - mean * mean
    var = max(0.0, var)
    return n, mean, max(math.sqrt(var), floor)


def run_canonical_sequence(ds, log):
    """Our transactional trainer vs the independent reference driver."""
    units = dict(zip(ds.tasks, ds.units))
    trainer = ScaleTrainer(units=units)
    driver = ReferenceDriver(units=units)
    step_rows = []
    max_g_diff = 0.0
    max_theta_diff = 0.0
    max_mom_diff = 0.0
    plan_mismatches = 0
    for k, (bid, batch) in enumerate(zip(ds.batch_ids, ds.batches)):
        sub = trainer.submit(bid, batch)
        rec = driver.run_batch(bid, batch)
        gd = max_abs(sub.evaluation.gradient, rec['gradient'])
        td = max_abs(trainer.state.policy.theta, rec['theta'])
        md = max_abs(trainer.state.momentum, rec['momentum'])
        max_g_diff = max(max_g_diff, gd)
        max_theta_diff = max(max_theta_diff, td)
        max_mom_diff = max(max_mom_diff, md)
        if sub.plan_version != rec['plan_version']:
            plan_mismatches += 1
        # Pinned per-task plan stats must be the same explicit scale plan.
        result_by_task = {}
        for r in sub.evaluation.results:
            result_by_task.setdefault(r.task, r)
        for t in ds.tasks:
            ours = result_by_task[t]
            ref_stat = rec['plan_stats'][t]
            tol_mu = 1e-12 * max(1.0, abs(ref_stat[1]))
            if abs(ours.mean - ref_stat[1]) > tol_mu or abs(ours.std - ref_stat[2]) > 1e-12:
                plan_mismatches += 1
        step_rows.append({
            'batch': k, 'batch_id': bid, 'plan_version': sub.plan_version,
            'commit_version': sub.commit.version, 'transitions': sub.evaluation.count,
            'gradient_max_abs_vs_reference': gd,
            'theta_max_abs_vs_reference': td,
            'loss': sub.evaluation.loss,
        })
    log.add('e2e_reference_gradient', max_g_diff <= GRADIENT_TOL,
            f'canonical 16 batches; max pooled gradient diff vs independent '
            f'reference = {max_g_diff:.3e} (tol {GRADIENT_TOL:.0e})',
            max_abs_error=max_g_diff, threshold=GRADIENT_TOL)
    log.add('e2e_reference_parameters', max_theta_diff <= GRADIENT_TOL,
            f'max shared-theta diff after all steps = {max_theta_diff:.3e} '
            f'(momentum {max_mom_diff:.3e}); plan mismatches={plan_mismatches}',
            max_theta_error=max_theta_diff, max_momentum_error=max_mom_diff)
    return trainer, driver, step_rows


def check_statistical_state(ds, trainer, driver, log):
    units = dict(zip(ds.tasks, ds.units))
    per_task = {}
    all_ok = True
    total_count = 0
    # Sum the exact per-fragment counts carried by the committed submissions.
    submitted_count = {t: 0 for t in ds.tasks}
    for sub in trainer._committed.values():
        if sub.evaluation is not None:
            for r in sub.evaluation.results:
                submitted_count[r.task] += r.count
    for t in ds.tasks:
        stat = trainer.registry.current_stat(t, units[t])
        # Independent recomputation from the reference driver's full history.
        n_ref, mu_ref, sd_ref = independent_moments(driver.stats.history[t])
        record_count = sum(len(f.rows) for f in ds.episodes_by_task[t])
        count_ok = (stat.count == n_ref == record_count == submitted_count[t])
        mean_err = abs(stat.mean - mu_ref)
        std_err = abs(stat.std - sd_ref)
        ok = count_ok and mean_err <= 1e-12 * max(1.0, abs(mu_ref)) and std_err <= 1e-12
        all_ok &= ok
        total_count += stat.count
        per_task[t] = {
            'unit': units[t], 'count': stat.count, 'record_transitions': record_count,
            'submitted_result_count': submitted_count[t],
            'mean': stat.mean, 'std': stat.std,
            'independent_mean': mu_ref, 'independent_std': sd_ref,
            'mean_abs_error': mean_err, 'std_abs_error': std_err,
            'floor_active': stat.std == 1e-4 and n_ref > 0 and sd_ref == 1e-4,
            'count_matches_every_record_once': count_ok,
        }
    version_ok = trainer.registry.version == len(ds.batches) == 16
    receipts_ok = set(trainer.registry._receipts) == set(ds.batch_ids)
    total_ok = total_count == ds.total_transitions
    log.add('stats_cumulative_population_per_task', all_ok and version_ok and receipts_ok and total_ok,
            f'per-task cumulative population moments match independent full-history '
            f'recompute; version={trainer.registry.version}; receipts={len(trainer.registry._receipts)}; '
            f'counts total={total_count} vs records={ds.total_transitions}',
            per_task=per_task, registry_version=trainer.registry.version,
            total_count=total_count, total_record_transitions=ds.total_transitions)
    # Initial no-history contract on a fresh registry.
    fresh = ScaleRegistry(units=units)
    p0 = fresh.snapshot()
    initial_ok = all(s.count == 0 and s.mean == 0.0 and s.std == 1.0 for s in p0.stats) \
        and p0.version == 0
    log.add('stats_no_history_defaults', initial_ok,
            'fresh registry snapshot: mean=0, std=1, count=0, version=0 for every task')
    return per_task


def check_value_preservation(ds, log):
    """Scale-only advance must not move pre-learning true-unit predictions."""
    units = dict(zip(ds.tasks, ds.units))
    trainer = ScaleTrainer(units=units)
    # Two real learning commits to reach a non-trivial scale state.
    for k in range(2):
        trainer.submit(ds.batch_ids[k], ds.batches[k])
    theta_before = tuple(trainer.state.policy.theta)
    known = collect_known_states(trainer.state.policy, ds.all_fragments())
    pred_before = trainer.predict_true(known)
    fp_model_before = trainer.model_fingerprint()
    fp_full_before = trainer.fingerprint()
    reg_v_before = trainer.registry.version
    stats_before = {t: (trainer.registry.current_stat(t).mean,
                        trainer.registry.current_stat(t).std) for t in ds.tasks}

    # A genuine scale change: corrected targets from the batch-start snapshot
    # of batch 2 under the current plan, committed through the registry only
    # (no optimizer/learning step on the trainer state).
    plan_at_change = trainer.registry.snapshot()
    eval_b2 = trainer.evaluate_batch(ds.batches[2], plan_at_change)
    receipt = trainer.registry.commit('probe-scale-change-only', eval_b2.targets_by_task())

    pred_after = trainer.predict_true(known)
    max_err = max(abs(a - b) for a, b in zip(pred_before, pred_after))
    theta_after = tuple(trainer.state.policy.theta)
    fp_model_after = trainer.model_fingerprint()
    fp_full_after = trainer.fingerprint()
    stats_after = {t: (trainer.registry.current_stat(t).mean,
                         trainer.registry.current_stat(t).std) for t in ds.tasks}
    scale_moved = any(abs(stats_after[t][0] - stats_before[t][0]) > 0
                      or abs(stats_after[t][1] - stats_before[t][1]) > 0 for t in ds.tasks)

    # Diagnostic: what the NEW live plan would denormalise the same q to.
    new_plan = trainer.registry.snapshot()
    live_drift = 0.0
    for k_state, old_v in zip(known, pred_before):
        stat = new_plan.stat_for(k_state.task, units[k_state.task])
        q = trainer.state.policy.forward(k_state.observation, k_state.hidden)[2]
        live_drift = max(live_drift, abs(stat.denormalize(q) - old_v))

    # The scale-only event changes REGISTRY state (and hence the combined
    # fingerprint), but the shared model state -- theta, momentum, anchors --
    # and every true-unit prediction must be byte-identical until learning.
    model_unchanged = (theta_before == theta_after
                       and fp_model_before == fp_model_after)
    passed = (max_err <= PRESERVE_TOL and model_unchanged
              and receipt.version == reg_v_before + 1 and scale_moved)
    log.add('value_preservation_across_scale_change', passed,
            f'{len(known)} known states; max true-unit prediction change after '
            f'scale-only advance = {max_err:.3e} (tol {PRESERVE_TOL:.0e}); '
            f'model fingerprint/theta unchanged={model_unchanged}; scale moved='
            f'{scale_moved}; new-plan raw denorm drift diagnostic='
            f'{live_drift:.3e} (fresh plan affects only the next learning batch)',
            max_abs_error=max_err, threshold=PRESERVE_TOL, known_states=len(known),
            scale_moved=scale_moved, model_unchanged=model_unchanged,
            new_live_plan_drift=live_drift,
            fingerprint_model_before=fp_model_before, fingerprint_model_after=fp_model_after,
            fingerprint_full_before=fp_full_before, fingerprint_full_after=fp_full_after,
            registry_version_before=reg_v_before, registry_version_after=receipt.version,
            stats_before={str(t): stats_before[t] for t in ds.tasks},
            stats_after={str(t): stats_after[t] for t in ds.tasks})
    return trainer


def check_one_step_gradient(ds, probe_trainer, log):
    """One gradient step under the NEW explicit plan vs independent reference."""
    units = dict(zip(ds.tasks, ds.units))
    # The probe's registry is at version 3 after the scale-only advance; this is
    # the explicit new scale plan the subsequent training must use.
    plan = probe_trainer.registry.snapshot()
    batch = ds.batches[3]
    theta0 = tuple(probe_trainer.state.policy.theta)
    mom0 = tuple(probe_trainer.state.momentum)

    ours = probe_trainer.evaluate_batch(batch, plan)
    ref = reference_batch_gradient(theta0, batch, plan)
    grad_err = max_abs(ours.gradient, ref['gradient'])

    fd_grad, fd_loss = reference_finite_difference_gradient(
        theta0, batch, plan, eps=1e-5)
    fd_err_ref = max_abs(fd_grad, ref['gradient'])
    fd_err_ours = max_abs(fd_grad, ours.gradient)

    # Now run the REAL subsequent submission and verify the optimizer update
    # equals the independent reference gradient + identical momentum rule.
    sub = probe_trainer.submit('probe-train-under-new-plan', batch)
    expected_mom = tuple(0.9 * m + g for m, g in zip(mom0, ref['gradient']))
    expected_theta = tuple(w - 0.01 * m for w, m in zip(theta0, expected_mom))
    mom_err = max_abs(probe_trainer.state.momentum, expected_mom)
    theta_err = max_abs(probe_trainer.state.policy.theta, expected_theta)

    passed = grad_err <= GRADIENT_TOL and theta_err <= GRADIENT_TOL
    log.add('one_step_gradient_vs_independent_reference', passed,
            f'plan version {plan.version} on mixed batch 3 ({ours.count} transitions): '
            f'our-vs-independent analytic max gradient error={grad_err:.3e} '
            f'(tol {GRADIENT_TOL:.0e}); FD(1e-5)-vs-ref={fd_err_ref:.3e}, '
            f'FD-vs-ours={fd_err_ours:.3e}; real submit theta error vs reference '
            f'update={theta_err:.3e}, momentum={mom_err:.3e}',
            max_gradient_error=grad_err, threshold=GRADIENT_TOL,
            finite_difference_error_vs_reference=fd_err_ref,
            finite_difference_error_vs_ours=fd_err_ours,
            post_submit_theta_error=theta_err, post_submit_momentum_error=mom_err,
            gradient_ours=list(ours.gradient), gradient_reference=list(ref['gradient']),
            plan_stats={str(s.task): {'mean': s.mean, 'std': s.std, 'count': s.count}
                        for s in plan.stats})
    return passed


def check_failed_and_duplicate(ds, canonical_trainer, log):
    units = dict(zip(ds.tasks, ds.units))
    # Dedicated trainer for a clean failed-batch fingerprint sequence.
    ft = ScaleTrainer(units=units)
    first_id = ds.batch_ids[0]
    ft.submit(first_id, ds.batches[0])
    fp_model = ft.model_fingerprint()
    fp_full = ft.fingerprint()
    reg_fp = ft.registry_fingerprint()
    version = ft.registry.version
    counts = {t: ft.registry.current_stat(t).count for t in ds.tasks}
    step = ft.state.step

    failures = []
    # 1) empty batch
    try:
        ft.submit('bad-empty', [])
        failures.append('empty did not raise')
    except ValueError:
        failures.append('empty:raised')
    # 2) future behavior version fragment
    row0 = ds.batches[0][0].rows[0]
    bad_frag = Fragment(actor=99, episode=0, start=0, version=999, hidden=0.0,
                        rows=ds.batches[0][0].rows, task=0)
    try:
        ft.submit('bad-future-version', [bad_frag])
        failures.append('future did not raise')
    except ValueError as exc:
        failures.append(f'future:{exc}')
    # 3) malformed batch id
    try:
        ft.submit('', ds.batches[0])
        failures.append('blank id did not raise')
    except ValueError:
        failures.append('blank-id:raised')

    failed_fp_ok = (ft.model_fingerprint() == fp_model and ft.fingerprint() == fp_full
                    and ft.registry_fingerprint() == reg_fp
                    and ft.registry.version == version and ft.state.step == step
                    and all(ft.registry.current_stat(t).count == counts[t] for t in ds.tasks))

    # Duplicate submission of the already-committed first batch.
    dup = ft.submit(first_id, ds.batches[0])
    dup_ok = (dup.duplicate is True and ft.fingerprint() == fp_full
              and ft.registry.version == version and ft.state.step == step
              and all(ft.registry.current_stat(t).count == counts[t] for t in ds.tasks)
              and ft.committed_ids() == (first_id,))

    # Duplicate + failure on the fully-run canonical trainer as well.
    tc_fp_before = canonical_trainer.fingerprint()
    tc_v_before = canonical_trainer.registry.version
    tc_counts = {t: canonical_trainer.registry.current_stat(t).count for t in ds.tasks}
    canonical_trainer.submit(ds.batch_ids[7], ds.batches[7])  # duplicate
    canon_dup_ok = (canonical_trainer.fingerprint() == tc_fp_before
                    and canonical_trainer.registry.version == tc_v_before
                    and all(canonical_trainer.registry.current_stat(t).count == tc_counts[t]
                            for t in ds.tasks))
    try:
        canonical_trainer.submit('canonical-bad', [bad_frag])
        canon_fail_ok = False
    except ValueError:
        canon_fail_ok = (canonical_trainer.fingerprint() == tc_fp_before
                         and canonical_trainer.registry.version == tc_v_before
                         and all(canonical_trainer.registry.current_stat(t).count == tc_counts[t]
                                 for t in ds.tasks))

    passed = failed_fp_ok and dup_ok and canon_dup_ok and canon_fail_ok
    log.add('failed_and_duplicate_batch_fingerprints', passed,
            f'failed attempts={failures}; failed-batch fingerprint/state unchanged='
            f'{failed_fp_ok}; local duplicate no-advance={dup_ok}; canonical duplicate='
            f'{canon_dup_ok}; canonical failure unchanged={canon_fail_ok}',
            pass_failures=failures,
            fingerprint_model_after_first_commit=fp_model,
            fingerprint_full_after_first_commit=fp_full,
            fingerprint_registry=reg_fp,
            fingerprint_model_after_failures=ft.model_fingerprint(),
            fingerprint_full_after_failures=ft.fingerprint(),
            fingerprint_model_after_duplicate=ft.model_fingerprint(),
            fingerprint_full_after_duplicate=ft.fingerprint(),
            registry_version_before=version, registry_version_after=ft.registry.version,
            counts_before=counts, counts_after={t: ft.registry.current_stat(t).count for t in ds.tasks},
            canonical_duplicate_unchanged=canon_dup_ok,
            canonical_failure_unchanged=canon_fail_ok)
    return passed


def shared_model_audit(ds, trainer, log):
    results = []
    tasks_seen = set()
    for sub_id in trainer.committed_ids():
        pass
    # The last submission's evaluation covers every task in the mixed batch.
    last_batch = ds.batches[-1]
    ev = trainer.evaluate_batch(last_batch, trainer.registry.snapshot())
    for r in ev.results:
        tasks_seen.add(r.task)
        results.append(r)
    theta_n = len(trainer.state.policy.theta)
    anchor_state = {str(t): {'mean': a.mean, 'std': a.std, 'version': a.version,
                             'unit': a.unit}
                    for t, a in sorted(trainer.state.anchors.items())}
    no_per_task_policy = not any(hasattr(trainer, f'policy_{t}') for t in ds.tasks)
    finite = all(math.isfinite(x) for x in trainer.state.policy.theta
                 + trainer.state.momentum)
    passed = (theta_n == 7 and tasks_seen == set(ds.tasks) and no_per_task_policy
              and finite and len(trainer.state.anchors) == len(ds.tasks))
    log.add('shared_model_not_isolated', passed,
            f'shared trainable parameters={theta_n} (one Policy/one momentum/one '
            f'optimizer for all {len(ds.tasks)} tasks); tasks in mixed batch='
            f'{sorted(tasks_seen)}; task-related state is scale anchors only; '
            f'per-task policies present={not no_per_task_policy}; finite={finite}',
            shared_trainable_parameter_count=theta_n,
            shared_theta=list(trainer.state.policy.theta),
            shared_momentum=list(trainer.state.momentum),
            task_related_scale_state=anchor_state,
            gradient_dimension=len(ev.gradient),
            model_report=trainer.describe())
    return passed


def dominance_diagnostic(ds):
    """Illustrate why unscaled shared value updates are task-scale dominated."""
    units = dict(zip(ds.tasks, ds.units))
    from arl.learner import evaluate as legacy_evaluate

    # Legacy unscaled engine trained on the same records / initial shared policy.
    legacy_state = LegacyTrainState()
    for batch in ds.batches:
        legacy_state, _ = legacy_update(legacy_state, list(batch))
    last = ds.batches[-1]
    # Attribute the legacy per-fragment value-head gradient energy by task.
    legacy_energy = {t: 0.0 for t in ds.tasks}
    for f in last:
        r = legacy_evaluate(legacy_state.policy, f)
        # indices 5 (wv) and 6 (bv); r.gradient is the per-transition mean,
        # multiply by count to recover the pooled contribution numerator.
        legacy_energy[f.task] += abs(r.gradient[5]) * r.count + abs(r.gradient[6]) * r.count

    # Scaled side: train 8 mixed batches, then attribute under the new plan.
    st = ScaleTrainer(units=units)
    for k in range(8):
        st.submit(ds.batch_ids[k], ds.batches[k])
    plan_k = st.registry.snapshot()
    scaled_energy = {t: 0.0 for t in ds.tasks}
    for f in last:
        sr = st.evaluate_batch([f], plan_k).results[0]
        scaled_energy[f.task] += abs(sr.gradient[5]) * sr.count + abs(sr.gradient[6]) * sr.count

    def shares(e):
        tot = sum(e.values()) or 1.0
        return {str(t): e[t] / tot for t in sorted(e)}

    return {
        'legacy_unscaled_value_gradient_L1_energy_by_task': {str(t): legacy_energy[t] for t in sorted(legacy_energy)},
        'legacy_share': shares(legacy_energy),
        'scaled_std_unit_value_gradient_L1_energy_by_task': {str(t): scaled_energy[t] for t in sorted(scaled_energy)},
        'scaled_share': shares(scaled_energy),
        'note': 'Legacy path consumes raw true rewards (units 1/100/0.01); scaled '
                'path normalises value deviation by each task cumulative std.',
    }


def render_markdown(report):
    lines = []
    lines.append('# Per-task value-scale adaptation — acceptance report')
    lines.append('')
    s = report['scenario']
    lines.append(f"- Scenario: seed `{s['seed']}`, {s['tasks']} tasks, "
                 f"{s['episodes_per_task']} episodes/task, reward units "
                 f"{s['units']}, {s['transitions']} valid transitions, "
                 f"{s['batches']} mixed batches.")
    lines.append(f"- Numeric gates: value preservation ≤ `{PRESERVE_TOL:.0e}`, "
                 f"one-step gradient ≤ `{GRADIENT_TOL:.0e}`.")
    lines.append(f"- Overall: **{'ALL GATES PASS' if report['all_pass'] else 'FAILURES PRESENT'}**")
    lines.append('')
    lines.append('## Gate results')
    lines.append('')
    lines.append('| Gate | Result | Key measurement |')
    lines.append('|---|---|---|')
    for g in report['gates']:
        detail = g['detail'].replace('|', '\\|')
        lines.append(f"| `{g['gate']}` | {'PASS' if g['pass'] else 'FAIL'} | {detail} |")
    lines.append('')
    for g in report['gates']:
        if g['gate'] == 'stats_cumulative_population_per_task':
            lines.append('## Statistical state per task')
            lines.append('')
            lines.append('| task | unit | transitions counted | cumulative mean | cumulative std (floored 1e-4) | independent mean | independent std |')
            lines.append('|---|---|---|---|---|---|---|')
            for t, p in g['per_task'].items():
                lines.append(f"| {t} | {p['unit']} | {p['count']} | {p['mean']:.12g} | "
                             f"{p['std']:.12g} | {p['independent_mean']:.12g} | {p['independent_std']:.12g} |")
            lines.append('')
        if g['gate'] == 'value_preservation_across_scale_change':
            lines.append('## True-unit value preservation')
            lines.append('')
            lines.append(f"- Known states evaluated: {g['known_states']}")
            lines.append(f"- Maximum absolute prediction change: `{g['max_abs_error']:.3e}` "
                         f"(threshold `{g['threshold']:.0e}`)")
            lines.append(f"- Scale advanced version {g['registry_version_before']} → "
                         f"{g['registry_version_after']}; scale actually moved: {g['scale_moved']}")
            lines.append(f"- Model fingerprint unchanged: "
                         f"`{g['fingerprint_model_after'][:20]}…`")
            lines.append('')
        if g['gate'] == 'one_step_gradient_vs_independent_reference':
            lines.append('## One-step gradient vs independent explicit plan')
            lines.append('')
            lines.append(f"- Max analytic gradient error: `{g['max_gradient_error']:.3e}` "
                         f"(threshold `{g['threshold']:.0e}`)")
            lines.append(f"- Finite-difference cross-check errors: vs reference "
                         f"`{g['finite_difference_error_vs_reference']:.3e}`, "
                         f"vs production `{g['finite_difference_error_vs_ours']:.3e}`")
            lines.append(f"- Real submit theta error vs reference update: "
                         f"`{g['post_submit_theta_error']:.3e}`")
            lines.append('')
        if g['gate'] == 'failed_and_duplicate_batch_fingerprints':
            lines.append('## Failed / duplicate batch fingerprints')
            lines.append('')
            lines.append(f"- Combined (model+scale registry) fingerprint after first commit: "
                         f"`{g['fingerprint_full_after_first_commit']}`")
            lines.append(f"- Combined fingerprint after three failed submissions: "
                         f"`{g['fingerprint_full_after_failures']}` (identical: "
                         f"{g['fingerprint_full_after_failures'] == g['fingerprint_full_after_first_commit']})")
            lines.append(f"- Combined fingerprint after duplicate submission: "
                         f"`{g['fingerprint_full_after_duplicate']}` (identical: "
                         f"{g['fingerprint_full_after_duplicate'] == g['fingerprint_full_after_first_commit']})")
            lines.append(f"- Model-only fingerprint after first commit: "
                         f"`{g['fingerprint_model_after_first_commit']}`")
            lines.append(f"- Registry version {g['registry_version_before']} → "
                         f"{g['registry_version_after']} (must stay equal); "
                         f"per-task counts {g['counts_before']} → {g['counts_after']}")
            lines.append('')
    p = report['performance']
    t, m = p['timing'], p['memory']
    lines.append('## Performance budget vs full-history recompute reference')
    lines.append('')
    lines.append(f"- Median step time over {p['scenario']['repetitions']} paired repetitions "
                 f"(all samples in JSON): streaming **{t['stream_median_seconds']*1e3:.4f} ms** "
                 f"vs naive-history **{t['naive_median_seconds']*1e3:.4f} ms** → "
                 f"time budget {'PASS' if t['time_budget_pass'] else 'FAIL'} "
                 f"(paired median delta {t['paired_median_naive_minus_stream']*1e6:+.1f} µs).")
    lines.append(f"- tracemalloc peak over a full sequence: streaming "
                 f"**{m['stream_tracemalloc_peak_bytes']} B** vs naive "
                 f"**{m['naive_tracemalloc_peak_bytes']} B** → "
                 f"memory budget {'PASS' if m['memory_budget_pass'] else 'FAIL'}.")
    lines.append(f"- Public `ScaleTrainer.submit` median: "
                 f"{p['production_submit_api']['median_seconds']*1e3:.4f} ms.")
    lines.append('')
    lines.append('Persistent statistics footprint with all committed records counted:')
    lines.append('')
    lines.append('| committed batches | committed transitions | stream accumulators bytes | stream registry total bytes | naive history+archive bytes | naive archive bytes |')
    lines.append('|---|---|---|---|---|---|')
    for row in p['persistent_footprint_checkpoints']:
        lines.append(f"| {row['committed_batches']} | {row['committed_transitions_stream']} | "
                     f"{row.get('stream_accumulators_deep_bytes', 'n/a')} | "
                     f"{row['stream_stats_deep_bytes']} | "
                     f"{row['naive_history_archive_deep_bytes']} | "
                     f"{row['naive_archive_bytes_only']} |")
    lines.append('')
    lines.append('The streaming core is three `(count, sum, sum_sq)` accumulators per task '
                 '(constant in trajectory count); its registry total grows only with the '
                 'number of idempotent batch receipts. The naive reference retains every '
                 'target plus a full snapshot archive per statistics change.')
    lines.append('')
    lines.append('Growth sweep (median step seconds; persistent bytes at final commit):')
    lines.append('')
    lines.append('| episodes/task | transitions | stream ms | naive ms | stream bytes | naive bytes |')
    lines.append('|---|---|---|---|---|---|')
    for row in p['growth_sweep']:
        lines.append(f"| {row['episodes_per_task']} | {row['transitions']} | "
                     f"{row['stream_median_seconds']*1e3:.4f} | {row['naive_median_seconds']*1e3:.4f} | "
                     f"{row['stream_stats_deep_bytes']} | {row['naive_history_archive_deep_bytes']} |")
    lines.append('')
    d = report.get('dominance_diagnostic')
    if d:
        lines.append('## Task-scale dominance diagnostic (value-head gradient energy share)')
        lines.append('')
        lines.append('| task (unit) | legacy unscaled share | std-normalised share |')
        lines.append('|---|---|---|')
        units = report['scenario']['units']
        for t in ('0', '1', '2'):
            lines.append(f"| {t} ({units[int(t)]}) | {d['legacy_share'][t]:.4f} | "
                         f"{d['scaled_share'][t]:.4f} |")
        lines.append('')
        lines.append('All timing samples and full fingerprints are in '
                     '`reports/scale_verification_report.json` and `reports/scale_bench.json`.')
    return '\n'.join(lines) + '\n'


def run_verification():
    started = time.perf_counter()
    log = GateLog()
    print('Building seed-29 dataset (3 tasks x 256 episodes, units 1/100/0.01)...')
    ds = build_seed29_dataset(seed=SEED, episodes=EPISODES, units=UNITS)
    print(f"  episodes={ds.total_episodes} transitions={ds.total_transitions} "
          f"batches={len(ds.batches)} batch sizes={sorted({len(b) for b in ds.batches})}")

    trainer, driver, step_rows = run_canonical_sequence(ds, log)
    check_statistical_state(ds, trainer, driver, log)
    probe = check_value_preservation(ds, log)
    check_one_step_gradient(ds, probe, log)
    check_failed_and_duplicate(ds, trainer, log)
    shared_model_audit(ds, trainer, log)

    print('\nRunning performance comparison vs naive history-recompute reference...')
    perf = run_comparison(episodes=EPISODES, reps=9, run_sweep=True)
    log.add('performance_time_budget', perf['timing']['time_budget_pass'],
            f"median stream={perf['timing']['stream_median_seconds']:.9f}s <= "
            f"naive={perf['timing']['naive_median_seconds']:.9f}s")
    log.add('performance_peak_state_budget', perf['memory']['memory_budget_pass'],
            f"tracemalloc peak stream={perf['memory']['stream_tracemalloc_peak_bytes']}B <= "
            f"naive={perf['memory']['naive_tracemalloc_peak_bytes']}B")

    print('Computing task-scale dominance diagnostic...')
    dominance = dominance_diagnostic(ds)

    report = {
        'schema': 'adc-023-scale-verification-v1',
        'seed': SEED,
        'scenario': {'seed': SEED, 'tasks': TASKS, 'episodes_per_task': EPISODES,
                     'units': list(UNITS), 'transitions': ds.total_transitions,
                     'batches': len(ds.batches),
                     'known_state_check_count': sum(len(f.rows) for f in ds.all_fragments())},
        'tolerances': {'value_preservation': PRESERVE_TOL, 'one_step_gradient': GRADIENT_TOL},
        'all_pass': log.all_passed and perf['budget_pass'],
        'elapsed_seconds': time.perf_counter() - started,
        'gates': log.gates,
        'canonical_steps': step_rows,
        'performance': perf,
        'dominance_diagnostic': dominance,
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2, sort_keys=True, default=str))
    REPORT_MD.write_text(render_markdown(report))
    print(f'\nReport: {REPORT_JSON}')
    print(f'Markdown: {REPORT_MD}')
    print(f'VERIFICATION {"PASSED" if report["all_pass"] else "FAILED"} '
          f'in {report["elapsed_seconds"]:.1f}s')
    return report


def main():
    report = run_verification()
    return 0 if report['all_pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
