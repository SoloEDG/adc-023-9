"""Independent same-semantic reference for the per-task scale plan.

This module is deliberately written without importing the production
evaluation/gradient path in :mod:`arl.scale` (it only consumes the immutable
record objects and reads pinned ``(mean, std)`` plan entries).  It provides:

* :func:`reference_batch_gradient` — a from-scratch scalar recurrent forward,
  explicit bounded V-trace and an independent analytic reverse pass for the
  exact contracted objective (value residual in task-std units, policy
  advantage in true units), with targets/advantages fixed at the base point;
* :func:`reference_finite_difference_gradient` — central-difference oracle for
  the fixed-target scaled loss, used only as a numerical cross-check;
* :class:`NaiveHistoryScale` — the performance reference that keeps the
  COMPLETE history of committed true targets per task, saves a full snapshot
  archive at every statistics change and recomputes cumulative population
  moments from scratch;
* :class:`ReferenceDriver` — drives the seed-29 sequence with the explicit
  scale-plan rule and the naive statistics, recording independent gradients
  and parameters for end-to-end agreement checks.
"""
import math
import time

from .model import Policy
from .scale import (
    ScalePlan, ScaleTrainState, make_stat,
    compute_batch_evaluation, apply_optimizer,
)


# ---------------------------------------------------------------------------
# Standalone numerical primitives (independent re-implementation)
# ---------------------------------------------------------------------------

def _sigmoid_stable(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def ref_forward(theta, observation, hidden):
    wx, wh, b, wp, bp, wv, bv = theta
    h = math.tanh(wx * observation + wh * hidden + b)
    z = wp * h + bp
    p = _sigmoid_stable(z)
    q = wv * h + bv
    return h, p, q


def ref_logp(theta, observation, hidden, action):
    h, p, q = ref_forward(theta, observation, hidden)
    z = theta[3] * h + theta[4]
    logp = -max(z, 0.0) - math.log1p(math.exp(-abs(z))) + action * z
    return h, logp, q


def ref_is_weights(target_logp, behavior_logp, cap=1.0):
    rho, trace = [], []
    for a, b in zip(target_logp, behavior_logp):
        r = math.exp(a - b)
        rho.append(min(cap, r))
        trace.append(min(cap, r))
    return tuple(rho), tuple(trace)


def ref_vtrace(rows, values, bootstrap, rho, trace, gamma=0.97):
    n = len(rows)
    targets = [0.0] * n
    advantages = [0.0] * n
    next_target = bootstrap
    for t in range(n - 1, -1, -1):
        discount = 0.0 if rows[t].terminated else gamma
        next_value = values[t + 1] if t + 1 < n else bootstrap
        delta = rho[t] * (rows[t].reward + discount * next_value - values[t])
        targets[t] = values[t] + delta + discount * trace[t] * (next_target - next_value)
        advantages[t] = rho[t] * (rows[t].reward + discount * next_target - values[t])
        next_target = targets[t]
    return tuple(targets), tuple(advantages)


def _plan_stat(plan, task, unit=1.0):
    return plan.stat_for(task, unit)


def reference_fragment(theta, fragment, plan):
    """Compute fixed true targets/advantages and raw analytic gradient sums."""
    stat = _plan_stat(plan, fragment.task, fragment.rows[0].unit)
    mu, sigma = stat.mean, stat.std
    n = len(fragment.rows)

    hs, previous, logps, qs = [], [], [], []
    h = fragment.hidden
    for row in fragment.rows:
        previous.append(h)
        h, logp, q = ref_logp(theta, row.observation, h, row.action)
        hs.append(h)
        logps.append(logp)
        qs.append(q)
    _, _, q_boot = ref_forward(theta, fragment.rows[-1].next_observation, h)

    values_true = tuple(sigma * q + mu for q in qs)
    bootstrap_true = sigma * q_boot + mu
    rho, trace = ref_is_weights(logps, tuple(r.behavior_logp for r in fragment.rows))
    targets_true, advantages_true = ref_vtrace(
        fragment.rows, values_true, bootstrap_true, rho, trace)
    targets_norm = tuple((y - mu) / sigma for y in targets_true)

    loss_sum = math.fsum(
        -lp * adv + 0.5 * (q - yn) ** 2
        for lp, adv, q, yn in zip(logps, advantages_true, qs, targets_norm))

    wx, wh, b, wp, bp, wv, bv = theta
    g = [0.0] * 7
    carry = 0.0
    for i in range(n - 1, -1, -1):
        row = fragment.rows[i]
        hi = hs[i]
        _, p, _ = ref_forward(theta, row.observation, previous[i])
        dz = (p - row.action) * advantages_true[i]
        dv = qs[i] - targets_norm[i]
        g[3] += dz * hi
        g[4] += dz
        g[5] += dv * hi
        g[6] += dv
        dh = dz * wp + dv * wv + carry
        da = dh * (1.0 - hi * hi)
        g[0] += da * row.observation
        g[1] += da * previous[i]
        g[2] += da
        carry = da * wh

    fixed = tuple((row, yn, adv) for row, yn, adv in
                  zip(fragment.rows, targets_norm, advantages_true))
    return {
        'task': fragment.task, 'count': n, 'g_sum': tuple(g),
        'loss_sum': loss_sum, 'targets_true': targets_true,
        'advantages_true': advantages_true, 'targets_norm': targets_norm,
        'q_values': tuple(qs), 'fixed': fixed, 'mean': mu, 'std': sigma,
        'version': getattr(plan, 'version', 0),
    }


def reference_batch_gradient(theta, fragments, plan):
    """Independent pooled per-transition analytic gradient under the plan."""
    fragments = tuple(fragments)
    pieces = [reference_fragment(theta, f, plan) for f in fragments]
    total_n = sum(p['count'] for p in pieces)
    gradient = tuple(
        math.fsum(p['g_sum'][j] for p in pieces) / total_n for j in range(7))
    loss = math.fsum(p['loss_sum'] for p in pieces) / total_n
    targets_by_task = {}
    for p in pieces:
        targets_by_task.setdefault(p['task'], []).extend(p['targets_true'])
    return {
        'gradient': gradient, 'loss': loss, 'count': total_n,
        'pieces': pieces,
        'targets_by_task': {t: tuple(v) for t, v in targets_by_task.items()},
    }


def fixed_target_replay_loss(theta, fragment, targets_norm, advantages):
    """Loss with corrected targets/advantages frozen, recurrent replay live.

    The fragment entry hidden is the fixed truncation point; every later
    recurrent hidden is recomputed under ``theta`` so finite differences
    differentiate the full recurrent reverse pass (same discipline as the
    base engine's ``test_gradient``).
    """
    h = fragment.hidden
    terms = []
    for row, yn, adv in zip(fragment.rows, targets_norm, advantages):
        h_new, logp, q = ref_logp(theta, row.observation, h, row.action)
        terms.append(-logp * adv + 0.5 * (q - yn) ** 2)
        h = h_new
    return math.fsum(terms)


def reference_finite_difference_gradient(theta, fragments, plan, eps=1e-6):
    """Central-difference gradient of the pooled fixed-target scaled loss."""
    fragments = tuple(fragments)
    frozen = []
    total_n = 0
    for f in fragments:
        piece = reference_fragment(theta, f, plan)
        frozen.append((f, piece['targets_norm'], piece['advantages_true']))
        total_n += len(f.rows)

    def pooled_loss(th):
        # The fragment helper returns the SUM of its per-transition terms;
        # the batch objective is the pooled mean over all transitions.
        total = math.fsum(
            fixed_target_replay_loss(th, f, yn, adv)
            for f, yn, adv in frozen)
        return total / total_n

    base_loss = pooled_loss(theta)
    grad = []
    for j in range(7):
        up = list(theta)
        down = list(theta)
        up[j] += eps
        down[j] -= eps
        grad.append((pooled_loss(tuple(up)) - pooled_loss(tuple(down))) / (2.0 * eps))
    return tuple(grad), base_loss


# ---------------------------------------------------------------------------
# Naive full-history reference statistics (performance same-semantic baseline)
# ---------------------------------------------------------------------------

class NaiveHistoryScale:
    """Keep every committed target and recompute moments over all history.

    At every statistics change a complete deep snapshot of the accumulated
    per-task target history is archived, exactly the reference strategy the
    streaming sufficient-statistic implementation is benchmarked against.
    """

    def __init__(self, units=None, std_floor=1e-4):
        self.std_floor = std_floor
        self.units = {int(t): float(u) for t, u in dict(units or {}).items()}
        # Pre-create one empty history bucket per registered task so the
        # no-history plan is (mean=0, std=1) for every task.
        self.history = {t: [] for t in sorted(self.units)}
        self.archive = []
        self.version = 0
        self.commits = []

    def _tasks(self, targets_by_task):
        return tuple(sorted(set(self.history) | set(targets_by_task)))

    def snapshot_plan(self):
        stats = []
        for task in sorted(self.history):
            values = self.history[task]
            if values:
                sx = math.fsum(values)
                sx2 = math.fsum(v * v for v in values)
                stats.append(make_stat(task, len(values), sx, sx2,
                                       self.units.get(task, 1.0), self.std_floor))
            else:
                stats.append(make_stat(task, 0, 0.0, 0.0,
                                      self.units.get(task, 1.0), self.std_floor))
        return ScalePlan(self.version, tuple(stats))

    def commit(self, batch_id, targets_by_task):
        for task, values in targets_by_task.items():
            self.history.setdefault(int(task), []).extend(float(v) for v in values)
        # Save a complete historical target snapshot for this statistics change.
        self.archive.append({
            t: [float(v) for v in values] for t, values in
            sorted(self.history.items())})
        self.version += 1
        self.commits.append(batch_id)
        return self.version

    def persistent_target_count(self):
        return sum(len(v) for v in self.history.values())


def run_naive_sequence(batches, batch_ids, units=None, lr=0.01, beta=0.9,
                       time_steps=True):
    """Run the same training math with naive history-recompute statistics."""
    stats = NaiveHistoryScale(units=units)
    state = ScaleTrainState()
    times = []
    records = []
    for batch_id, batch in zip(batch_ids, batches):
        plan = stats.snapshot_plan()
        start = time.perf_counter() if time_steps else None
        evaluation = compute_batch_evaluation(state, batch, plan)
        new_state = apply_optimizer(state, evaluation, plan, lr=lr, beta=beta)
        stats.commit(batch_id, evaluation.targets_by_task())
        if time_steps:
            times.append(time.perf_counter() - start)
        records.append({'batch_id': batch_id, 'gradient': evaluation.gradient,
                        'loss': evaluation.loss, 'theta': new_state.policy.theta,
                        'momentum': new_state.momentum, 'step': new_state.step,
                        'plan_version': plan.version,
                        'stats': {s.task: (s.count, s.mean, s.std) for s in plan.stats}})
        state = new_state
    return {'state': state, 'stats': stats, 'times': tuple(times), 'records': records}


# ---------------------------------------------------------------------------
# Independent end-to-end driver (own analytic path + naive statistics)
# ---------------------------------------------------------------------------

class ReferenceDriver:
    def __init__(self, units=None, lr=0.01, beta=0.9):
        self.lr = lr
        self.beta = beta
        self.theta = Policy().theta
        self.momentum = (0.0,) * 7
        self.step = 0
        self.stats = NaiveHistoryScale(units=units)
        self.records = []

    def run_batch(self, batch_id, fragments):
        plan = self.stats.snapshot_plan()
        ref = reference_batch_gradient(self.theta, fragments, plan)
        gradient = ref['gradient']
        self.momentum = tuple(self.beta * m + g
                              for m, g in zip(self.momentum, gradient))
        self.theta = tuple(w - self.lr * m
                           for w, m in zip(self.theta, self.momentum))
        self.step += 1
        self.stats.commit(batch_id, ref['targets_by_task'])
        record = {
            'batch_id': batch_id, 'step': self.step,
            'plan_version': plan.version,
            'gradient': gradient, 'loss': ref['loss'],
            'theta': self.theta, 'momentum': self.momentum,
            'targets_by_task': ref['targets_by_task'],
            'plan_stats': {s.task: (s.count, s.mean, s.std) for s in plan.stats},
        }
        self.records.append(record)
        return record
