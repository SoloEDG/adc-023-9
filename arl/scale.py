"""Per-task interpretable value-scale adaptation for the shared model.

Design contract (feature iteration 9)
--------------------------------------

* Sampling records (:class:`~arl.fragments.Transition` /
  :class:`~arl.fragments.Fragment`) keep the TRUE reward units and a task id.
* For every task the registry accumulates the **population mean and standard
  deviation of all corrected (V-trace) targets produced from the batch-start
  snapshot**, each valid transition counted exactly once and equally weighted.
  With no history the statistic is ``(mean=0, std=1)``; once history exists the
  reported std is floored at ``1e-4``.  Cumulative sufficient statistics
  (count, sum, sum of squares) give O(1) per-task commit and O(1) persistent
  state regardless of trajectory volume.
* A batch pins one immutable :class:`ScalePlan` at submission start.  Every
  contribution in the batch uses that same scale version.  The batch value loss
  measures the value deviation **in that task's std units**
  ``0.5 * (q - (Y_true-mu)/sigma)^2`` where ``q`` is the SHARED value head
  output.  V-trace targets and the policy advantage are built in TRUE return
  units by denormalising the shared head with the pinned plan
  ``V_true = sigma*q + mu`` and feeding true rewards to
  :func:`arl.targets.construct`.
* New statistics take effect only inside a successful, idempotent
  :meth:`ScaleTrainer.submit` commit.  Pending fragments never touch the
  registry; a failing batch raises before any state swap; a duplicate batch id
  returns the stored receipt and never advances statistics or parameters.
* A scale-only statistics advance does not move the model's true-unit value
  predictions: the current shared parameters carry a per-task
  :class:`TaskAnchor` naming the scale coordinate under which they were last
  trained.  The fresh plan is used by the NEXT batch's learning step.  Thus
  after a scale change and before new value learning every known state's
  physical prediction is unchanged (exact identity in this implementation).
* The shared 7-parameter policy is the only thing trained by gradients; task
  state is scale statistics/anchors only.  Tasks are never isolated into
  independent policies or optimisers.
"""
from dataclasses import dataclass, field
import hashlib
import json
import math

from .model import Policy
from .fragments import replay
from .correction import weights
from .targets import construct

STD_FLOOR = 1e-4
INITIAL_MEAN = 0.0
INITIAL_STD = 1.0
SHARED_PARAMETER_COUNT = 7


# ---------------------------------------------------------------------------
# Statistics and immutable scale plans
# ---------------------------------------------------------------------------

def make_stat(task, count, sum_x, sum_x2, unit=1.0, std_floor=STD_FLOOR):
    """Derive the cumulative population moments from sufficient statistics."""
    task = int(task)
    if count <= 0:
        return ScaleStat(task=task, count=0, mean=INITIAL_MEAN, std=INITIAL_STD,
                         sum_x=0.0, sum_x2=0.0, unit=float(unit))
    mean = sum_x / count
    second = sum_x2 / count
    variance = second - mean * mean
    # Cancel small negative rounding artefacts of the moment identity.
    if variance < 0.0:
        scale = max(1.0, abs(second), abs(mean * mean))
        if variance > -1e-12 * scale:
            variance = 0.0
        else:
            raise ValueError('non-finite scale statistics')
    std = math.sqrt(variance)
    if std < std_floor:
        std = std_floor
    return ScaleStat(task=task, count=int(count), mean=mean, std=std,
                     sum_x=float(sum_x), sum_x2=float(sum_x2), unit=float(unit))


@dataclass(frozen=True)
class ScaleStat:
    """One task's committed cumulative target scale."""
    task: int
    count: int
    mean: float
    std: float
    sum_x: float
    sum_x2: float
    unit: float = 1.0

    def normalize(self, true_value):
        """Map a true-unit value into this scale's std coordinate."""
        return (true_value - self.mean) / self.std

    def denormalize(self, normalized_value):
        """Restore a std-coordinate prediction to the task's true units."""
        return self.std * normalized_value + self.mean


@dataclass(frozen=True)
class ScalePlan:
    """Immutable batch-start snapshot: one consistent scale version."""
    version: int
    stats: tuple

    def stat_for(self, task, unit=1.0):
        task = int(task)
        for stat in self.stats:
            if stat.task == task:
                return stat
        return make_stat(task, 0, 0.0, 0.0, unit)

    def tasks(self):
        return tuple(s.task for s in self.stats)


@dataclass(frozen=True)
class ScaleCommit:
    batch_id: str
    version: int
    previous_version: int
    total_added: int
    per_task: tuple          # ((task, added_count, new_count, ScaleStat), ...)
    fingerprint: str
    duplicate: bool = False


class ScaleRegistry:
    """Cumulative per-task population moments with atomic idempotent commits."""

    def __init__(self, units=None, std_floor=STD_FLOOR):
        self.std_floor = float(std_floor)
        # task -> [count, sum(target), sum(target**2), reward unit]
        self._acc = {}
        if units:
            for task, unit in dict(units).items():
                self.register_task(task, unit)
        self.version = 0
        self._receipts = {}

    def register_task(self, task, unit=1.0):
        task = int(task)
        if unit <= 0 or not math.isfinite(unit):
            raise ValueError('invalid reward unit')
        if task not in self._acc:
            self._acc[task] = [0, 0.0, 0.0, float(unit)]
        else:
            self._acc[task][3] = float(unit)
        return self

    def snapshot(self):
        """Return the current scale version as an immutable plan (no mutation)."""
        stats = tuple(sorted(
            (make_stat(t, acc[0], acc[1], acc[2], acc[3], self.std_floor)
             for t, acc in self._acc.items()),
            key=lambda s: s.task))
        return ScalePlan(self.version, stats)

    def current_stat(self, task, unit=1.0):
        acc = self._acc.get(int(task))
        if acc is None:
            return make_stat(int(task), 0, 0.0, 0.0, unit, self.std_floor)
        return make_stat(int(task), acc[0], acc[1], acc[2], acc[3], self.std_floor)

    def is_committed(self, batch_id):
        return batch_id in self._receipts

    def commit(self, batch_id, targets_by_task):
        """Advance statistics from one batch's true corrected targets.

        Idempotent: a repeated ``batch_id`` returns the original receipt and
        advances nothing.  All validation and moment arithmetic happens on a
        copy; the live accumulators are swapped only after success, so a
        failure leaves the statistical state untouched.
        """
        if not isinstance(batch_id, str) or not batch_id:
            raise ValueError('batch id required')
        if batch_id in self._receipts:
            return self._receipts[batch_id]

        new_acc = {t: list(a) for t, a in self._acc.items()}
        per_task = []
        total_added = 0
        for task, values in dict(targets_by_task).items():
            task = int(task)
            values = tuple(values)
            if not values:
                continue
            if any(not math.isfinite(v) for v in values):
                raise ValueError('scale targets must be finite')
            if task not in new_acc:
                new_acc[task] = [0, 0.0, 0.0, 1.0]
            acc = new_acc[task]
            sum_x = math.fsum(values)
            sum_x2 = math.fsum(v * v for v in values)
            acc[0] += len(values)
            acc[1] += sum_x
            acc[2] += sum_x2
            total_added += len(values)
            stat = make_stat(task, acc[0], acc[1], acc[2], acc[3], self.std_floor)
            per_task.append((task, len(values), acc[0], stat))

        per_task = tuple(sorted(per_task, key=lambda x: x[0]))
        previous_version = self.version
        new_version = previous_version + 1
        # Atomic swap.
        self._acc = new_acc
        self.version = new_version
        receipt = ScaleCommit(batch_id=batch_id, version=new_version,
                               previous_version=previous_version,
                               total_added=total_added, per_task=per_task,
                               fingerprint=registry_fingerprint(self))
        self._receipts[batch_id] = receipt
        return receipt

    def fingerprint(self):
        return registry_fingerprint(self)


# ---------------------------------------------------------------------------
# Model-side task adaptation state and the shared scaled evaluation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TaskAnchor:
    """Scale coordinate under which the current shared parameters were learned.

    ``V_true = std * q_shared + mean`` for the shared value head output
    ``q_shared``.  This is task-related state, not a separate policy.
    """
    mean: float = INITIAL_MEAN
    std: float = INITIAL_STD
    version: int = 0
    unit: float = 1.0

    def true_value(self, q_shared):
        return self.std * q_shared + self.mean


@dataclass(frozen=True)
class ScaleTrainState:
    """Immutable training state: one shared 7-param policy + task anchors."""
    policy: Policy = field(default_factory=Policy)
    momentum: tuple = (0.0,) * SHARED_PARAMETER_COUNT
    step: int = 0
    anchors: dict = field(default_factory=dict)

    def anchor_for(self, task, unit=1.0):
        anchor = self.anchors.get(int(task))
        if anchor is None:
            return TaskAnchor(INITIAL_MEAN, INITIAL_STD, 0, float(unit))
        return anchor

    def true_value(self, task, observation, hidden, unit=1.0):
        """True-return-unit value of the shared model at ``(obs, hidden_in)``."""
        q_shared = self.policy.forward(observation, hidden)[2]
        return self.anchor_for(task, unit).true_value(q_shared)


@dataclass(frozen=True)
class ScaledResult:
    task: int
    fragment_identity: tuple
    count: int
    loss: float
    gradient: tuple                 # per-transition mean gradient (7,)
    q_values: tuple                 # shared head canonical outputs
    values_true: tuple              # sigma*q+mu fed to V-trace
    targets_true: tuple             # corrected targets in true units
    advantages_true: tuple          # policy advantages in true units
    targets_norm: tuple             # (Y_true-mu)/sigma used by value loss
    plan_version: int
    mean: float
    std: float
    unit: float


@dataclass(frozen=True)
class BatchEvaluation:
    results: tuple
    count: int
    gradient: tuple                 # pooled per-transition gradient (7,)
    loss: float

    def targets_by_task(self):
        out = {}
        for result in self.results:
            out.setdefault(result.task, []).extend(result.targets_true)
        return {t: tuple(v) for t, v in out.items()}


def evaluate_scaled(policy, fragment, stat, plan_version=0):
    """One fragment under a pinned per-task scale stat.

    Mirrors the analytic recurrent reverse pass of
    :func:`arl.learner.evaluate`, with two explicit scale contracts:

    * V-trace runs on TRUE-unit values ``sigma*q+mu`` and raw true rewards, so
      ``targets_true`` / ``advantages_true`` are physical returns.
    * The value loss residual is the std-unit deviation
      ``q - (Y_true-mu)/sigma``; the policy residual keeps the true-unit
      advantage.  Targets/advantages are fixed once for the gradient, as in
      the base engine's gradient-check discipline.
    """
    if fragment.version > policy.version:
        raise ValueError('future behavior version')
    stat = stat if isinstance(stat, ScaleStat) else ScaleStat(
        task=fragment.task, count=0, mean=stat[0], std=stat[1],
        sum_x=0.0, sum_x2=0.0, unit=getattr(fragment.rows[0], 'unit', 1.0))
    n = len(fragment.rows)
    hs, previous, logp, q_values, q_bootstrap = replay(policy, fragment)

    mu, sigma = stat.mean, stat.std
    values_true = tuple(sigma * q + mu for q in q_values)
    bootstrap_true = sigma * q_bootstrap + mu

    rho, trace = weights(logp, tuple(r.behavior_logp for r in fragment.rows))
    targets_true, advantages_true = construct(
        fragment.rows, values_true, bootstrap_true, rho, trace)
    targets_norm = tuple((y - mu) / sigma for y in targets_true)

    loss = math.fsum(
        -lp * adv + 0.5 * (q - y_norm) ** 2
        for lp, adv, q, y_norm in zip(logp, advantages_true, q_values, targets_norm)
    ) / n

    wx, wh, b, wp, bp, wv, bv = policy.theta
    grad = [0.0] * SHARED_PARAMETER_COUNT
    carry = 0.0
    for i in range(n - 1, -1, -1):
        row = fragment.rows[i]
        h = hs[i]
        p = policy.forward(row.observation, previous[i])[1]
        # Policy path: d(-log pi(a) * A_true)/dz = (p - a) * A_true.
        dz = (p - row.action) * advantages_true[i]
        # Value path: d(0.5*(q-y_norm)^2)/dq = q - y_norm (std units).
        dv = q_values[i] - targets_norm[i]
        grad[3] += dz * h
        grad[4] += dz
        grad[5] += dv * h
        grad[6] += dv
        dh = dz * wp + dv * wv + carry
        da = dh * (1.0 - h * h)
        grad[0] += da * row.observation
        grad[1] += da * previous[i]
        grad[2] += da
        carry = da * wh

    return ScaledResult(
        task=fragment.task, fragment_identity=fragment.identity, count=n,
        loss=loss, gradient=tuple(v / n for v in grad),
        q_values=tuple(q_values), values_true=values_true,
        targets_true=targets_true, advantages_true=advantages_true,
        targets_norm=targets_norm, plan_version=plan_version,
        mean=mu, std=sigma, unit=stat.unit)


def compute_batch_evaluation(state, fragments, plan):
    """Pure pooled evaluation of a batch under a pinned plan (no mutation)."""
    fragments = tuple(fragments)
    if not fragments:
        raise ValueError('empty batch')
    results = tuple(
        evaluate_scaled(state.policy, f,
                        plan.stat_for(f.task, f.rows[0].unit), plan.version)
        for f in fragments)
    count = sum(r.count for r in results)
    if count <= 0:
        raise ValueError('batch has no valid transitions')
    gradient = tuple(
        math.fsum(r.gradient[j] * r.count for r in results) / count
        for j in range(SHARED_PARAMETER_COUNT))
    loss = math.fsum(r.loss * r.count for r in results) / count
    return BatchEvaluation(results=results, count=count, gradient=gradient, loss=loss)


def apply_optimizer(state, evaluation, plan, lr=0.01, beta=0.9):
    """One shared momentum SGD step on the 7 shared parameters."""
    if not 0 <= beta < 1 or lr <= 0:
        raise ValueError('invalid optimizer settings')
    gradient = evaluation.gradient
    momentum = tuple(beta * m + g for m, g in zip(state.momentum, gradient))
    theta = tuple(w - lr * m for w, m in zip(state.policy.theta, momentum))
    anchors = dict(state.anchors)
    for result in evaluation.results:
        anchors[result.task] = TaskAnchor(
            mean=result.mean, std=result.std, version=result.plan_version,
            unit=result.unit)
    return ScaleTrainState(
        policy=Policy(state.policy.version + 1, theta),
        momentum=momentum, step=state.step + 1, anchors=anchors)


# ---------------------------------------------------------------------------
# Known-state prediction helper and fingerprints
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KnownState:
    task: int
    observation: float
    hidden: float          # input hidden before processing the observation


def collect_known_states(policy, fragments):
    """All ``(task, observation, input-hidden)`` states traversed by replay."""
    known = []
    for fragment in fragments:
        _, previous, _, _, _ = replay(policy, fragment)
        for row, hidden_in in zip(fragment.rows, previous):
            known.append(KnownState(fragment.task, row.observation, hidden_in))
    return tuple(known)


def predict_true_units(state, known_states):
    """True-unit predictions for known states using the state's task anchors."""
    predictions = []
    for known in known_states:
        q_shared = state.policy.forward(known.observation, known.hidden)[2]
        predictions.append(state.anchor_for(known.task).true_value(q_shared))
    return tuple(predictions)


def _canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(',', ':'),
                      allow_nan=False, default=_json_default)


def _json_default(obj):
    if isinstance(obj, (tuple, set)):
        return list(obj)
    if hasattr(obj, '__dict__'):
        return {k: getattr(obj, k) for k in sorted(vars(obj))}
    raise TypeError(type(obj))


def model_fingerprint(state):
    """Hash of the shared trainable model plus its task scale anchors."""
    payload = {
        'kind': 'scale-model',
        'policy_version': state.policy.version,
        'step': state.step,
        'theta': list(state.policy.theta),
        'momentum': list(state.momentum),
        'anchors': sorted(
            (int(t), a.mean, a.std, a.version, a.unit)
            for t, a in state.anchors.items()),
    }
    return hashlib.sha256(_canonical(payload).encode('utf-8')).hexdigest()


def registry_fingerprint(registry):
    payload = {
        'kind': 'scale-registry',
        'version': registry.version,
        'accumulators': sorted(
            (int(t), acc[0], acc[1], acc[2], acc[3])
            for t, acc in registry._acc.items()),
        'committed_batches': sorted(registry._receipts.keys()),
    }
    return hashlib.sha256(_canonical(payload).encode('utf-8')).hexdigest()


# ---------------------------------------------------------------------------
# Transactional trainer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Submission:
    batch_id: str
    duplicate: bool
    step: int
    plan_version: int
    evaluation: object = None
    commit: object = None
    plan: object = None
    fingerprint_before: str = ''
    fingerprint_after: str = ''


class ScaleTrainer:
    """Owns the immutable training state and the scale registry.

    ``submit`` is the only way training and statistics advance.  The batch
    plan is pinned once; evaluation and the optimizer step are pure with
    respect to the held state; the registry commit and state swap happen after
    all computation succeeds.  Repeated batch ids are served from the commit
    log without any parameter or statistics advance.
    """

    def __init__(self, registry=None, state=None, lr=0.01, beta=0.9, units=None):
        self.registry = registry if registry is not None else ScaleRegistry(units=units)
        self.state = state if state is not None else ScaleTrainState()
        self.lr = lr
        self.beta = beta
        self._committed = {}

    # -- read-only views ----------------------------------------------------
    def snapshot_plan(self):
        return self.registry.snapshot()

    def evaluate_batch(self, fragments, plan=None):
        """Evaluate (gradient/loss/targets) without advancing anything."""
        plan = plan if plan is not None else self.registry.snapshot()
        return compute_batch_evaluation(self.state, fragments, plan)

    def model_fingerprint(self):
        return model_fingerprint(self.state)

    def registry_fingerprint(self):
        return registry_fingerprint(self.registry)

    def fingerprint(self):
        return hashlib.sha256(
            (self.model_fingerprint() + self.registry_fingerprint()).encode()
        ).hexdigest()

    def predict_true(self, known_states):
        return predict_true_units(self.state, known_states)

    def committed_ids(self):
        return tuple(sorted(self._committed))

    # -- the transactional submission -------------------------------------
    def submit(self, batch_id, fragments):
        if not isinstance(batch_id, str) or not batch_id:
            raise ValueError('batch id required')
        if batch_id in self._committed:
            cached = self._committed[batch_id]
            fp = self.fingerprint()
            return Submission(
                batch_id=batch_id, duplicate=True, step=self.state.step,
                plan_version=cached.plan_version, evaluation=None,
                commit=cached.commit, fingerprint_before=fp,
                fingerprint_after=fp)

        fragments = tuple(fragments)
        if not fragments:
            raise ValueError('empty batch')

        fp_before = self.fingerprint()
        # Single consistent scale version for every contribution in the batch.
        plan = self.registry.snapshot()

        # All heavy/possibly-failing computation happens before any swap.
        evaluation = compute_batch_evaluation(self.state, fragments, plan)
        new_state = apply_optimizer(self.state, evaluation, plan,
                                   lr=self.lr, beta=self.beta)

        # The statistical object is exactly this snapshot's corrected targets,
        # grouped by task, every valid transition once.
        targets_by_task = evaluation.targets_by_task()
        commit = self.registry.commit(batch_id, targets_by_task)

        # Commit the new immutable model state only after the scale commit.
        self.state = new_state
        fp_after = self.fingerprint()

        submission = Submission(
            batch_id=batch_id, duplicate=False, step=new_state.step,
            plan_version=plan.version, evaluation=evaluation, commit=commit,
            plan=plan, fingerprint_before=fp_before, fingerprint_after=fp_after)
        self._committed[batch_id] = submission
        return submission

    def describe(self):
        """Report shared trainable parameters separately from task state."""
        return {
            'shared_trainable_parameter_count': SHARED_PARAMETER_COUNT,
            'shared_parameter_names': ('wx', 'wh', 'b', 'wp', 'bp', 'wv', 'bv'),
            'shared_theta': list(self.state.policy.theta),
            'shared_momentum': list(self.state.momentum),
            'policy_version': self.state.policy.version,
            'step': self.state.step,
            'task_related_state': {
                str(task): {
                    'anchor_mean': anchor.mean,
                    'anchor_std': anchor.std,
                    'anchor_plan_version': anchor.version,
                    'reward_unit': anchor.unit,
                    'committed_count': self.registry.current_stat(task, anchor.unit).count,
                    'cumulative_mean': self.registry.current_stat(task, anchor.unit).mean,
                    'cumulative_std': self.registry.current_stat(task, anchor.unit).std,
                }
                for task, anchor in sorted(self.state.anchors.items())},
            'registry_version': self.registry.version,
            'committed_batch_ids': list(self._committed),
        }
