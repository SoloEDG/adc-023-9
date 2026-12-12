"""Deterministic multi-task episode source with true reward units and task ids.

The seed-29 acceptance scenario is three tasks with reward units 1, 100 and
0.01 and 256 episodes per task.  Each task owns the same partially observed
random process as :mod:`arl.sampling` (its own environment and action RNG
streams, derived from the shared root seed 29 exactly like the legacy
``Actor(actor, seed)`` convention), but every delivered reward is multiplied
by the task's physical unit and every :class:`~arl.fragments.Transition` /
:class:`~arl.fragments.Fragment` carries the task identity.

Records always retain the TRUE (unit-scaled) reward; the unit is metadata used
by the scale adaptation layer, never a replacement for the reward itself.
"""
from dataclasses import dataclass
import random

from .environment import Process
from .fragments import Fragment, Transition
from .model import Policy

SEED_29 = 29
DEFAULT_UNITS = (1.0, 100.0, 0.01)
DEFAULT_EPISODES = 256
EPISODES_PER_TASK_PER_BATCH = 16


@dataclass(frozen=True)
class TaskSpec:
    task: int
    unit: float
    episodes: int = DEFAULT_EPISODES
    seed: int = SEED_29

    def __post_init__(self):
        if self.task < 0 or self.unit <= 0 or self.episodes <= 0 or self.seed < 0:
            raise ValueError('invalid task specification')


class TaskEpisodeSampler:
    """One task's private environment/action streams; one fragment per episode.

    Mirrors :class:`arl.sampling.Actor` step-for-step (same RNG derivation,
    same auto-reset boundary convention), with reward scaling and task stamping
    added.  A call to :meth:`sample_episode` runs exactly one episode up to the
    process horizon; the collector's hidden state and episode counter survive
    across calls exactly as in the single-task actor.
    """

    def __init__(self, spec):
        self.spec = spec
        # Identical stream derivation to Actor(spec.task, seed=spec.seed).
        self.env = Process(spec.seed + spec.task)
        self.rng = random.Random(spec.seed + 1000 + spec.task)
        self.observation = self.env.reset()
        self.hidden = 0.0
        self.episode = 0

    def sample_episode(self, policy):
        spec = self.spec
        start, initial = 0, self.hidden
        rows = []
        for _ in range(self.env.horizon):
            h, p, _ = policy.forward(self.observation, self.hidden)
            action = int(self.rng.random() < p)
            _, logp, _ = policy.logp(self.observation, self.hidden, action)
            nxt, base_reward, terminal, truncated = self.env.step(action)
            # The physical reward is the base process reward expressed in the
            # task's own reward unit.  Sampling records keep this true value.
            reward = spec.unit * base_reward
            delivered = self.env.reset() if terminal or truncated else nxt
            rows.append(Transition(
                self.observation, action, reward, delivered,
                terminal, truncated, logp, task=spec.task, unit=spec.unit))
            self.observation, self.hidden = delivered, h
            if terminal or truncated:
                self.episode += 1
                self.hidden = 0.0
                break
        return Fragment(spec.task, self.episode - 1, start, policy.version,
                        initial, tuple(rows), task=spec.task)


@dataclass(frozen=True)
class TaskDataset:
    seed: int
    specs: tuple
    behavior_version: int
    episodes_by_task: dict
    batches: tuple
    batch_ids: tuple

    @property
    def tasks(self):
        return tuple(s.task for s in self.specs)

    @property
    def units(self):
        return tuple(s.unit for s in self.specs)

    def episode_count(self, task):
        return len(self.episodes_by_task[task])

    @property
    def total_episodes(self):
        return sum(len(v) for v in self.episodes_by_task.values())

    @property
    def total_transitions(self):
        return sum(len(f.rows) for fs in self.episodes_by_task.values() for f in fs)

    def all_fragments(self):
        return tuple(f for fs in self.episodes_by_task.values() for f in fs)


def generate_task_episodes(spec, policy):
    """Generate ``spec.episodes`` deterministic episode fragments for one task."""
    sampler = TaskEpisodeSampler(spec)
    return tuple(sampler.sample_episode(policy) for _ in range(spec.episodes))


def group_mixed_batches(episodes_by_task, per_batch=EPISODES_PER_TASK_PER_BATCH,
                        seed=SEED_29):
    """Slice every task's ordered episodes into aligned mixed-task batches.

    Batch ``k`` contains the same episode window ``[k*per_batch:(k+1)*per_batch]``
    of every task, so one committed batch pins one scale version for all tasks.
    Returns ``(batches, batch_ids)``.
    """
    tasks = tuple(sorted(episodes_by_task))
    counts = {t: len(episodes_by_task[t]) for t in tasks}
    if not counts or len(set(counts.values())) != 1:
        raise ValueError('mixed batching requires equal episode counts per task')
    total = counts[tasks[0]]
    if total % per_batch != 0:
        raise ValueError('episode count must divide the per-batch window')
    n_batches = total // per_batch
    batches, ids = [], []
    for k in range(n_batches):
        lo, hi = k * per_batch, (k + 1) * per_batch
        batch = tuple(f for t in tasks for f in episodes_by_task[t][lo:hi])
        batches.append(batch)
        ids.append(f'seed{seed}-mixed-{k:02d}')
    return tuple(batches), tuple(ids)


def build_seed29_dataset(seed=SEED_29, episodes=DEFAULT_EPISODES,
                         units=DEFAULT_UNITS, policy=None,
                         per_batch=EPISODES_PER_TASK_PER_BATCH):
    """Build the exact seed-29 / 3-task / 256-episode acceptance dataset."""
    if policy is None:
        policy = Policy()
    specs = tuple(TaskSpec(task=t, unit=float(u), episodes=episodes, seed=seed)
                  for t, u in enumerate(units))
    episodes_by_task = {s.task: generate_task_episodes(s, policy) for s in specs}
    batches, batch_ids = group_mixed_batches(episodes_by_task, per_batch, seed)
    return TaskDataset(seed=seed, specs=specs, behavior_version=policy.version,
                       episodes_by_task=episodes_by_task, batches=batches,
                       batch_ids=batch_ids)
