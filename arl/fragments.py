"""Trajectory ownership and fragment-local recurrent replay."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Transition:
    observation: float
    action: int
    reward: float
    next_observation: float
    terminated: bool
    truncated: bool
    behavior_logp: float
    # Per-task identity and the physical reward unit in which ``reward`` is
    # expressed.  The reward itself always stays in true (un-normalised) units;
    # ``unit`` only records the external scale (e.g. 1, 100 or 0.01) so that
    # callers can interpret and compare physical returns across tasks.
    task: int = 0
    unit: float = 1.0

    def __post_init__(self):
        if self.action not in (0, 1) or not all(math.isfinite(x) for x in
                (self.observation, self.reward, self.next_observation, self.behavior_logp, self.unit)):
            raise ValueError('invalid transition')
        if self.behavior_logp > 0 or (self.terminated and self.truncated):
            raise ValueError('invalid probability or boundary')
        if not isinstance(self.task, int) or self.task < 0 or not self.unit > 0:
            raise ValueError('invalid task identity or reward unit')

@dataclass(frozen=True)
class Fragment:
    actor: int
    episode: int
    start: int
    version: int
    hidden: float
    rows: tuple
    # All rows of a fragment belong to one task; ``task`` defaults to the
    # legacy single-task stream (task 0, unit 1).
    task: int = 0

    def __post_init__(self):
        object.__setattr__(self, 'rows', tuple(self.rows))
        if min(self.actor, self.episode, self.start, self.version) < 0 or not self.rows or not math.isfinite(self.hidden):
            raise ValueError('invalid fragment')
        if not isinstance(self.task, int) or self.task < 0:
            raise ValueError('invalid fragment task')
        if any(r.task != self.task for r in self.rows):
            raise ValueError('fragment mixes task identities')
        if any(r.terminated or r.truncated for r in self.rows[:-1]):
            raise ValueError('fragment crosses reset')
        if any(a.next_observation != b.observation for a,b in zip(self.rows, self.rows[1:])):
            raise ValueError('observation gap')

    @property
    def identity(self):
        return self.actor, self.episode, self.start


def replay(policy, fragment):
    h = fragment.hidden
    states, previous, probabilities, values = [], [], [], []
    for row in fragment.rows:
        previous.append(h)
        h, logp, v = policy.logp(row.observation, h, row.action)
        states.append(h); probabilities.append(logp); values.append(v)
    bootstrap = policy.forward(fragment.rows[-1].next_observation, h)[2]
    return tuple(states), tuple(previous), tuple(probabilities), tuple(values), bootstrap
