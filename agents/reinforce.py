"""REINFORCE policy-gradient agent (tabular Softmax policy).

SNAKE-16: tabular Softmax policy.
"""

import random
from math import exp, isfinite

from configs.settings import RL_CONFIG, Action
from environment.game import SnakeState

N_ACTIONS = len(Action)
ACTIONS = tuple(Action)


# ==================================================
# SNAKE-16: tabular Softmax policy
# ==================================================

def softmax(logits):
    """Numerically stable Softmax: subtract the maximum logit first."""
    values = list(logits)
    if not values:
        raise ValueError("logits must not be empty.")
    if not all(isfinite(v) for v in values):
        raise ValueError("logits must be finite.")
    shift = max(values)
    exps = [exp(v - shift) for v in values]  # largest term is exp(0) == 1
    total = sum(exps)
    return [e / total for e in exps]


class SoftmaxPolicy:
    """Stochastic policy with three logits per full SnakeState.

    Unseen states behave as if every action had ``initial_logit`` (uniform by
    default). Reading probabilities never mutates the table; entries are
    created only when parameters are updated.
    """

    def __init__(self, seed: int | None = RL_CONFIG.random_seed, initial_logit: float = 0.0):
        if not isfinite(initial_logit):
            raise ValueError("initial_logit must be finite.")
        self.seed = seed
        self.initial_logit = float(initial_logit)
        self._rng = random.Random(seed)
        self.logits: dict[SnakeState, list[float]] = {}

    def reseed(self, seed: int | None) -> None:
        """Restart the sampling generator."""
        self.seed = seed
        self._rng = random.Random(seed)

    @staticmethod
    def _check_state(state) -> None:
        if not isinstance(state, SnakeState):
            raise TypeError("state must be a SnakeState.")

    def peek_logits(self, state: SnakeState) -> tuple[float, ...]:
        """Logits for a state without creating a table entry."""
        self._check_state(state)
        stored = self.logits.get(state)
        if stored is None:
            return (self.initial_logit,) * N_ACTIONS
        return tuple(stored)

    def logits_for(self, state: SnakeState) -> list[float]:
        """Mutable logits for a state, initialized consistently if unseen."""
        self._check_state(state)
        return self.logits.setdefault(state, [self.initial_logit] * N_ACTIONS)

    def probabilities(self, state: SnakeState) -> list[float]:
        """Valid probability distribution over LEFT, STRAIGHT, RIGHT."""
        return softmax(self.peek_logits(state))

    def sample_action(self, state: SnakeState) -> Action:
        """Sample from the policy using the seeded generator."""
        probs = self.probabilities(state)
        draw = self._rng.random()
        cumulative = 0.0
        for action, p in zip(ACTIONS, probs):
            cumulative += p
            if draw < cumulative:
                return action
        return ACTIONS[-1]  # guards against rounding at the upper edge

    def greedy_action(self, state: SnakeState) -> Action:
        """Highest-logit action; exact ties go to the first of LEFT, STRAIGHT, RIGHT.

        Does not touch the random generator or the logit table.
        """
        logits = self.peek_logits(state)
        return ACTIONS[max(range(N_ACTIONS), key=logits.__getitem__)]
