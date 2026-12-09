"""Read-only action selection for the frozen robustness policies."""

from dataclasses import dataclass

from configs.robustness import VALUE_ITERATION_FALLBACK
from configs.settings import Action
from evaluation.evaluate import make_greedy_selector


@dataclass(frozen=True)
class PolicyInspection:
    action: Action
    known: bool
    fallback: bool
    values: tuple[float, ...] = ()


class FrozenGreedySelector:
    """Use the existing greedy selector and count Value Iteration misses."""

    def __init__(self, model):
        self._select = make_greedy_selector(model)
        self._uses_fallback = isinstance(model, dict)
        self._table = model if self._uses_fallback else (
            model.q_table if hasattr(model, "q_table") else model.logits
        )
        self._read_values = None if self._uses_fallback else (
            model.peek_values if hasattr(model, "q_table") else model.probabilities
        )
        self.unseen_count = 0
        self.fallback_count = 0

    def __call__(self, state):
        if state not in self._table:
            self.unseen_count += 1
            if self._uses_fallback:
                self.fallback_count += 1
                return VALUE_ITERATION_FALLBACK
        return self._select(state)

    def inspect(self, state):
        """Preview the greedy decision without counting, writing or sampling."""
        known = state in self._table
        fallback = self._uses_fallback and not known
        action = VALUE_ITERATION_FALLBACK if fallback else self._select(state)
        values = () if self._read_values is None else tuple(self._read_values(state))
        return PolicyInspection(Action(action), known, fallback, values)
