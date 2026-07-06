from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable


@dataclass
class Completion:
    text: str
    tokens: list[int]
    logprobs: list[float]


@runtime_checkable
class SamplingClient(Protocol):
    def sample(self, prompt: str, n: int, temperature: float) -> list[Completion]:
        ...

    def sample_many(
        self, prompts: list[str], n: int, temperature: float
    ) -> list[list[Completion]]:
        """Sample for several prompts; result[i] is the completions for prompts[i]."""
        ...


@runtime_checkable
class AnalyticSampler(Protocol):
    """A sampler that can report its *exact* action distribution per prompt.

    Any policy whose action probabilities are known in closed form (a tabular
    softmax, a CFR/Nash policy, a fixed mixed distribution) can implement this in
    addition to the sampling ``SamplingClient`` interface. When it does, the
    evaluator reads the distribution directly instead of *estimating* it from a
    finite batch of samples — removing the (upward-biased, ``O(1/samples)``)
    Monte-Carlo error from the mixed-exploitability metric. See
    ``rl.evaluate.analytic_distribution`` and ``docs/exact-exploitability.md``.

    ``action_dist(prompt, temperature)`` returns ``{action_value: probability}``
    over the prompt's legal actions (the same ``Action.value`` strings a parsed
    ``ACTION:`` line yields), summing to ~1. It must be consistent with
    ``sample`` at the same temperature — i.e. ``sample`` draws from exactly this
    distribution — so exact and Monte-Carlo evaluation agree in expectation.
    """

    def action_dist(self, prompt: str, temperature: float) -> dict[str, float]:
        ...


def supports_analytic(sampler: object) -> bool:
    """True if *sampler* can report exact action distributions (``action_dist``).

    Used by the evaluator to prefer the noise-free analytic path when available
    and fall back to Monte-Carlo sampling otherwise. Duck-typed (rather than an
    ``isinstance`` against ``AnalyticSampler``) so a plain object with a callable
    ``action_dist`` qualifies without inheriting the Protocol.
    """
    return callable(getattr(sampler, "action_dist", None))


class MockSamplingClient:
    """Offline sampler. Emits 'ACTION: <action>' with deterministic dummy tokens."""

    def __init__(
        self,
        action_for: Callable[[str], str] | None = None,
        fixed_action: str = "check",
    ):
        self._action_for = action_for
        self._fixed = fixed_action

    def sample(self, prompt: str, n: int, temperature: float) -> list[Completion]:
        action = self._action_for(prompt) if self._action_for else self._fixed
        text = f"ACTION: {action}"
        # deterministic dummy token ids/logprobs (1 per character, content irrelevant offline)
        tokens = [ord(ch) % 256 for ch in text]
        logprobs = [-1.0] * len(tokens)
        return [Completion(text=text, tokens=list(tokens), logprobs=list(logprobs)) for _ in range(n)]

    def sample_many(
        self, prompts: list[str], n: int, temperature: float
    ) -> list[list[Completion]]:
        return [self.sample(p, n, temperature) for p in prompts]
