"""Credit-assignment invariants for the self-play rollout.

These cover two requirements from the Phase-3 design spec
(``docs/specs/2026-06-23-selfplay-design.md``, "Testing" groups 2 and 3) that
the existing rollout/advantage tests exercise only indirectly:

* **Gradient isolation** — a hand records the *learner's* decisions and only
  those; the frozen opponent's decisions must never enter the training batch
  (no gradient flows through the frozen snapshot).
* **Deal-conditioned baseline** — replaying one fixed deal with a deterministic
  policy yields identical hand outcomes, so the deal's intrinsic card luck
  cancels in ``group_advantages`` and every advantage is zero. This is the
  degenerate all-equal group the spec names, and it is the mechanism that makes
  the GRPO advantage isolate decision quality rather than the deal.

They assert only counts / returns / advantages — never an exploitability
magnitude — so they are unaffected by the solver-bridge indexing of the
exploitability metric.
"""

import random

import pytest

from pokereval.interface.types import GameVariant
from pokereval.engine.kuhn_leduc import load_game
from pokereval.rl.sampler import MockSamplingClient
from pokereval.rl.advantage import group_advantages
from pokereval.rl.selfplay.game import sample_deal
from pokereval.rl.selfplay.rollout import play_hand, play_group


def _first_legal(prompt: str) -> str:
    line = next(l for l in prompt.splitlines() if l.startswith("Legal actions:"))
    return line.split(":", 1)[1].split(",")[0].strip()


class _CountingSampler:
    """Wraps a SamplingClient and counts how many decision nodes it answered."""

    def __init__(self, inner):
        self._inner = inner
        self.calls = 0

    def sample(self, prompt, n, temperature):
        self.calls += 1
        return self._inner.sample(prompt, n, temperature)

    def sample_many(self, prompts, n, temperature):
        self.calls += len(prompts)
        return self._inner.sample_many(prompts, n, temperature)


@pytest.mark.openspiel
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("learner_seat", [0, 1])
def test_only_learner_decisions_are_recorded(seed, learner_seat):
    """Every learner decision is recorded exactly once and no opponent decision
    is — so the training batch carries gradient only for the learning seat."""
    game = load_game(GameVariant.LEDUC)
    deal = sample_deal(game, random.Random(seed))
    learner = _CountingSampler(MockSamplingClient(action_for=_first_legal))
    opponent = _CountingSampler(MockSamplingClient(action_for=_first_legal))
    encode = lambda s: [ord(c) for c in s]

    hr = play_hand(game, GameVariant.LEDUC, deal, learner, opponent,
                   learner_seat, encode, temperature=1.0)

    # The opponent actually acted (otherwise the exclusion is vacuous)...
    assert opponent.calls >= 1
    # ...yet exactly the learner's decisions were recorded — one per learner turn.
    assert len(hr.decisions) == learner.calls
    # ...and strictly fewer than the total decisions in the hand (opponent excluded).
    assert len(hr.decisions) < learner.calls + opponent.calls


@pytest.mark.openspiel
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_deal_conditioned_advantage_cancels_card_luck(seed):
    """A group replayed from one fixed deal under a deterministic policy produces
    identical returns, so the deal-conditioned baseline cancels them to zero
    advantage — the card luck, not decision quality, is what got removed."""
    game = load_game(GameVariant.LEDUC)
    deal = sample_deal(game, random.Random(seed))
    sampler = MockSamplingClient(action_for=_first_legal)
    encode = lambda s: [ord(c) for c in s]

    results = play_group(game, GameVariant.LEDUC, deal, sampler, sampler,
                         learner_seat=0, encode=encode, temperature=1.0, hands=4)
    returns = [hr.learner_return for hr in results]

    # Deterministic policy on a fixed deal → the same hand every time.
    assert len(set(returns)) == 1
    # The whole deal value is the baseline, so nothing survives as advantage.
    assert group_advantages(returns) == [0.0, 0.0, 0.0, 0.0]
