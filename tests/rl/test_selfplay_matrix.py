"""Matrix-game self-play testbed — validates the learning core against ground truth.

Pure-Python and fast: no OpenSpiel, no backend, no account. These pin the two
claims the matrix testbed exists to make — (1) the credit-assignment + REINFORCE
core converges to the closed-form Nash where theory guarantees it (dominance), and
(2) the frozen-snapshot loop has a pure-strategy fixed point on cyclic games
(mirror ties → zero advantage → zero gradient), which motivates the NFSP-style
time-averaging the harness reports on.
"""

from __future__ import annotations

import pytest

from pokereval.rl.advantage import group_advantages
from pokereval.rl.selfplay.tabular import TabularPolicy, _action_from_text
from pokereval.rl.selfplay.matrix import (
    SymmetricGame,
    dominance_game,
    matrix_selfplay,
    rock_paper_scissors,
    run_demo,
)


# --- closed-form exploitability (the ground truth) --------------------------

def test_rps_closed_form_exploitability():
    rps = rock_paper_scissors()
    uniform = {a: 1 / 3 for a in rps.actions}
    # The uniform mix is the unique Nash → exploitability exactly 0.
    assert rps.exploitability(uniform) == pytest.approx(0.0)
    # Every *pure* RPS strategy is maximally exploitable: a best responder always
    # has a counter that wins outright (+1/round).
    for a in rps.actions:
        assert rps.exploitability({a: 1.0}) == pytest.approx(1.0)


def test_dominance_closed_form_exploitability():
    dom = dominance_game()
    assert dom.exploitability({"high": 1.0}) == pytest.approx(0.0)   # pure Nash
    assert dom.exploitability({"low": 1.0}) == pytest.approx(1.0)
    assert dom.exploitability({"low": 0.5, "high": 0.5}) == pytest.approx(0.5)


def test_symmetric_zero_sum_diagonal_is_zero():
    # Symmetric zero-sum ⇒ value 0 ⇒ mirrored pure play always ties. This zero
    # diagonal is precisely what makes a saturated mirror a REINFORCE fixed point.
    for game in (rock_paper_scissors(), dominance_game()):
        for a in game.actions:
            assert game.payoff[(a, a)] == 0.0


# --- convergence where theory guarantees it (dominance) ---------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dominance_selfplay_converges_to_nash(seed):
    """Tuning-insensitive positive check: the harness's group_advantages +
    TabularPolicy REINFORCE update drive a dominance-solvable game to its pure
    Nash across seeds — exploitability collapses toward 0."""
    res = matrix_selfplay(dominance_game(), num_steps=300, seed=seed)
    assert res.average["high"] > 0.9
    assert res.avg_exploitability < 0.05
    # The average is a proper distribution.
    assert res.average["low"] + res.average["high"] == pytest.approx(1.0)


# --- the cyclic-game stall, as a deterministic fixed point ------------------

def test_pure_mirror_is_a_reinforce_fixed_point():
    """The RPS stall, pinned deterministically (no sampling, no tuning).

    When a saturated policy mirrors its own frozen snapshot in a symmetric game,
    every group return is a tie, so ``group_advantages`` is all-zero and the
    REINFORCE update is a no-op — the loop cannot escape the pure strategy. This
    composes the three facts that make it a fixed point.
    """
    game = rock_paper_scissors()
    # (1) mirrored pure play ties → all returns equal (here 0).
    tied_returns = [game.payoff[("rock", "rock")]] * 8
    assert set(tied_returns) == {0.0}
    # (2) an all-equal group yields zero advantages.
    assert group_advantages(tied_returns) == [0.0] * 8
    # (3) a zero-advantage REINFORCE update leaves the logits untouched.
    policy = TabularPolicy(seed=0)
    before = dict(policy._row(game.prompt, list(game.actions)))
    policy.update(game.prompt, "rock", advantage=0.0, lr=0.5)
    after = policy.logits[game.prompt]
    assert after == before


def test_saturated_mirror_self_play_step_does_not_move():
    """End-to-end version of the fixed point: a policy saturated on one action,
    played against its own snapshot, does not budge after a self-play step."""
    game = rock_paper_scissors()
    policy = TabularPolicy(seed=0)
    # Saturate on 'rock' hard enough that softmax sampling is deterministic.
    policy.logits[game.prompt] = {"rock": 200.0, "paper": 0.0, "scissors": 0.0}
    opponent = policy.snapshot()

    moves = [_action_from_text(c.text) for c in policy.sample(game.prompt, 16, 1.0)]
    opp = [_action_from_text(c.text) for c in opponent.sample(game.prompt, 16, 1.0)]
    assert moves == ["rock"] * 16 and opp == ["rock"] * 16
    returns = [game.payoff[(moves[i], opp[i])] for i in range(16)]
    advs = group_advantages(returns)
    assert advs == [0.0] * 16
    for m, a in zip(moves, advs):
        policy.update(game.prompt, m, a, lr=0.5)
    # Still a pure 'rock' policy: maximally exploitable, unchanged.
    probs = policy.action_probs(game.prompt, temperature=1.0)
    assert probs["rock"] == pytest.approx(1.0)
    assert game.exploitability(probs) == pytest.approx(1.0)


# --- shape / prompt-bridge sanity -------------------------------------------

def test_prompt_exposes_legal_actions_and_policy_stays_legal():
    game = rock_paper_scissors()
    assert "Legal actions: rock, paper, scissors" in game.prompt
    policy = TabularPolicy(seed=0)
    sampled = {_action_from_text(c.text) for c in policy.sample(game.prompt, 30, 1.0)}
    assert sampled <= set(game.actions)


def test_matrix_selfplay_result_is_wellformed():
    res = matrix_selfplay(rock_paper_scissors(), num_steps=20, seed=0)
    assert res.game == "rock-paper-scissors"
    assert len(res.step_returns) == 20
    assert sum(res.average.values()) == pytest.approx(1.0)
    assert res.avg_exploitability >= 0.0
    assert res.last_exploitability >= 0.0


def test_custom_symmetric_game_and_run_demo():
    # A user-defined symmetric game plugs in unchanged.
    g = SymmetricGame("coin", ("h", "t"),
                      {("h", "h"): 0.0, ("h", "t"): 1.0, ("t", "h"): -1.0, ("t", "t"): 0.0})
    assert g.exploitability({"h": 1.0}) == pytest.approx(0.0)
    # run_demo returns inspectable results for both built-in games.
    results = run_demo()
    assert [r.game for r in results] == ["dominance", "rock-paper-scissors"]
