# tests/rl/test_selfplay_cli.py
import pytest
from pokereval.cli import main, _resolve_iterations
from pokereval.rl.config import get_preset


def test_resolve_iterations_prefers_cli_then_preset():
    smoke = get_preset("smoke")
    # No --iterations given → fall back to the (now-fast) preset default, so
    # `rl-selfplay --preset smoke` is quick without having to pass a flag.
    assert _resolve_iterations(None, smoke) == smoke.iterations
    # An explicit CLI value always wins, including an explicit 0 (distinct from
    # "not given"); only None means "use the preset".
    assert _resolve_iterations(500, smoke) == 500
    assert _resolve_iterations(0, smoke) == 0


@pytest.mark.openspiel
def test_rl_selfplay_offline_smoke_returns_zero(capsys):
    rc = main(["rl-selfplay", "--variant", "leduc", "--preset", "smoke",
               "--iterations", "50"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "step_returns" in out


@pytest.mark.openspiel
def test_rl_selfplay_tabular_offline_returns_zero(capsys):
    rc = main(["rl-selfplay", "--variant", "leduc", "--preset", "smoke",
               "--tabular", "--iterations", "50"])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"mode": "tabular"' in out
    assert "step_returns" in out
