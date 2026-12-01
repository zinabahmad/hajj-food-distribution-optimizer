"""End-to-end: the command-line runner prints results and writes the tree figure."""

from hajj_optimizer.__main__ import main


def test_cli_runs_and_saves_figure(tmp_path, capsys):
    assert main(["--out", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert "optimal cost: 4,340.00 SAR" in output
    assert "4,520.00 SAR (+4.15%)" in output
    assert "4,742.00 SAR (+9.26%)" in output
    assert (tmp_path / "bb_tree_truckload.png").stat().st_size > 10_000
