"""train_chess.py as a whole, with a tiny network."""

import csv

import pytest

import train_chess
from play.agent import Agent

TINY = ("num_channels=8 num_layers=1 games=2 rounds=2 deep=2 quick=1 room=50 start_with=1 batch=4 repeats=200 "
        "save_every=1").split()


@pytest.mark.parametrize("words", [[], ["resume"]])
def test_a_run_can_be_stopped_and_go_on(tmp_path, monkeypatch, words):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("selfplay.games.SURE", 0.0)  # every game is decided after a few moves
    monkeypatch.setattr("selfplay.games.RANDOM_MOVES", 0)
    saved, save = [], train_chess.Memory.save
    monkeypatch.setattr(train_chess.Memory, "save", lambda self, path: saved.append(path) or save(self, path))
    train_chess.main([*TINY, "max_num_iters=2"])
    assert len(saved) >= 2  # with every checkpoint, in case the computer freezes later
    run = next(tmp_path.glob("checkpoints/chess_*"))
    if words:
        train_chess.main([f"resume={run / '000002.ckpt'}", "max_num_iters=3"])
    done = 2 + len(words)
    names = sorted(path.name for path in run.iterdir())
    assert names == [*(f"{i:06d}.ckpt" for i in range(done + 1)), "memory.npz", "timing.csv"]
    rows = list(csv.DictReader(open(run / "timing.csv")))
    assert [int(row["iteration"]) for row in rows] == list(range(1, done + 1))
    assert int(rows[-1]["moves"]) == done * 2 * 2 * 5
    assert int(rows[-1]["learned_from"]) >= int(rows[0]["learned_from"])
    assert float(rows[-1]["policy_loss"]) > 0
    player = Agent.load(str(run / f"{done:06d}.ckpt"))
    assert player.board.size == 8 and player.name.endswith(str(done))


def test_the_network_to_start_from_has_to_fit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_chess.main([*TINY, "max_num_iters=0"])
    network = next(tmp_path.glob("checkpoints/chess_*/000000.ckpt"))
    with pytest.raises(SystemExit, match="num_layers=1"):
        train_chess.main([*TINY, f"start_from={network}", "num_layers=2"])


def test_a_misspelled_setting_is_refused():
    with pytest.raises(ValueError, match="gamse"):
        train_chess.main(["gamse=3"])
