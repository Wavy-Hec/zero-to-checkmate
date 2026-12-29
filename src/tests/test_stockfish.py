"""Does Stockfish get the right positions, and do its moves reach pgx? A stand-in plays its part."""

from types import SimpleNamespace

import chess
import jax
import numpy as np
import pytest

import match
from play.agent import Agent
from play.stockfish import Stockfish


class StandIn:
    """Answers like the engine does: always the last legal move. It remembers what it was shown."""

    options = {"UCI_Elo": SimpleNamespace(min=1320, max=3190)}

    def __init__(self):
        self.shown, self.settings, self.running = [], {}, True

    def quit(self):
        self.running = False

    def configure(self, settings):
        self.settings.update(settings)

    def play(self, board, limit):
        self.shown.append(board.copy())
        return SimpleNamespace(move=list(board.legal_moves)[-1])


@pytest.fixture(autouse=True)
def engine(monkeypatch):
    monkeypatch.setattr("chess.engine.SimpleEngine.popen_uci", lambda path: StandIn())


@pytest.fixture
def stockfish():
    return Stockfish(path="stockfish", engines=1)


@pytest.mark.parametrize("asked, held_back_to", [
    (1500, 1500), (0, 1320), (800, 1320), (5000, 3190),
])
def test_it_is_held_back(asked, held_back_to):
    for engine in Stockfish(asked, path="stockfish", engines=2).engines:
        assert engine.settings == {"UCI_LimitStrength": True, "UCI_Elo": held_back_to}


def test_its_moves_are_played_for_both_colors(stockfish):
    """Follow one game with python-chess. If a move got mixed up, the positions would differ."""
    env = stockfish.board.env
    states = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 1))
    referee = chess.Board()
    for _ in range(30):
        referee.push(list(referee.legal_moves)[-1])
        states = jax.vmap(env.step)(states, stockfish.choose(states, simulations=0))
        now = jax.tree.map(lambda x: x[0], states)
        assert stockfish.board.rules.fen(now).split()[:2] == referee.fen().split()[:2]


def test_it_knows_the_moves_before(stockfish):
    """Without them it could repeat a position until the game is a draw, and never notice."""
    env, board = stockfish.board.env, stockfish.board
    state = board.start()
    for move in ("g1f3", None, "f3g1", None, "g1f3", None):  # None is Stockfish's turn
        batch = jax.tree.map(lambda x: x[None], state)
        action = board.moves(state)[move] if move else stockfish.choose(batch, simulations=0)[0]
        state = env.step(state, action)
    assert [len(shown.move_stack) for shown in stockfish.engines[0].shown] == [0, 2, 4]


def test_a_new_game_does_not_go_on_from_the_old_one(stockfish):
    env = stockfish.board.env
    states = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 1))
    after = jax.vmap(env.step)(states, stockfish.choose(states, simulations=0))
    stockfish.choose(jax.vmap(env.step)(after, stockfish.choose(after, simulations=0)), 0)
    stockfish.choose(states, simulations=0)
    assert [len(shown.move_stack) for shown in stockfish.engines[0].shown] == [0, 1, 2, 0]


def test_it_is_not_asked_about_finished_games(stockfish):
    env = stockfish.board.env
    states = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 3))
    states = states.replace(terminated=np.array([True, False, True]))
    stockfish.choose(states, simulations=0)
    assert len(stockfish.engines[0].shown) == 1


def test_several_engines_share_the_games(stockfish):
    """Every game gets the same answer as from one engine, and no engine gets them all."""
    env = stockfish.board.env
    states = match.random_openings(env, jax.jit(jax.vmap(env.step)), 5)
    team = Stockfish(path="stockfish", engines=2)
    assert (team.choose(states, 0) == stockfish.choose(states, 0)).all()
    assert [len(engine.shown) for engine in team.engines] == [3, 2]


def test_a_match_against_it(stockfish):
    beginner = Agent.untrained("chess")
    with_white, with_black = match.play_match(beginner, stockfish, openings=1, simulations=0)
    assert set(with_white) | set(with_black) <= {0, 0.5, 1}


def test_it_quits_after_an_error(monkeypatch):
    """Otherwise the program would hang."""
    playing = []
    monkeypatch.setattr(match, "load", lambda name: playing.append(
        Stockfish(path="stockfish") if name == "stockfish" else Agent.untrained("gardner_chess")
    ) or playing[-1])
    monkeypatch.setattr("sys.argv", ["match.py", "small.ckpt", "stockfish"])
    with pytest.raises(SystemExit, match="full chess"):
        match.main()
    assert not any(engine.running for engine in playing[1].engines)


@pytest.mark.parametrize("share, difference", [(0.5, 0), (0.75, 191), (0.1, -382)])
def test_rating_difference(share, difference):
    assert match.rating_difference(share) == pytest.approx(difference, abs=1)


def test_a_clean_sweep_has_no_rating_difference():
    assert match.rating_difference(1) is None and match.rating_difference(0) is None
