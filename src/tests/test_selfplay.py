"""The search and the many games of train_chess.py."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pgx.experimental.chess import from_fen

from network import build
from play.agent import Agent
from selfplay import games as selfplay
from selfplay import tree
from selfplay.games import SURE_FOR, Games, new_games, play_move
from selfplay.memory import KEPT_MOVES
from selfplay.search import Found, env, search

SMALL = {"num_channels": 8, "num_layers": 1, "resnet_v2": True, "policy_by_square": True}
KEY = jax.random.PRNGKey(0)


@pytest.fixture(scope="module")
def net():
    return build(env.num_actions, SMALL)


@pytest.fixture(scope="module")
def model(net):
    """It knows nothing yet."""
    example = jax.vmap(env.init)(KEY[None]).observation
    return net.init(KEY, example, is_training=True)


def one_game(fen, **parts):
    state = jax.tree.map(lambda x: x[None], from_fen(fen))
    usual = {"random_left": jnp.array([0]), "sure": jnp.array([0]), "to_the_end": jnp.array([True])}
    return Games(state=state, **{**usual, **parts})


def finding(uci_or_index, value):
    """A stand-in for the search, which always finds the same."""

    def found(net, model, state, key, looks, noise):
        number = len(state.current_player)
        moves = jnp.tile(jnp.arange(KEPT_MOVES), (number, 1))
        return Found(jnp.full(number, uci_or_index), moves, jnp.ones_like(moves) / KEPT_MOVES, jnp.full(number, value))

    return found


def test_the_search_finds_checkmate(net, model):
    """White's rook goes to the last rank, and the king behind his pawns cannot escape."""
    state = one_game("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1").state
    found = search(net, model, state, KEY, looks=64, noise=jnp.zeros((1, 1)))
    after = jax.vmap(env.step)(state, found.move)
    assert after.terminated[0] and after.rewards[0, state.current_player[0]] == 1
    assert found.moves.shape == found.liked.shape == (1, KEPT_MOVES)
    assert found.moves[0, 0] == found.move[0] and found.liked[0, 0] > 0.9
    assert found.liked.sum() == pytest.approx(1, abs=1e-3)


def test_it_is_the_search_of_the_player(net, model):
    """The one on the page is slower, but easier to follow. Both have to find the same."""
    player = Agent("chess", model, SMALL, "the same network")
    after_random_moves = new_games(KEY, 4).state
    for key in jax.random.split(KEY, 12):
        moves = jax.random.categorical(key, jnp.where(after_random_moves.legal_action_mask, 0.0, -jnp.inf))
        after_random_moves = jax.jit(jax.vmap(env.step))(after_random_moves, moves)
    fast = search(net, model, after_random_moves, KEY, looks=48, noise=jnp.zeros((4, 1)))
    slow = player._compiled_search(model, after_random_moves, 48)
    assert (fast.move == slow["action"]).all()
    settled = np.take_along_axis(np.asarray(slow["settled"]), np.asarray(fast.moves), axis=1)
    np.testing.assert_allclose(fast.liked, settled / settled.sum(axis=1, keepdims=True), atol=1e-4)


def test_the_faster_way_back_changes_nothing(net, model, monkeypatch):
    states = new_games(KEY, 3).state
    fast = search(net, model, states, KEY, looks=40, noise=1.0)
    monkeypatch.setattr("mctx._src.search.backward", tree.ORIGINAL)
    slow = search(net, model, states, KEY, looks=40, noise=1.0)
    for ours, theirs in zip(fast, slow, strict=True):
        np.testing.assert_allclose(ours, theirs, atol=1e-5)


def test_it_only_likes_legal_moves(net, model):
    states = new_games(KEY, 4).state
    found = search(net, model, states, KEY, looks=8, noise=jnp.ones((4, 1)))
    legal = np.take_along_axis(np.asarray(states.legal_action_mask), np.asarray(found.moves), axis=1)
    assert np.asarray(found.liked)[~legal].max() == 0  # there are 20 legal moves, and room for 32
    assert legal[:, :20].all() and found.liked.sum(axis=1) == pytest.approx(1, abs=1e-3)


def test_every_game_starts_differently():
    games = new_games(KEY, 4000)
    counts = np.bincount(np.asarray(games.random_left))
    assert len(counts) == selfplay.RANDOM_MOVES + 1
    assert counts.min() > 0.8 * 4000 / len(counts)  # every number of random moves is about as likely
    assert 0.1 < games.to_the_end.mean() < 0.2


def test_random_moves_are_random(net, model, monkeypatch):
    monkeypatch.setattr(selfplay, "search", finding(0, 0.0))
    games = new_games(KEY, 200)._replace(random_left=jnp.ones(200, jnp.int32))
    after, seen, over, _ = play_move(net, model, games, KEY, 1)
    assert not seen.known.any() and not over.any()
    assert (after.random_left == 0).all()
    different = {row.tobytes() for row in np.asarray(after.state._x.board)}
    assert len(different) == 20  # all of White's first moves


def test_checkmate_ends_a_game(net, model):
    games = one_game("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    after, seen, over, result = play_move(net, model, games, KEY, 64)
    white = int(games.state.current_player[0])
    assert over[0] and result[0] == (1 if white == 0 else -1)  # for player 0
    assert seen.known[0] and seen.player[0] == white
    assert after.state._step_count[0] == 0 and not after.state.terminated[0]  # a new game


@pytest.mark.parametrize("value", [0.99, -0.99])
def test_a_decided_game_ends_early(net, model, monkeypatch, value):
    start = one_game("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    move = int(jnp.argmax(start.state.legal_action_mask[0]))
    monkeypatch.setattr(selfplay, "search", finding(move, value))
    winner = int(np.sign(value)) * (1 if start.state.current_player[0] == 0 else -1)  # 1 is player 0
    nearly = start._replace(sure=jnp.array([winner * (SURE_FOR - 1)]), to_the_end=jnp.array([False]))
    _, _, over, result = play_move(net, model, nearly, KEY, 1)
    assert over[0] and result[0] == winner
    patient = nearly._replace(to_the_end=jnp.array([True]))
    early = nearly._replace(sure=jnp.array([0]))
    disagreed = nearly._replace(sure=-nearly.sure)  # the other side was just as sure that it wins
    for games, sure in ((patient, winner * SURE_FOR), (early, winner), (disagreed, winner)):
        after, _, over, _ = play_move(net, model, games, KEY, 1)
        assert not over[0] and after.sure[0] == sure


def test_doubt_starts_the_count_again(net, model, monkeypatch):
    start = one_game("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", sure=jnp.array([SURE_FOR - 1]))
    monkeypatch.setattr(selfplay, "search", finding(int(jnp.argmax(start.state.legal_action_mask[0])), 0.5))
    after, _, over, _ = play_move(net, model, start._replace(to_the_end=jnp.array([False])), KEY, 1)
    assert not over[0] and after.sure[0] == 0


def test_a_long_stretch_of_games(net, model, monkeypatch):
    """Three rounds of one deep and some quick moves. The shapes are what the memory expects."""
    looks = []
    monkeypatch.setattr(selfplay, "search", lambda *args: looks.append(args[4]) or search(*args))
    play = selfplay.make_selfplay(net, rounds=3, deep=4, quick=2)
    games, seen, over, result = play(model, new_games(KEY, 2), KEY)
    assert looks[0] == 4 and set(looks) == {4, 2}
    assert seen.board.shape == (3, 2, 936) and seen.player.shape == (3, 2)
    assert over.shape == result.shape == (3, 1 + selfplay.QUICK_MOVES, 2)
    assert (games.state._step_count == 3 * (1 + selfplay.QUICK_MOVES)).all()
