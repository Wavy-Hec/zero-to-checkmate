"""The memory of train_chess.py."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from selfplay.memory import KEPT_MOVES, Memory, Seen, pack, unpack
from selfplay.search import env


def seen(players, known=None):
    """What was seen in every round (first axis) of every game (second axis). The board says which one it was."""
    players = np.array(players)
    rounds, games = players.shape
    board = np.zeros((rounds, games, 936), np.uint8)
    board[..., 0] = np.arange(rounds)[:, None]
    board[..., 1] = np.arange(games)
    return Seen(
        board=board,
        counts=np.zeros((rounds, games, 2), np.float32),
        moves=np.zeros((rounds, games, KEPT_MOVES), np.uint16),
        liked=np.full((rounds, games, KEPT_MOVES), 1 / KEPT_MOVES, np.float16),
        player=players,
        known=np.ones(players.shape, bool) if known is None else np.array(known),
    )


def held(memory):
    """Every position in the memory: its round, its game, and its result."""
    return [(int(b[0]), int(b[1]), float(r)) for b, r in zip(memory.board[: memory.size], memory.result, strict=False)]


def test_positions_wait_until_their_game_is_over():
    memory = Memory(room=10, games=2)
    over = np.zeros((2, 3, 2), bool)  # two rounds of three moves, in two games
    result = np.zeros((2, 3, 2), np.float32)
    over[1, 2, 1], result[1, 2, 1] = True, 1  # player 0 wins the second game with the last move
    memory.add(seen([[0, 0], [1, 1]]), over, result)
    assert held(memory) == [(0, 1, 1), (1, 1, -1)]  # and player 1 lost it
    over[:], result[:] = False, 0
    over[0, 0, 0], result[0, 0, 0] = True, -1  # the first game ends with the next move
    memory.add(seen([[0, 0], [0, 0]]), over, result)
    assert held(memory)[2:] == [(0, 0, -1), (1, 0, 1), (0, 0, -1)]


def test_a_game_can_end_twice_in_one_go():
    memory = Memory(room=10, games=1)
    over = np.array([[True, False], [False, True]])[:, :, None]
    result = np.array([[1, 0], [0, -1]], np.float32)[:, :, None]
    memory.add(seen([[0], [0]]), over, result)
    assert held(memory) == [(0, 0, 1), (1, 0, -1)]


def test_random_moves_are_not_learned():
    memory = Memory(room=10, games=1)
    over, result = np.array([[False], [True]])[:, :, None], np.zeros((2, 1, 1), np.float32)
    memory.add(seen([[0], [1]], known=[[False], [True]]), over, result)
    assert held(memory) == [(1, 0, 0)]


def test_the_oldest_positions_make_room():
    memory = Memory(room=3, games=1)
    over, result = np.zeros((4, 1, 1), bool), np.zeros((4, 1, 1), np.float32)
    over[3] = True
    memory.add(seen([[0], [1], [0], [1]]), over, result)
    memory.add(seen([[0], [1], [0], [1]]), over, result)
    assert memory.size == 3 and sorted(position[0] for position in held(memory)) == [1, 2, 3]
    assert memory.total == 8
    assert memory.newest(2).board[:, 0].tolist() == [3, 2]


def test_it_can_be_saved(tmp_path):
    memory = Memory(room=5, games=1)
    over, result = np.zeros((2, 1, 1), bool), np.zeros((2, 1, 1), np.float32)
    over[0], result[0] = True, 1
    memory.add(seen([[0], [1]]), over, result)  # one game is over, and the next one is not
    memory.save(tmp_path / "memory")
    again = Memory(room=5, games=1)
    again.open(tmp_path / "memory")
    assert held(again) == held(memory) == [(0, 0, 1)]
    batch = again.draw(np.random.default_rng(0), 4)
    assert batch.board.shape == (4, 936) and (batch.result == 1).all()


@pytest.mark.parametrize(("room", "kept"), [(8, [2, 3, 0, 1, 2, 3]), (4, [0, 1, 2, 3]), (3, [1, 2, 3])])
def test_the_next_night_can_have_more_or_less_room(tmp_path, room, kept):
    """The positions keep their order, so that the oldest ones still make room first."""
    over, result = np.zeros((4, 1, 1), bool), np.zeros((4, 1, 1), np.float32)
    over[3] = True
    memory = Memory(room=6, games=1)
    for _ in range(2):
        memory.add(seen([[0], [1], [0], [1]]), over, result)
    memory.save(tmp_path / "memory")
    again = Memory(room=room, games=1)
    again.open(tmp_path / "memory")
    assert again.newest(room).board[:, 0].tolist() == kept[::-1]
    again.add(seen([[0], [1], [0], [1]]), over, result)
    assert again.newest(4).board[:, 0].tolist() == [3, 2, 1, 0][:room] and again.total == 12
    assert again.size == min(room, len(kept) + 4)


@pytest.fixture(scope="module")
def positions():
    """Different positions, some moves into the game."""
    states = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 6))
    for key in jax.random.split(jax.random.PRNGKey(1), 9):
        moves = jax.random.categorical(key, jnp.where(states.legal_action_mask, 0.0, -jnp.inf))
        states = jax.jit(jax.vmap(env.step))(states, moves)
    return states


def test_a_board_comes_back_unchanged(positions):
    board, counts = pack(positions.observation)
    assert board.shape == (6, 936) and board.dtype == jnp.uint8
    np.testing.assert_array_equal(unpack(board, counts), positions.observation)
