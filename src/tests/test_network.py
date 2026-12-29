"""Do the scores that the network gives each square end up at the right moves?"""

import jax
import numpy as np

from network import by_square
from play.board import Board

WAYS = 73  # to move from one square


def test_a_move_gets_its_score_from_the_square_it_starts_on():
    """In every position of a few random games, mark the squares with a piece of the player to
    move. Then every legal move must start on a marked square."""
    board = Board("chess")
    chance = np.random.default_rng(0)
    for game in range(3):
        state = board.start()
        for _ in range(40):
            legal = np.flatnonzero(state.legal_action_mask)
            mine = np.asarray(state.observation)[..., :6].any(axis=-1)  # my six kinds of pieces
            marked = by_square(np.repeat(mine[None, ..., None], WAYS, axis=-1))[0]
            assert marked[legal].all()
            state = board.step(state, int(chance.choice(legal)))
            if state.terminated:
                break


def test_the_ways_to_move_stay_in_order():
    planes = np.broadcast_to(np.arange(WAYS), (2, 8, 8, WAYS))
    assert (by_square(planes) == np.tile(np.arange(WAYS), 64)).all()


def test_it_works_on_the_gpu_too():
    planes = np.random.default_rng(0).random((2, 8, 8, WAYS))
    assert np.allclose(jax.jit(by_square)(planes), by_square(planes))
