"""Does self-play hand the right games and results to the network?"""

import importlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pgx._src.games.chess import MAX_TERMINATION_STEPS

from play.agent import Agent

GAMES, MOVES = 4, 6


@pytest.fixture(scope="module")
def train():
    """The trainer with tiny settings. It reads them from the command line when it is imported."""
    settings = ["env_id=chess", "num_channels=16", "num_layers=1", "num_simulations=4",
                f"selfplay_batch_size={GAMES}", f"max_num_steps={MOVES}", "training_batch_size=4"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", ["train.py", *settings])
        return importlib.import_module("train")


@pytest.fixture(scope="module")
def beginner(train):
    """A network with random weights, with a first axis for the devices like in train.py."""
    example = jax.vmap(train.env.init)(jax.random.split(jax.random.PRNGKey(0), 2)).observation
    model = train.forward.init(jax.random.PRNGKey(0), example, is_training=True)
    return jax.tree.map(lambda x: x[None], model)


def keys(seed):
    return jax.random.split(jax.random.PRNGKey(seed), 1)


def test_the_result_goes_back_to_every_move(train):
    """Two games. In the first, the player of move 2 wins, and another game begins after that."""
    reward, terminated = np.zeros((1, MOVES, 2)), np.zeros((1, MOVES, 2), dtype=bool)
    reward[0, 2, 0], terminated[0, 2, 0] = 1, True
    # In both, a game is still going at the end. The next player expects 0.5 and -0.25.
    results = train.how_it_ended(reward, terminated, np.array([[0.5, -0.25]]))
    assert results[0, :, 0].tolist() == [1, -1, 1, -0.5, 0.5, -0.5]
    assert results[0, :, 1].tolist() == [-0.25, 0.25, -0.25, 0.25, -0.25, 0.25]


def test_a_draw_counts_as_nothing(train):
    reward, terminated = np.zeros((1, MOVES, 1)), np.zeros((1, MOVES, 1), dtype=bool)
    terminated[0, -1, 0] = True
    assert not train.how_it_ended(reward, terminated, np.array([[0.9]])).any()


def test_games_go_on_in_the_next_iteration(train, beginner):
    games = train.new_games(keys(0))
    for played in (MOVES, 2 * MOVES):
        games, guess, (_, _, _, terminated) = train.selfplay(beginner, games, keys(played))
        assert not terminated.any()  # nobody loses this fast
        assert (games._step_count == played).all()
        assert guess.shape == (1, GAMES) and (jnp.abs(guess) <= 1).all()


def test_a_new_game_is_not_marked_as_over(train, beginner):
    """pgx leaves it marked. The search could not look ahead then, because in a game that is over
    no move changes anything, so nobody would ever think about the first move."""
    games = train.new_games(keys(0))
    left = MAX_TERMINATION_STEPS - MOVES
    almost_over = games._x._replace(step_count=jnp.full_like(games._x.step_count, left))
    games, _, (_, _, _, terminated) = train.selfplay(
        beginner, games.replace(_x=almost_over), keys(1))
    assert terminated[0, -1].all() and not terminated[0, :-1].any()

    games = jax.tree.map(lambda x: x[0], games)
    after = jax.vmap(train.env.step)(games, games.legal_action_mask.argmax(axis=-1))
    assert (after._step_count == 1).all()


def test_the_short_list_of_moves_changes_nothing(train, beginner):
    """The page searches with room for all 4,672 moves. The trainer must choose the same ones."""
    model = jax.tree.map(lambda x: x[0], beginner)
    agent = Agent("chess", model, train.config.model_dump(), "the same network")
    state = jax.tree.map(lambda x: x[0], train.new_games(keys(0)))
    for _ in range(12):
        move, liked = train.search(model, state, jax.random.PRNGKey(0), gumbel_scale=0.0)
        page = agent._compiled_search(model, state, train.config.num_simulations)
        assert (move == page["action"]).all()
        assert np.allclose(liked, page["settled"], atol=1e-5)
        assert (liked[~state.legal_action_mask] == 0).all()
        # different moves in every game, so that they are not all the same
        chance = jax.random.split(jax.random.PRNGKey(int(state._step_count[0])), GAMES)
        move = jax.vmap(lambda key, mask: jax.random.categorical(
            key, jnp.where(mask, 0.0, -jnp.inf)))(chance, state.legal_action_mask)
        state = jax.vmap(train.env.step)(state, move)


def test_half_precision_is_good_enough(train, beginner, monkeypatch):
    monkeypatch.setattr(train, "PRECISION", jnp.bfloat16)
    model = jax.tree.map(lambda x: x[0], beginner)
    state = jax.tree.map(lambda x: x[0], train.new_games(keys(0)))
    (logits, value), _ = train.forward.apply(*model, state.observation, is_training=False)
    fast_logits, fast_value = train.predict(model, state)
    assert fast_logits.dtype == fast_value.dtype == jnp.float32
    assert np.allclose(fast_logits, logits, atol=0.1) and np.allclose(fast_value, value, atol=0.03)
