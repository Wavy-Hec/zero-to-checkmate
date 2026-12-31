"""How the network of train_chess.py learns."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from network import build
from selfplay.learning import make_learning
from selfplay.memory import KEPT_MOVES, Batch, pack
from selfplay.search import env

SMALL = {"num_channels": 8, "num_layers": 1, "resnet_v2": True, "policy_by_square": True}


@pytest.fixture(scope="module")
def net():
    return build(env.num_actions, SMALL)


@pytest.fixture(scope="module")
def batch():
    """Eight positions, each with one move that the search liked, and a result."""
    states = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 8))
    for key in jax.random.split(jax.random.PRNGKey(1), 6):
        moves = jax.random.categorical(key, jnp.where(states.legal_action_mask, 0.0, -jnp.inf))
        states = jax.jit(jax.vmap(env.step))(states, moves)
    moves = np.zeros((8, KEPT_MOVES), np.uint16)
    moves[:, 1:] = np.arange(1, KEPT_MOVES)  # the rest of them it didn't like
    moves[:, 0] = np.argmax(np.asarray(states.legal_action_mask), axis=1)
    liked = np.zeros((8, KEPT_MOVES), np.float16)
    liked[:, 0] = 1
    board, counts = jax.device_get(pack(states.observation))
    return Batch(board, counts, moves, liked, np.array([1, -1, 0, 1, -1, 0, 1, -1], np.int8))


@pytest.fixture(scope="module")
def learning(net):
    example = jax.vmap(env.init)(jax.random.PRNGKey(0)[None]).observation
    model = net.init(jax.random.PRNGKey(0), example, is_training=True)
    return make_learning(net, 0.01), model


def often(batch, times):
    return Batch(*(np.stack([part] * times) for part in batch))


def test_it_learns_a_handful_of_positions(learning, batch):
    (start, learn, judge), model = learning
    learner, losses = learn(start(model), often(batch, 60))
    policy, value = losses
    assert policy.shape == value.shape == (60,)
    assert policy[-1] < 0.1 * policy[0] and value[-1] < 0.1 * value[0]


def test_the_smooth_model_is_an_average(learning, batch):
    (start, learn, _), model = learning
    learner, _ = learn(start(model), often(batch, 1))
    kept = 2 / 11  # in the first step. The share grows with every step, up to 0.999
    for before, now, smooth in zip(*map(jax.tree.leaves, (model, learner.model, learner.smooth)), strict=True):
        if jnp.issubdtype(now.dtype, jnp.floating):
            expected = kept * before + (1 - kept) * now
            np.testing.assert_allclose(smooth, expected, rtol=1e-4, atol=1e-7)
        else:
            assert smooth == now  # batch norm counts its steps


def test_the_smooth_model_soon_forgets_where_it_started(learning, batch):
    """From zero, it starts with random weights. If it kept them for long, it would play badly for hours."""
    (start, learn, judge), model = learning
    learner, _ = learn(start(model), often(batch, 60))
    assert judge(learner.smooth, batch)[0] < 0.3 * judge(model, batch)[0]


def test_the_perfect_answer_misses_nothing(net, learning, batch):
    """The policy loss is what the network misses, without the part that comes from an undecided search."""
    (start, _, judge), model = learning
    logits, _ = net.apply(*model, jnp.zeros((8, 8, 8, 119)), is_training=False)[0]
    even = batch._replace(liked=np.full((8, KEPT_MOVES), 1 / KEPT_MOVES, np.float16))
    even = even._replace(moves=np.tile(np.arange(KEPT_MOVES, dtype=np.uint16), (8, 1)))
    policy, _ = judge(model, even)
    assert 0 < policy < np.log(env.num_actions)  # an even choice between 32 moves costs log(32) more otherwise
