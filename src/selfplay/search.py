"""The search, for many games of full chess at the same time.

It is the one from play/agent.py, made fast for a graphics card: in half precision, and with a
short list of moves.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mctx
import pgx

import selfplay.tree  # noqa: F401  (makes mctx faster)
from selfplay.memory import KEPT_MOVES

env = pgx.make("chess")
# Self-play asks the network far more often than training does. Half precision is good enough for
# that, and new GPUs are more than twice as fast with it. CPUs are not.
PRECISION = jnp.bfloat16 if jax.default_backend() == "gpu" else jnp.float32
# A position has about 35 legal moves, and never more than 218, but pgx has room for 4,672. The
# search copies its table of moves at every step, so it only gets the best ones.
MOST_MOVES = 128
# How far the search trusts what it found over the network's first instinct. This is the value that
# the paper behind it, on Gumbel MuZero, has for Go and chess. (There it is 1, for results from 0 to
# 1. Ours go from -1 to 1.) mctx's own default is the one for Atari games, and ten times weaker.
TRUST = functools.partial(
    mctx.qtransform_completed_by_mix_value, value_scale=0.5, rescale_values=False
)


class Found(NamedTuple):
    """What the search found in many positions."""

    move: jax.Array  # the one to play
    moves: jax.Array  # the ones it liked best
    liked: jax.Array  # and how much, together 1
    value: jax.Array  # the result it expects for the player to move


def predict(net, model, state):
    """Ask the network: a score for each of the best moves, which moves they are, and the result
    it expects, from -1 to 1. Illegal moves get the lowest score there is."""
    model, picture = jax.tree.map(lambda x: x.astype(PRECISION), (model, state.observation))
    (logits, value), _ = net.apply(*model, picture, is_training=False)
    logits = logits.astype(jnp.float32)
    logits = logits - logits.max(axis=-1, keepdims=True)  # as mctx does at the root
    logits = jnp.where(state.legal_action_mask, logits, jnp.finfo(logits.dtype).min)
    return *jax.lax.top_k(logits, MOST_MOVES), value.astype(jnp.float32)


def search(net, model, state, key, looks, noise):
    """Look ahead this many times. The noise makes it also try moves it doesn't believe in."""
    games = jnp.arange(len(state.current_player))

    def look_ahead(model, _, choice, position):
        """One step of the search: try a move, and ask the network about the position after it."""
        state, moves = position
        mover = state.current_player
        state = jax.vmap(env.step)(state, moves[games, choice])
        logits, moves, value = predict(net, model, state)
        judgement = mctx.RecurrentFnOutput(
            reward=state.rewards[games, mover],
            # The value is the next player's view, and what is good for them is bad for the mover,
            # hence -1. Nothing follows a finished game, hence 0.
            discount=jnp.where(state.terminated, 0.0, -1.0),
            prior_logits=logits,
            value=jnp.where(state.terminated, 0.0, value),
        )
        # The search keeps every position. Without the network's picture they are smaller.
        return judgement, (state.replace(observation=None), moves)

    logits, moves, value = predict(net, model, state)
    out = mctx.gumbel_muzero_policy(
        params=model,
        rng_key=key,
        root=mctx.RootFnOutput(
            prior_logits=logits, value=value, embedding=(state.replace(observation=None), moves)
        ),
        recurrent_fn=look_ahead,
        num_simulations=looks,
        invalid_actions=~jnp.take_along_axis(state.legal_action_mask, moves, axis=-1),
        qtransform=TRUST,
        gumbel_scale=noise,
    )
    liked, best = jax.lax.top_k(out.action_weights, KEPT_MOVES)
    return Found(
        move=moves[games, out.action],
        moves=jnp.take_along_axis(moves, best, axis=-1),
        liked=liked / liked.sum(axis=-1, keepdims=True),
        value=out.search_tree.summary().value,
    )
