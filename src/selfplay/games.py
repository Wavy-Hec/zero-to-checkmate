"""Plays many games of full chess at the same time, and writes down what the network can learn from.

Three things make the games worth more than playing on in the same way all the time:

    different openings    every game starts with a few random moves
    deep and quick moves  only every fifth move gets a deep search, and only those are learned
    no long endings       a game ends when both sides have been sure for a while who wins. Some are
                          still played to the end, so that the network learns how to win them
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from selfplay.memory import Seen, pack
from selfplay.search import env, search

RANDOM_MOVES = 6  # at most, at the start of a game
NOISY_MOVES = 30  # after this many, the search only tries what it believes in
QUICK_MOVES = 4  # after every deep one. Together that's odd, or only one side would move deeply
SURE, SURE_FOR = 0.95, 4  # a game is decided if the search expects this for so many moves in a row
TO_THE_END = 0.15  # the share of the games that are played until they are really over


class Games(NamedTuple):
    state: object  # pgx's: the board and the rules
    random_left: jax.Array  # how many random moves are still to come
    sure: jax.Array  # for how many moves in a row player 0 was sure to win. Below 0, it's player 1
    to_the_end: jax.Array  # whether this one goes on when it is decided


def new_games(key, number):
    state_key, random_key, end_key = jax.random.split(key, 3)
    return Games(
        state=jax.vmap(env.init)(jax.random.split(state_key, number)),
        random_left=jax.random.randint(random_key, (number,), 0, RANDOM_MOVES + 1),
        sure=jnp.zeros(number, jnp.int32),
        to_the_end=jax.random.bernoulli(end_key, TO_THE_END, (number,)),
    )


def play_move(net, model, games, key, looks):
    """One move in every game. Where a game ends, a new one starts.

    Returns the games, what was seen before the move, whether each game ended with it, and the
    result for player 0.
    """
    search_key, random_key, new_key = jax.random.split(key, 3)
    state, number = games.state, len(games.sure)
    mover = state.current_player
    noise = jnp.where(state._step_count < NOISY_MOVES, 1.0, 0.0)[:, None]
    found = search(net, model, state, search_key, looks, noise)
    board, counts = pack(state.observation)
    at_random = games.random_left > 0
    seen = Seen(board, counts, found.moves, found.liked, mover, ~at_random)

    legal = jnp.where(state.legal_action_mask, 0.0, -jnp.inf)  # the same chance for each of them
    any_move = jax.random.categorical(random_key, legal)
    after = jax.vmap(env.step)(state, jnp.where(at_random, any_move, found.move))

    expected = jnp.where(mover == 0, found.value, -found.value)  # the result for player 0
    winner = jnp.where(~at_random & (jnp.abs(expected) > SURE), jnp.sign(expected), 0).astype(int)
    sure = jnp.where(winner * games.sure > 0, games.sure, 0) + winner  # it starts again in doubt
    decided = (jnp.abs(sure) >= SURE_FOR) & ~games.to_the_end & ~after.terminated
    result = jnp.where(decided, jnp.sign(sure), after.rewards[:, 0])  # no reward before the end
    over = after.terminated | decided

    same = Games(after, jnp.maximum(games.random_left - 1, 0), sure, games.to_the_end)
    games = jax.tree.map(
        lambda new, old: jnp.where(over.reshape(-1, *[1] * (old.ndim - 1)), new, old),
        new_games(new_key, number),
        same,
    )
    return games, seen, over, result


def make_selfplay(net, rounds, deep, quick):
    """The function that plays on for some rounds. A round is one deep move and the quick ones
    after it. What it returns fits Memory.add."""

    @jax.jit
    def play(model, games, key):
        def quick_move(games, key):
            games, _, over, result = play_move(net, model, games, key, quick)
            return games, (over, result)

        def play_round(games, key):
            first_key, *others = jax.random.split(key, 1 + QUICK_MOVES)
            games, seen, over, result = play_move(net, model, games, first_key, deep)
            games, (overs, results) = jax.lax.scan(quick_move, games, jnp.stack(others))
            overs = jnp.concatenate([over[None], overs])
            return games, (seen, overs, jnp.concatenate([result[None], results]))

        # scan is a for loop that JAX can compile. It passes the games on and collects the rest
        games, out = jax.lax.scan(play_round, games, jax.random.split(key, rounds))
        return games, *out

    return play
