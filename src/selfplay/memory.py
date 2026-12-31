"""Remembers positions from self-play until the network has learned from them.

A position is only worth learning from when it is known who won. So the positions of a game wait
until it is over. After that, each one stays for a while and can be drawn several times, mixed
with positions from thousands of other games.
"""

import os
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

KEPT_MOVES = 32  # the moves that the search liked best. A position has about 35 legal ones
# The network sees a position as 119 pictures of 8x8. Two of them hold a number, the same one on
# every square: how many moves were played, and how many since the last capture or pawn move. In
# all others a square is 0 or 1, so eight squares fit into one byte.
NUMBERS = np.array([113, 118])
YES_OR_NO = np.setdiff1d(np.arange(119), NUMBERS)


def pack(observation):
    """Make positions 32 times smaller: 936 bytes and two numbers for each."""
    bits = observation[..., YES_OR_NO].reshape(len(observation), -1) > 0
    return jnp.packbits(bits, axis=-1), observation[:, 0, 0, NUMBERS]


def unpack(board, counts):
    """What the network sees, from what pack made of it."""
    bits = jnp.unpackbits(board, axis=-1).reshape(len(board), 8, 8, len(YES_OR_NO))
    observation = jnp.zeros((len(board), 8, 8, 119)).at[..., YES_OR_NO].set(bits)
    return observation.at[..., NUMBERS].set(counts[:, None, None])


class Seen(NamedTuple):
    """Positions, and what the search found in them."""

    board: np.ndarray
    counts: np.ndarray
    moves: np.ndarray  # the moves that the search liked best
    liked: np.ndarray  # and how much, together 1
    player: np.ndarray  # whose move it was, 0 or 1
    known: np.ndarray  # whether to learn from it. Not if the game was still in its random moves


class Batch(NamedTuple):
    """Positions to learn from."""

    board: np.ndarray
    counts: np.ndarray
    moves: np.ndarray
    liked: np.ndarray
    result: np.ndarray  # 1, 0 or -1, for the player to move


class Memory:
    def __init__(self, room, games):
        self.board = np.zeros((room, 936), np.uint8)
        self.counts = np.zeros((room, 2), np.float32)
        self.moves = np.zeros((room, KEPT_MOVES), np.uint16)
        self.liked = np.zeros((room, KEPT_MOVES), np.float16)
        self.result = np.zeros(room, np.int8)
        self.size = 0  # how many positions are in it
        self.next = 0  # where the next one goes. When it is full, that is the oldest one's place
        self.total = 0  # how many it ever took in
        self.waiting = [[] for _ in range(games)]  # for every game, its positions so far

    def add(self, seen, over, result):
        """Take in what self-play saw, and every game that ended.

        seen has one position for every round and game. over and result have one entry for every
        round, move and game: whether the game ended with this move, and how for player 0. The
        position of a round is the one before its first move.
        """
        rounds, moves, games = over.shape
        for game in range(games):
            begin = 0
            for end in np.flatnonzero(over[:, :, game]):  # counted in moves
                last = end // moves + 1
                self.waiting[game].append(self._of(seen, slice(begin, last), game))
                self._keep(self.waiting[game], result[end // moves, end % moves, game])
                self.waiting[game], begin = [], last
            self.waiting[game].append(self._of(seen, slice(begin, rounds), game))

    def _of(self, seen, rounds, game):
        """The positions of one game that can be learned from."""
        known = seen.known[rounds, game]
        return Seen(*(part[rounds, game][known] for part in seen))

    def _keep(self, chunks, result):
        for chunk in chunks:
            places = (self.next + np.arange(len(chunk.player))) % len(self.result)
            for name in ("board", "counts", "moves", "liked"):
                getattr(self, name)[places] = getattr(chunk, name)
            self.result[places] = np.where(chunk.player == 0, result, -result)
            self.next = (self.next + len(places)) % len(self.result)
            self.size = min(self.size + len(places), len(self.result))
            self.total += len(places)

    def draw(self, random, shape):
        """Any positions. The shape is how many, or for example (steps, how many in each)."""
        return self._at(random.integers(self.size, size=shape))

    def newest(self, number):
        return self._at((self.next - 1 - np.arange(min(number, self.size))) % len(self.result))

    def _at(self, places):
        return Batch(*(getattr(self, name)[places] for name in Batch._fields))

    def save(self, path):
        """From the oldest position to the newest. Games that are still going are left out."""
        order = (self.next - self.size + np.arange(self.size)) % len(self.result)
        parts = {name: getattr(self, name)[order] for name in Batch._fields}
        with open(f"{path}.part", "wb") as file:
            np.savez(file, total=self.total, **parts)
            file.flush()
            os.fsync(file.fileno())  # wait until it is really on the disk, in case the power goes
        os.replace(f"{path}.part", f"{path}.npz")  # so a crash cannot leave half of one

    def open(self, path):
        """If there is less room than before, the oldest ones are left out."""
        with np.load(f"{path}.npz") as saved:
            self.size, self.total = min(len(saved["result"]), len(self.result)), int(saved["total"])
            self.next = self.size % len(self.result)
            for name in Batch._fields:
                getattr(self, name)[: self.size] = saved[name][-self.size :]
