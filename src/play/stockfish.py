"""Stockfish as an opponent for match.py, held back to a rating of your choice.

It is one of the strongest chess programs there are, and it can play weaker on purpose. That gives
a network that only ever played itself a number that other players know.
"""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import jax
import jax.numpy as jnp
import numpy as np

from play.board import Board

SECONDS = 0.05  # to think about each move
ENGINES = max(1, (os.cpu_count() or 2) // 2)  # that many games at the same time


class Stockfish:
    """Can take the place of an Agent in a match."""

    def __init__(self, rating: int = 0, path: str | None = None, engines: int = ENGINES):
        path = path or shutil.which("stockfish")
        if path is None:
            raise SystemExit("Stockfish is not installed. On Ubuntu: sudo apt install stockfish")
        self.board = Board("chess")
        self.engines = [chess.engine.SimpleEngine.popen_uci(path) for _ in range(engines)]
        self.limits = self.engines[0].options["UCI_Elo"]  # newer versions go from 1320 to 3190
        self.hold_back_to(rating)

    def hold_back_to(self, rating: int):
        self.rating = min(max(rating, self.limits.min), self.limits.max)
        for engine in self.engines:
            engine.configure({"UCI_LimitStrength": True, "UCI_Elo": self.rating})
        self.games = {}  # each game as it was after Stockfish's last move

    def quit(self):
        """Without this, the program that uses it never ends."""
        for engine in self.engines:
            engine.quit()

    def _with_history(self, game: int, fen: str) -> chess.Board:
        """This position, with the moves before it if it goes on from the last one.

        Stockfish needs them: when a position comes up for the third time, the game is a draw.
        """
        board = self.games.get(game)
        if board is not None:
            pieces_and_turn = fen.split()[:2]
            if board.fen().split()[:2] == pieces_and_turn:
                return board
            for move in list(board.legal_moves):  # one of them was the opponent's answer
                board.push(move)
                if board.fen().split()[:2] == pieces_and_turn:
                    return board
                board.pop()
        return chess.Board(fen)

    def choose(self, states, simulations: int):
        """The move it plays in each position, as pgx numbers the moves.

        It searches in its own way, so it does not use the number of simulations.
        """
        states = jax.device_get(states)
        actions = np.zeros(len(states.terminated), dtype=np.int32)

        def answer(engine, games):
            for game in games:
                state = jax.tree.map(lambda x: x[game], states)
                board = self._with_history(game, self.board.rules.fen(state))
                move = engine.play(board, chess.engine.Limit(time=SECONDS)).move
                actions[game] = self.board.moves(state)[move.uci()]
                board.push(move)
                self.games[game] = board

        still_going = np.flatnonzero(~states.terminated)
        with ThreadPoolExecutor(len(self.engines)) as pool:
            work = [pool.submit(answer, engine, still_going[i :: len(self.engines)])
                    for i, engine in enumerate(self.engines)]
            for part in work:
                part.result()  # an error in it comes up here
        return jnp.asarray(actions)
