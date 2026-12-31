"""Teaches a network full chess, by self-play only.

    python train_chess.py                                          # from zero
    python train_chess.py start_from=checkpoints/<run>/003080.ckpt # from a network of train.py
    python train_chess.py resume=checkpoints/<run>/000400.ckpt     # go on with a stopped run
    python train_chess.py deep=256 quick=32                        # any setting in Config

train.py also plays full chess, and got to about 1,800 with it. Then it stopped getting better. This one
does five things differently, and selfplay/ has the reasons: the search trusts its results more,
every game starts with other moves, the network only learns from deep searches and from games that
are over, and it sees each position several times, mixed with those of thousands of other games.

Ctrl+C stops after the iteration that is running, and saves everything.
"""

import os
import signal
import sys
import time

import jax
import numpy as np
from omegaconf import OmegaConf
from pydantic import BaseModel

import checkpoint
from network import build
from play.agent import Agent
from selfplay.games import QUICK_MOVES, make_selfplay, new_games
from selfplay.learning import make_learning
from selfplay.memory import Memory, Seen
from selfplay.search import env

STEPS = 8  # the learning is compiled for this many steps at a time
COLUMNS = ["iteration", "hours", "moves", "learned_from", "games_ended", "games_drawn", "policy_new",
           "value_new", "policy_loss", "value_loss", "moves_per_second", "seconds_learning"]


class Config(BaseModel, extra="forbid"):  # so that a misspelled setting is an error
    """Every setting. Checkpoints contain one of these, and only open while the class has this name."""

    seed: int = 0
    max_num_iters: int = 1_000_000
    start_from: str = ""  # a checkpoint whose network it starts with
    resume: str = ""  # the checkpoint of a stopped run to go on from
    # the network
    num_channels: int = 128
    num_layers: int = 6  # residual blocks
    resnet_v2: bool = True
    policy_by_square: bool = True
    # self-play
    games: int = 512  # at the same time
    rounds: int = 32  # in each iteration. A round is one deep move and four quick ones
    deep: int = 128  # looks ahead before a move that the network learns from
    quick: int = 16  # and before all others
    # learning
    room: int = 3_000_000  # positions in the memory. It takes about 1.1 KB for each
    start_with: int = 300_000  # positions that have to be there before the learning begins
    batch: int = 2048
    repeats: float = 4  # how often it learns from each position, on average
    learning_rate: float = 0.0005
    save_every: int = 50  # iterations


def first_model(config, net):
    """The network that a new run starts with."""
    if not config.start_from:
        example = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 2)).observation
        return net.init(jax.random.PRNGKey(config.seed), example, is_training=True)
    network = Agent.load(config.start_from)
    for name in ("num_channels", "num_layers", "resnet_v2", "policy_by_square"):
        has = network.settings.get(name, False)  # older ones do not have the last one
        if has != getattr(config, name):
            raise SystemExit(f"The network in {config.start_from} has {name}={has}.")
    return network.weights


def main(words):
    typed = OmegaConf.from_dotlist(words)
    stopped = checkpoint.load(typed.resume) if "resume" in typed else None
    config = Config(**checkpoint.settings(stopped, typed)) if stopped else Config(**typed)
    print(config)
    net = build(env.num_actions, vars(config))
    play = make_selfplay(net, config.rounds, config.deep, config.quick)
    start, learn, judge = make_learning(net, config.learning_rate)
    memory = Memory(config.room, config.games)
    if stopped:
        folder = os.path.dirname(config.resume)
        learner, rng_key = stopped["learner"], stopped["rng_key"]
        iteration, moves, hours = stopped["iteration"], stopped["moves"], stopped["hours"]
        if os.path.exists(os.path.join(folder, "memory.npz")):
            memory.open(os.path.join(folder, "memory"))
    else:
        learner, rng_key = start(first_model(config, net)), jax.random.PRNGKey(config.seed)
        folder = os.path.join("checkpoints", f"chess_{time.strftime('%Y%m%d%H%M%S')}")
        os.makedirs(folder)
        iteration, moves, hours = 0, 0, 0.0
    print(f"Saving this run in {folder}. JAX compiles first, so the start takes a while.")
    rng_key, sub_key = jax.random.split(rng_key)
    games = new_games(sub_key, config.games)
    random = np.random.default_rng([config.seed, iteration])
    log = checkpoint.open_log(os.path.join(folder, "timing.csv"), COLUMNS, iteration)
    asked = []  # to stop
    signal.signal(signal.SIGINT, lambda *_: asked.append(print("Stopping after this iteration.")))
    owed = 0.0  # learning steps, for the positions it already has

    def save():
        """The network and everything the loop knows, and the memory next to it."""
        path = os.path.join(folder, f"{iteration:06d}.ckpt")
        if not os.path.exists(path):
            learner_now, key = jax.device_get((learner, rng_key))
            checkpoint.save(path, {
                "config": config, "env_id": env.id, "model": learner_now.smooth, "learner": learner_now,
                "rng_key": key, "iteration": iteration, "moves": moves, "hours": hours,
            })
            memory.save(os.path.join(folder, "memory"))

    save()
    while iteration < config.max_num_iters and not asked:
        iteration += 1
        began, before = time.time(), memory.total
        rng_key, sub_key = jax.random.split(rng_key)
        games, *out = play(learner.smooth, games, sub_key)
        seen, over, result = jax.device_get(out)
        memory.add(Seen(*seen), over, result)
        moves += config.games * config.rounds * (1 + QUICK_MOVES)
        row = {"iteration": iteration, "moves": moves, "learned_from": memory.total,
               "games_ended": over.sum(), "games_drawn": (over & (result == 0)).sum()}

        learning, new, misses = time.time(), memory.total - before, ""
        if memory.size >= config.start_with:
            if new >= config.batch:  # measure on positions that the network has never seen
                policy, value = map(float, judge(learner.model, memory.newest(config.batch)))
                row |= {"policy_new": policy, "value_new": value}
                misses = f", misses {policy:.3f} of the search and {value:.3f} of the results"
            owed += new * config.repeats / config.batch
            losses = []
            while owed >= STEPS:
                learner, loss = learn(learner, memory.draw(random, (STEPS, config.batch)))
                losses.append(jax.device_get(loss))
                owed -= STEPS
            if losses:
                row["policy_loss"], row["value_loss"] = np.mean(losses, axis=(0, 2)).tolist()

        seconds = time.time() - began
        hours += seconds / 3600
        row |= {"hours": hours, "moves_per_second": config.games * config.rounds * (1 + QUICK_MOVES) / seconds,
                "seconds_learning": time.time() - learning}
        log.writerow(row)
        print(f"Iteration {iteration}, {hours:.2f} h: {row['games_ended']} games ended, "
              f"{memory.size:,} positions in the memory{misses}, "
              f"{row['moves_per_second']:,.0f} moves per second", flush=True)
        if iteration % config.save_every == 0:
            save()

    save()
    print(f"Saved after iteration {iteration}, with {memory.size:,} positions.")


if __name__ == "__main__":
    main(sys.argv[1:])
