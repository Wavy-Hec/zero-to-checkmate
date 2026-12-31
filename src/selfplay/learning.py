"""Teaches the network: to like the moves that the search liked, and to expect the results that
came.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from selfplay.memory import unpack
from selfplay.search import env

# Every step changes the network a bit too much, in the direction of the positions it has just
# seen. The average over the last thousand steps is calmer, and plays better.
SMOOTHNESS = 0.999


class Learner(NamedTuple):
    model: tuple  # the network that learns: its weights, and batch norm's running averages
    optimizer: tuple  # what Adam remembers
    smooth: tuple  # the average of the model over the last steps. This one plays


def make_learning(net, learning_rate):
    """Three functions: start makes a Learner, learn teaches it, and judge only measures."""
    adam = optax.adam(learning_rate)

    def losses(params, averages, batch, is_training):
        """How far the network is from what the search liked, and from how the games ended."""
        picture = unpack(batch.board, batch.counts)
        (logits, value), averages = net.apply(params, averages, picture, is_training=is_training)
        liked = batch.liked.astype(jnp.float32)
        rows = jnp.arange(len(liked))[:, None]
        target = jnp.zeros((len(liked), env.num_actions)).at[rows, batch.moves].add(liked)
        # If the search itself wavered between moves, nobody could predict that. So this part of
        # the loss is taken off, and 0 means that the network says exactly what the search says.
        wavered = -(liked * jnp.log(jnp.maximum(liked, 1e-9))).sum(axis=-1)
        policy = (optax.softmax_cross_entropy(logits, target) - wavered).mean()
        return policy, optax.l2_loss(value, batch.result.astype(jnp.float32)).mean(), averages

    def total(params, averages, batch):
        policy, value, averages = losses(params, averages, batch, is_training=True)
        return policy + value, (averages, policy, value)

    def step(learner, batch):
        (params, averages), optimizer, smooth = learner
        grads, (averages, policy, value) = jax.grad(total, has_aux=True)(params, averages, batch)
        updates, optimizer = adam.update(grads, optimizer)
        model = (optax.apply_updates(params, updates), averages)
        steps = optimizer[0].count  # Adam counts them
        # In the beginning it follows faster, or it would remember its first weights for too long
        kept = jnp.minimum(SMOOTHNESS, (1 + steps) / (10 + steps))

        def follow(smooth, now):
            if not jnp.issubdtype(now.dtype, jnp.floating):  # batch norm counts its steps
                return now
            return kept * smooth + (1 - kept) * now

        return Learner(model, optimizer, jax.tree.map(follow, smooth, model)), (policy, value)

    def start(model):
        return Learner(model, adam.init(model[0]), model)

    @jax.jit
    def learn(learner, batches):
        """One step for each batch. Returns the learner and the losses of every step."""
        return jax.lax.scan(step, learner, batches)

    @jax.jit
    def judge(model, batch):
        return losses(*model, batch, is_training=False)[:2]

    return start, learn, judge
