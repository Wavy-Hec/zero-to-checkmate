"""The network: a ResNet with two answers, a score for every move and the expected result.

It comes from the AlphaZero example of pgx (examples/alphazero/network.py, Apache License 2.0).
That one follows Haiku's ResNet:
https://github.com/deepmind/dm-haiku/blob/main/haiku/_src/nets/resnet.py

New here is policy_by_square. The example squeezes the whole board into two numbers per square
before it scores the moves. That is enough for Go, where a move is only a square. In full chess
there are 4,672 moves, so there every square scores the 73 ways to move from it, as in AlphaZero.
"""

import haiku as hk
import jax
import jax.numpy as jnp


def by_square(planes):
    """Put the scores of (board, row, column, way to move) in the order of pgx's moves.

    pgx goes up each file, one after the other. The picture has the last rank on top, so it is
    turned over first.
    """
    return planes[:, ::-1].transpose((0, 2, 1, 3)).reshape((planes.shape[0], -1))


class BlockV1(hk.Module):
    def __init__(self, num_channels, name="BlockV1"):
        super(BlockV1, self).__init__(name=name)
        self.num_channels = num_channels

    def __call__(self, x, is_training, test_local_stats):
        i = x
        x = hk.Conv2D(self.num_channels, kernel_shape=3)(x)
        x = hk.BatchNorm(True, True, 0.9)(x, is_training, test_local_stats)
        x = jax.nn.relu(x)
        x = hk.Conv2D(self.num_channels, kernel_shape=3)(x)
        x = hk.BatchNorm(True, True, 0.9)(x, is_training, test_local_stats)
        return jax.nn.relu(x + i)


class BlockV2(hk.Module):
    def __init__(self, num_channels, name="BlockV2"):
        super(BlockV2, self).__init__(name=name)
        self.num_channels = num_channels

    def __call__(self, x, is_training, test_local_stats):
        i = x
        x = hk.BatchNorm(True, True, 0.9)(x, is_training, test_local_stats)
        x = jax.nn.relu(x)
        x = hk.Conv2D(self.num_channels, kernel_shape=3)(x)
        x = hk.BatchNorm(True, True, 0.9)(x, is_training, test_local_stats)
        x = jax.nn.relu(x)
        x = hk.Conv2D(self.num_channels, kernel_shape=3)(x)
        return x + i


class AZNet(hk.Module):
    def __init__(
        self,
        num_actions,
        num_channels: int = 64,
        num_blocks: int = 5,
        resnet_v2: bool = True,
        policy_by_square: bool = False,
        name="az_net",
    ):
        super().__init__(name=name)
        self.num_actions = num_actions
        self.num_channels = num_channels
        self.num_blocks = num_blocks
        self.resnet_v2 = resnet_v2
        self.resnet_cls = BlockV2 if resnet_v2 else BlockV1
        self.policy_by_square = policy_by_square

    def __call__(self, x, is_training, test_local_stats):
        if not jnp.issubdtype(x.dtype, jnp.floating):  # numbers in half precision stay like that
            x = x.astype(jnp.float32)
        x = hk.Conv2D(self.num_channels, kernel_shape=3)(x)

        if not self.resnet_v2:
            x = hk.BatchNorm(True, True, 0.9)(x, is_training, test_local_stats)
            x = jax.nn.relu(x)

        for i in range(self.num_blocks):
            x = self.resnet_cls(self.num_channels, name=f"block_{i}")(
                x, is_training, test_local_stats
            )

        if self.resnet_v2:
            x = hk.BatchNorm(True, True, 0.9)(x, is_training, test_local_stats)
            x = jax.nn.relu(x)

        # policy head
        if self.policy_by_square:
            ways_to_move = self.num_actions // (x.shape[1] * x.shape[2])
            logits = by_square(hk.Conv2D(output_channels=ways_to_move, kernel_shape=1)(x))
        else:
            logits = hk.Conv2D(output_channels=2, kernel_shape=1)(x)
            logits = hk.BatchNorm(True, True, 0.9)(logits, is_training, test_local_stats)
            logits = jax.nn.relu(logits)
            logits = hk.Flatten()(logits)
            logits = hk.Linear(self.num_actions)(logits)

        # value head
        v = hk.Conv2D(output_channels=1, kernel_shape=1)(x)
        v = hk.BatchNorm(True, True, 0.9)(v, is_training, test_local_stats)
        v = jax.nn.relu(v)
        v = hk.Flatten()(v)
        v = hk.Linear(self.num_channels)(v)
        v = jax.nn.relu(v)
        v = hk.Linear(1)(v)
        v = jnp.tanh(v)
        v = v.reshape((-1,))

        return logits, v


def build(num_actions, settings):
    """Two functions: init makes a model and apply runs it. A model is a pair: the weights, and
    the running averages of batch norm."""

    def forward(observation, is_training=False):
        net = AZNet(
            num_actions=num_actions,
            num_channels=settings["num_channels"],
            num_blocks=settings["num_layers"],
            resnet_v2=settings["resnet_v2"],
            policy_by_square=settings.get("policy_by_square", False),  # older ones do not have it
        )
        return net(observation, is_training=is_training, test_local_stats=False)

    return hk.without_apply_rng(hk.transform_with_state(forward))
