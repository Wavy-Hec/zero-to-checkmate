"""Makes the search of mctx faster, without changing what it finds.

After every look, mctx walks back from the new position to the first one and updates its numbers on
the way. That code is written for one game, and JAX turns it into one for many games. The ways back
have different lengths, though, and to leave the games alone that have arrived, JAX copies the
tables of all games at every step. The more looks, the bigger the tables. This one only writes the
few numbers that change.
"""

import jax
import jax.numpy as jnp
import mctx._src.search

ORIGINAL = mctx._src.search.backward


def backward(tree, leaf):
    """In every game, walk from the position called leaf back to the root, which is number 0."""
    games = jnp.arange(len(leaf))

    def step_up(carry):
        values, visits, child_values, child_visits, value, here = carry
        walking = here != 0  # for all others, nothing changes
        above = jnp.where(walking, tree.parents[games, here], 0)
        way = (games, above, jnp.where(walking, tree.action_from_parent[games, here], 0))
        # what is good for one player is bad for the other, so the discount is mostly -1
        value = jnp.where(walking, tree.children_rewards[way] + tree.children_discounts[way] * value, value)
        old, times = values[games, above], visits[games, above]
        average = (old * times + value) / (times + 1.0)
        child_values = child_values.at[way].set(jnp.where(walking, values[games, here], child_values[way]))
        child_visits = child_visits.at[way].add(walking.astype(child_visits.dtype))
        values = values.at[games, above].set(jnp.where(walking, average, old))
        visits = visits.at[games, above].add(walking.astype(visits.dtype))
        return values, visits, child_values, child_visits, value, above

    here = jnp.asarray(leaf, jnp.int32)
    start = (tree.node_values, tree.node_visits, tree.children_values, tree.children_visits,
             tree.node_values[games, here], here)
    values, visits, child_values, child_visits, _, _ = jax.lax.while_loop(
        lambda carry: (carry[-1] != 0).any(), step_up, start
    )
    return tree.replace(node_values=values, node_visits=visits,
                        children_values=child_values, children_visits=child_visits)


mctx._src.search.backward = backward  # mctx looks it up there every time
