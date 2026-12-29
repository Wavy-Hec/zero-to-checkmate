"""Does the measured rating come out right, for players whose strength we know?"""

import pytest

import rating


def player(strength):
    """Gets the share of points that its rating promises. Remembers who it had to play."""
    def share_against(opponent):
        met.append(opponent)
        return 1 / (1 + 10 ** ((opponent - strength) / 400))
    met = []
    return share_against, met


@pytest.mark.parametrize("strength", [1100, 1320, 1700, 2450])
def test_it_finds_the_strength(strength):
    share_against, met = player(strength)
    assert rating.find_rating(share_against, 1320, (1320, 3190)) == pytest.approx(strength, abs=1)
    assert abs(met[-1] - strength) <= 300  # a much weaker or stronger one tells little


def test_too_weak_to_measure():
    assert rating.find_rating(lambda opponent: 0.0, 1320, (1320, 3190)) is None


def test_it_stops_at_the_strongest():
    assert rating.find_rating(lambda opponent: 1.0, 3000, (1320, 3190)) is None


def test_it_spreads_the_checkpoints_over_the_run():
    names = [f"{i:06d}.ckpt" for i in range(0, 101, 10)]
    assert rating.pick(names, 3) == ["000000.ckpt", "000050.ckpt", "000100.ckpt"]
    assert rating.pick(names[:2], 5) == names[:2]
