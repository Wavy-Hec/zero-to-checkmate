"""Measures how strong a network of full chess became while it trained, and draws the curve.

    python rating.py checkpoints/<run>
    python rating.py checkpoints/<run> --checkpoints 12 --openings 50 --simulations 128

Some of the run's checkpoints play Stockfish, held back to a rating near their own. The results go
to ratings.csv in the run's folder, and the curve to ratings.png. A rating only means something
next to other ratings. These are on Stockfish's scale, and rough: it gets 0.05 seconds for a move
here, and that scale was made with more time.
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np

from match import play_match, rating_difference
from play.agent import Agent
from play.stockfish import Stockfish

STEP = 200  # rating points to go up or down when a match was too one-sided
CLOSE = 0.2  # a match says enough if both sides got at least this share of the points
BLUE, INK, FADED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def pick(names, number):
    """This many of the checkpoints, from the first to the last."""
    if len(names) <= number:
        return names
    return [names[i] for i in np.linspace(0, len(names) - 1, number).round().astype(int)]


def find_rating(share_against, opponent, limits):
    """Play opponents of different ratings until one is close, and work out the rating from that.

    None if it got no points from the weakest one, or all of them from the strongest.
    """
    weakest, strongest = limits
    met = {}
    while True:
        met[opponent] = share = share_against(opponent)
        if share < CLOSE:
            following = max(weakest, opponent - STEP)
        elif share > 1 - CLOSE:
            following = min(strongest, opponent + STEP)
        else:
            break
        if following in met:
            break
        opponent = following
    difference = rating_difference(met[opponent])
    return None if difference is None else opponent + difference


def measure(run, names, openings, simulations):
    """One row for every checkpoint: its iteration, the hours of training, and its rating."""
    with open(os.path.join(run, "timing.csv"), newline="") as f:
        hours = {int(row["iteration"]): float(row["hours"]) for row in csv.DictReader(f)}
    stockfish = Stockfish()
    limits = stockfish.limits.min, stockfish.limits.max
    rows, opponent = [], limits[0]
    try:
        for name in names:
            agent = Agent.load(os.path.join(run, name))

            def share_against(rating, agent=agent):
                stockfish.hold_back_to(rating)
                points = np.concatenate(play_match(agent, stockfish, openings, simulations))
                print(f"{name}: {points.mean():.0%} of the points against {rating}")
                return points.mean().item()

            found = find_rating(share_against, opponent, limits)
            iteration = int(name.split(".")[0])
            rows.append({"iteration": iteration, "hours": hours.get(iteration, 0.0),
                         "rating": None if found is None else round(found)})
            opponent = limits[0] if found is None else int(np.clip(found, *limits))
    finally:
        stockfish.quit()
    return rows, limits[0]


def draw(rows, weakest, path):
    measured = [row for row in rows if row["rating"] is not None]
    plt.rcParams |= {"font.size": 11, "text.color": INK, "axes.edgecolor": GRID}
    figure, axes = plt.subplots(figsize=(8, 4.2), layout="constrained")
    hours, ratings = [r["hours"] for r in measured], [r["rating"] for r in measured]
    axes.axhline(weakest, color=FADED, linewidth=1, linestyle=(0, (4, 4)))
    axes.text(1, weakest, "Stockfish at its weakest", transform=axes.get_yaxis_transform(),
              color=FADED, ha="right", va="bottom")
    axes.plot(hours, ratings, color=BLUE, linewidth=2, marker="o", markersize=6)
    axes.annotate(f"{ratings[-1]}", (hours[-1], ratings[-1]), textcoords="offset points",
                  xytext=(0, 9), ha="center", fontweight="bold")
    axes.set(xlabel="Hours of training", ylabel="Rating", xlim=(0, None))
    axes.margins(y=0.15)
    axes.grid(color=GRID)
    axes.set_axisbelow(True)
    axes.tick_params(colors=FADED, length=0)
    axes.spines[:].set_visible(False)
    figure.savefig(path, dpi=170)


def main():
    parser = argparse.ArgumentParser(description="Measure the checkpoints of a run.")
    parser.add_argument("run", help="its folder, in checkpoints/")
    parser.add_argument("--checkpoints", type=int, default=10, help="how many of them")
    parser.add_argument("--openings", type=int, default=50, help="each one is played twice")
    parser.add_argument("--simulations", type=int, default=128,
                        help="how many times the network looks ahead before each move")
    args = parser.parse_args()

    names = sorted(name for name in os.listdir(args.run) if name.endswith(".ckpt"))
    names = pick(names, args.checkpoints)
    rows, weakest = measure(args.run, names, args.openings, args.simulations)
    with open(os.path.join(args.run, "ratings.csv"), "w", newline="") as f:
        table = csv.DictWriter(f, rows[0])
        table.writeheader()
        table.writerows(rows)
    for row in rows:
        found = "too weak to measure" if row["rating"] is None else row["rating"]
        print(f"{row['iteration']:7} {row['hours']:6.1f} hours   {found}")
    if any(row["rating"] is not None for row in rows):
        draw(rows, weakest, os.path.join(args.run, "ratings.png"))


if __name__ == "__main__":
    main()
