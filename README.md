# Zero to Checkmate

Play chess against a neural network that started from zero and learned by playing itself, the way
[AlphaZero](https://en.wikipedia.org/wiki/AlphaZero) did, and see what it was thinking. The project
began on a 5×5 board. Now it [learns full chess](#full-chess-from-zero).

Made by [Hector Lugo](https://github.com/Wavy-Hec) in Python, with JAX. The 5×5 network you play was
trained by the authors of [pgx](https://github.com/sotetsuk/pgx). The one for full chess was trained
here, in two nights on one graphics card.

![A game against the network. After every reply, a printout shows which moves it considered](docs/game.webp)

After every reply, a printout shows the move the network wanted at first, the move it chose after
looking ahead, and the result it expects. At the end of this clip it changes its mind, and a click on
*Show this on the board* draws both moves.

In 1997 Garry Kasparov asked for the printouts of the chess computer Deep Blue.
[IBM refused, and only published them later](https://en.wikipedia.org/wiki/Deep_Blue_(chess_computer)).
Here you get one after every move.

## Full chess, from zero

![The network wins a game of full chess by checkmate, with Black](docs/full-chess.webp)

*The network has Black and looks ahead 128 times before every move. White is Stockfish, held back to a
rating of 2,200. Of the 12 games played for this clip, the network won 4, drew 2 and lost 6.*

On the evening of December 29, 2026, a network that knew only the rules started to train on one RTX 5080.
After two nights, all of it against itself, it is at a rating of about **2,250 with 128 looks ahead, and
2,320 with 800**:

| | 128 looks ahead | 800 looks ahead |
|---|---|---|
| After the first night, 12 hours | 1,800 | |
| The same network with a better search | 1,980 | 2,040 |
| After the second night, 9.6 more hours with a new trainer | 2,250 | 2,320 |

The ratings are on Stockfish's own scale, and rough. With 200 games they can be off by about 50 points,
and Stockfish had only 0.05 seconds for a move. The 2,250 is the middle of two measurements, 2,210 and 2,290.
In a direct match of 400 games, the new network won 290 against the old one and lost 72, both with the better
search and 128 looks.

Nobody showed it an opening. Still, it starts with 1. e4 and then brings out its knights.

What does not work yet:

- A grandmaster has a rating of about 2,500, on the scale for people. The same number on Stockfish's scale,
  with 800 looks ahead, is the [next goal](#what-is-next).
- Most of the second night's gain came early. After a quarter of the night the network was 166 rating points
  ahead of the day before, and all the rest of it brought about 60 more.
- Its learning still wobbles. The average of its last ten checkpoints wins 57% of the points against the last
  one alone. So the next nights need calmer or different learning steps.

## The first night got stuck. What changed for the second one

After the first night the rating was 1,800, and the last five of its 12 hours had brought nothing. I looked for
the reason and found four:

- **It did not trust its own search.** The network learns from what the search finds. One number says how
  much that counts against the network's first instinct. The search library has a default for Atari games, but
  [the paper behind the search](https://openreview.net/forum?id=bERaNdoegnO) has a ten times higher value for
  Go and chess. With that one, and without any training, the same network gets 73% of the points against its
  old self when both look ahead 32 times, and 79% with 128.
- **It always played the same opening.** After 10 moves, 54% of its games were in the same position.
- **It learned from guesses.** For 59% of the positions the game was still going, so the network's own guess
  stood in for the result.
- **It saw every position only once.**

`train_chess.py` is a new trainer for full chess that does all of this differently:

- Every game starts with up to 6 random moves.
- Positions wait in a memory until their game is over. It has room for 3 million, and the network learns
  from each one about four times, mixed with positions from thousands of other games.
- Only every fifth move gets a deep search, with 128 looks, and only those are learned. The four after it
  get a quick one with 16, so that more games are finished.
- The search is faster. The library copies all of its tables at every step back up the tree, and
  `selfplay/tree.py` only changes the few numbers that matter. It finds exactly the same moves. With 512
  games at once on an RTX 5080, it is 2.7 times as fast for 128 looks, and 5.6 times for 256.

In its first night, 9.6 hours, it played 160 million moves and learned from 31 million positions.

## Play

You need conda. The simplest way to get it is [Miniforge](https://conda-forge.org/download/). Anaconda's
version works too, but asks you to accept its terms of service first. A GPU is only needed for training.
The commands on this page are for Linux and for Macs with an Apple chip. On Windows, run them in
[WSL](https://learn.microsoft.com/en-us/windows/wsl/install).

```bash
git clone https://github.com/Wavy-Hec/zero-to-checkmate.git
cd zero-to-checkmate
conda env create -f environment-pgx.yml
conda activate pgx
cd src
uvicorn play.server:app
```

Then open <http://127.0.0.1:8000>. Click or drag a piece, or use the arrow keys and Enter. You play on
a 5×5 board. The pieces move as in full chess, but there is no castling and pawns never move two
squares.

*New game* lets you choose your color, and how many times the network looks ahead before each move: not
at all, 32, 128 or 400 times. Each time it tries one more position. More makes it stronger, and slower.

Your opponent is the pgx baseline, the trained 5×5 network that pgx publishes. For something else, stop
the server with Ctrl+C, stay in `src/`, and run one of these:

| To play | Command |
|---|---|
| a [network you trained](#train-your-own) | `CHESS_CKPT=checkpoints/<run>/000400.ckpt uvicorn play.server:app` |
| full 8×8 chess, untrained | `CHESS_BOARD=8 uvicorn play.server:app` |
| in the terminal | `python -m play.cli_play` (add `--help` for the options) |

## How it learns

The network gives two answers about a position: how good each move looks, and how it expects the game to
end. Papers call them the policy and the value. Before every move, a tree search tries the promising
moves, asks the network about each position it reaches, and comes back with a better answer. The printout
shows both: what the network wanted at first, and what it chose after the search.

To learn, it repeats three steps, as AlphaZero did:

1. Play on in many games against itself, with a search before every move.
2. Give every position the result of its game. `train_chess.py` waits until the game is over. In `train.py`,
   the network's own guess stands in for the result of a game that is still going.
3. Learn to predict what the search chose, and who won.

It never sees a game played by people.

## Why start with 5×5

Full chess takes one GPU a long time, and it is open how strong it gets. 5×5 chess is much smaller. This
game, Gardner's minichess, was [solved in 2013](https://arxiv.org/abs/1307.7118): with perfect play it is
a draw.

So there is a question to test: **does a network that has only ever played itself find out that the
game is a draw, and when?** The pgx baseline comes close. At first it expects White to score 56% from
the opening position, where 50% is a draw. After looking ahead 400 times it expects 52%.

## What is next

1. Get full chess to a rating of 2,500 on Stockfish's scale, with 800 looks ahead and still only from its own
   games. The [new trainer](#the-first-night-got-stuck-what-changed-for-the-second-one) gets up to 300 hours for that
   on the same graphics card. It may not be enough, and I stop earlier if the rating does not move.
2. Train a 5×5 network here, and see whether it finds the draw, and when.
3. Put the page online, so that you can play without installing anything.
4. Compare the speed of CPUs and GPUs, with more games at once and more looks ahead. Every run already
   writes its speed to `timing.csv`.

The 5×5 run has not been done here yet. If you do it, or if you find a bug,
[open an issue](https://github.com/Wavy-Hec/zero-to-checkmate/issues).
[Compare two checkpoints](#compare-two-checkpoints) shows how to test your network against the pgx
baseline.

## What is new, and what comes from pgx

Pgx is a library of board games written in JAX, so thousands of games can run at once on a GPU
([paper](https://arxiv.org/abs/2303.17503), NeurIPS 2023). From pgx come the rules of the game, the
trained 5×5 network, and the AlphaZero example that `train.py` and `network.py` began as. The search comes
from [mctx](https://github.com/google-deepmind/mctx). It is
[Gumbel AlphaZero](https://openreview.net/forum?id=bERaNdoegnO), a later version of AlphaZero's search
that learns better when it looks ahead only a few times.

New here are:

- the page with its printout and score sheet, and the game in the terminal
- the chess set, modeled in code
- in the trainer: full chess, games that go on until they end, a search before the first move of every
  game, continuing a stopped run, the timing log, and a picture of one final position
- for full chess, a network in which every square scores its own moves, as in AlphaZero. After 12 minutes
  of training each, it won 195 of 200 games against the network of pgx's example, and lost none
- for full chess, a search that only keeps the best 128 moves of each position instead of room for all
  4,672. With half precision, self-play is almost seven times faster on an RTX 5080
- the new trainer for full chess, with a memory, different openings and a search that does not copy its tree
- matches between two checkpoints, or against Stockfish, which also say whether the result can be luck

## Train your own

Stay in `src/`. In a new terminal, go there and type `conda activate pgx` first.

```bash
python train.py                 # 5x5, measured against the pgx baseline
python train.py env_id=chess    # full 8x8, measured against random moves
```

Each run writes a folder in `src/checkpoints/`, named after the game and the time it started, such as
`gardner_chess_20261225071705`. Wherever this page says `<run>`, type that name. In the folder you find:

- a checkpoint every few iterations, which is the network saved at that point
- `timing.csv`, with the speed, the losses and how often the network won
- at the end, a picture of one final position

A full run takes many hours. Start it inside `tmux`, so that it goes on when you close the terminal. The run
[at the top](#full-chess-from-zero) had 9.5 hours with the usual learning rate, and then 2.5 hours with a
fifth of it:

```bash
python train.py env_id=chess max_num_iters=2440
python train.py resume=checkpoints/<run>/002440.ckpt learning_rate=0.0002 max_num_iters=3080
```

The run at the top still had mctx's default weight for the results of the search. `train.py` has the
better one now, so the same commands give you another network.

For full chess, the new trainer is the better choice:

```bash
python train_chess.py                                           # from zero
python train_chess.py start_from=checkpoints/<run>/003080.ckpt  # or from a network of train.py
python train_chess.py resume=checkpoints/<run>/000400.ckpt      # go on with a stopped run
```

Ctrl+C stops it after the iteration that is running. The memory is saved next to the checkpoints, and takes
3.3 GB there and in the RAM.

`Config` in both files lists all settings, and you type them like `env_id`. In `train.py`, `use_wandb=true`
also logs to Weights & Biases.

This tiny run only checks that everything works, in about a minute:

```bash
python train.py selfplay_batch_size=8 num_simulations=2 max_num_steps=8 \
    training_batch_size=8 max_num_iters=1 eval_interval=1
```

It worked if the last line looks like `Against the pgx baseline: 0% won, 25% drawn`. The network has
hardly learned anything yet, so do not expect it to win.

### Use an NVIDIA GPU

This is for a GTX 16, an RTX 20 or newer. For older ones, see
[JAX's installation page](https://docs.jax.dev/en/latest/installation.html). On Ubuntu, type
`sudo apt install nvidia-driver-620-open` and restart the computer. A driver that you already have is
fine too, if it is version 580 or later. Then add this to the environment once:

```bash
pip install "jax[cuda13]==0.12.2"
python -c "import jax; print(jax.devices())"    # should say CudaDevice, not CpuDevice
```

Before a long run, try the GPU with the [tests](#tests) and the tiny run above.

| Default settings | Iterations | GPU memory | RAM for the games |
|---|---|---|---|
| 5×5 | 400 | 6 GB | 9 GB |
| 8×8 | 2,000 | 7 GB | 7 GB |

On an RTX 5080 one iteration of 8×8 takes 14 seconds, so the full run takes about 8 hours. The GPU memory
for 8×8 was measured there, and the other numbers are calculated. For the time on your GPU, multiply the
iterations by `iter_seconds` in `timing.csv`. Skip the first row, and the first one after you continue a
run, because those include compiling. The authors of pgx needed 14.3 hours for the 5×5 run on four RTX
A4000 GPUs ([table 23](https://arxiv.org/pdf/2303.17503)).

### Continue a stopped run

```bash
python train.py resume=checkpoints/<run>/000120.ckpt
```

Use the last checkpoint in the folder. The run goes on with its old settings, and ends as if it had
never stopped, apart from rounding on a GPU. Settings you type replace the old ones, so
`max_num_iters=4000` trains a finished run further. They are saved with the next checkpoint: if the
run stops before that, type them again. Only the game, the seed and the shape of the network cannot
change.

A crash costs at most `eval_interval` iterations: five for 5×5, ten for 8×8. On Weights & Biases, the
continued part is a run of its own.

### Compare two checkpoints

```bash
python match.py checkpoints/<run>/000400.ckpt checkpoints/<run>/000100.ckpt
```

The two networks play 100 games, looking ahead 32 times before every move. Every game starts with a few
random moves, because otherwise they would all be the same. Each of these openings is played twice,
with the colors swapped. On four CPU cores this takes a few minutes for 5×5, and up to half an hour for
full chess.

At the end you see the score, and whether it can be luck. One network only counts as stronger if two
equal ones would differ that much in at most 5% of matches. More `--openings` can settle a close match,
but choose the number beforehand. If you keep adding more until one network counts as stronger, that
happens sooner or later even with two equal networks.

To see whether your 5×5 network beats the pgx baseline, let it play `baselines/gardner_chess_v0.ckpt`.

For full chess, let it play [Stockfish](https://stockfishchess.org), one of the strongest chess programs.
Stockfish can hold itself back to a rating. `stockfish` alone is its weakest one:

```bash
sudo apt install stockfish
python match.py checkpoints/<run>/002000.ckpt stockfish --simulations 400
python match.py checkpoints/<run>/002000.ckpt stockfish:1600 --simulations 400
```

The match then also says how many rating points your network is ahead or behind. That number is rough.
Stockfish gets only 0.05 seconds for a move here, and its ratings were measured with more time.

To see how the network got stronger, let some of its checkpoints play Stockfish, each at a rating near
their own. This writes `ratings.csv` and a picture of the curve to the run's folder:

```bash
python rating.py checkpoints/<run>
```

## How it fits together

```text
src/
  train.py               the trainer: self-play, search, learn, repeat
  train_chess.py         the new trainer for full chess
  checkpoint.py          saves a run, and continues a stopped one
  match.py               plays two checkpoints against each other, or one against Stockfish
  rating.py              measures how strong a run became, hour by hour
  network.py             the network
  baselines/             the pgx baseline, a trained 5x5 network

  selfplay/              the parts of the new trainer
    games.py             many games at the same time, with deep and quick moves
    search.py            the search for all of them
    tree.py              makes mctx's way back up the tree faster
    memory.py            keeps the positions until the network has learned from them
    learning.py          teaches the network

  play/
    board.py             pgx's rules, translated into normal chess notation
    agent.py             loads a network, picks its move, and reports what it considered
    stockfish.py         Stockfish as an opponent in a match
    game.py              one game between you and the network
    server.py            lets the page talk to a game
    cli_play.py          the same game in the terminal
    frontend/            the page: board.js is the board, page.js is everything else

  tests/                 full chess is checked against python-chess, 5x5 against positions
                         worked out by hand

art/
  pieces.py              the chess set, modeled in code
  render.py              photographs it for the page
  cloth.py               weaves the cloth on the table
```

The page does not know the rules of chess. It asks the server which moves are allowed.

One rule is added on top of the search, in `agent.py`: once the network has tried a move that is
checkmate, it plays it, and the printout shows that move at 100%. Left alone, the search sometimes
preferred to win more slowly.

### Tests

```bash
python -m pytest    # in src/. It takes a few minutes, because the tests also train a little
```

## The chess set

![The same game, seen from your chair](docs/match.jpg)

The board and pieces are modeled in code and photographed in Blender. Like wooden ones, five of the
pieces are turned on a lathe and the knight is carved. To change them, edit the numbers in
`art/pieces.py` and run `art/render.py`, which says at the top what to install.

## License

The code and the pictures are under the [Apache License 2.0](LICENSE), like pgx, whose AlphaZero example
`train.py` and `network.py` come from. The trained network in `src/baselines/` was published by the
authors of pgx. The typefaces, Libre Franklin, Nanum Pen Script and DotGothic16, are under the
[SIL Open Font License](src/play/frontend/fonts/OFL.txt).
