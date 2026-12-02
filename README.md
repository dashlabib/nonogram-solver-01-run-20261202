# Nonogram solver

A nonogram (paint-by-numbers) solver in a single `main.ts`, written for
make.fun's "Build the best nonogram solver, 2 December 2026" bounty
($150 in USDC).

## What it does

One run answers a whole set of 10 puzzles: it reads each
`/input/<id>/puzzle.txt` (width, height, then the block lengths of every
row and column) and writes `/output/<id>/solution.txt` (one line per row,
`#` filled, `.` empty). Every instance is always answered in the stated
format, solved or not.

## Method

- **Exact line solving** by dynamic programming: for each row and column,
  every block placement consistent with the known cells is weighed, and
  the cells they all agree on are kept. Propagated to a fixed point.
- **Probing**: each unknown cell is tried filled and empty with
  propagation; a value that contradicts is ruled out, and cells both
  trials agree on are kept. Passes repeat while they move the puzzle,
  with guards that stop probing on puzzles it cannot move.
- **Search**: depth-first search that branches on the whole placement of
  the line with the fewest placements (probing each placement first and
  keeping the cells the survivors agree on), falling back to the unknown
  cell whose fill share is nearest one half. The search is budgeted by
  counted work (line cells solved), never by the wall clock, so two runs
  of the same set write byte-identical output.

The work budget is shared across the set: the two mid-size puzzles
(40–50 a side) go first and may each take half of what is left, the
four large puzzles split the rest, and the small puzzles run last.

## Run it locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=../nonogram-solver-01-run-20261202-kit/practice/input \
  MAKEFUN_OUTPUT_DIR=out node main.ts
```

Node 22. No dependencies, no network.
