// Nonogram solver: exact line solving by dynamic programming, probing, and
// depth-first search with constraint propagation.
//
// One run answers a whole set of puzzles (each under /input/<id>/puzzle.txt)
// and writes /output/<id>/solution.txt for each. The search is budgeted by
// counted work (line cells solved), never by the wall clock, so two runs of
// the same set write byte-identical output.
//
// Method, per puzzle:
//   1. Propagate: solve every row and column exactly (all block placements
//      consistent with the known cells), keep the cells every placement
//      agrees on, repeat to a fixed point.
//   2. Probe: for each still-unknown cell, try it filled and empty with
//      propagation; a value that contradicts is ruled out, and cells both
//      trials agree on are kept. Passes repeat while they move anything.
//   3. Search: branch on a cell of the line with the fewest unknown cells,
//      filled first, propagating at every node, until a solution is found
//      or the work budget runs out.
// A puzzle that is not solved within its budget is still answered with its
// partial grid (unknown cells written empty), so every instance is answered
// in the stated format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

type Status = 'solved' | 'stuck' | 'contradiction';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

export function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// Scratch buffers reused by every line solve, so the hot path allocates nothing.
export class LineScratch {
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;

  constructor(maxL: number, maxK: number) {
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
  }
}

// ---------------------------------------------------------------------------
// One line solved exactly.
//
// `line` holds UNKNOWN / FILLED / EMPTY per cell, `clue` the block lengths.
// `out` receives the solved line: cells every placement consistent with the
// known cells agrees on. Returns false when no placement fits at all.
// ---------------------------------------------------------------------------
export function solveLine(line: Int8Array, clue: number[], out: Int8Array, s: LineScratch): boolean {
  const L = line.length;
  const k = clue.length;
  // The scratch arrays are reused across calls: clear every cell this call
  // may read, including the fwd[j][0] / bwd[j][L] edges the loops below do
  // not write.
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = s.fwd;
  const bwd = s.bwd;
  fwd.fill(0);
  bwd.fill(0);
  // Prefix counts, for O(1) "no FILLED / no EMPTY in [a, b)" queries.
  const emptyBefore = s.emptyBefore;
  const filledBefore = s.filledBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;

  // fwd[j * (L + 1) + i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s0 = i - len;
      if (!ok && s0 >= 0 && noEmpty(s0, i)) {
        if (j === 1) ok = fwd[s0] === 1;
        else ok = s0 >= 1 && line[s0 - 1] !== FILLED && fwd[prev + s0 - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j * (L + 2) + i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // A cell may be empty when some split of the blocks puts it between two.
  const canEmpty = s.canEmpty;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell may be filled when some block placement covers it.
  const fillMark = s.fillMark;
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s0 = 0; s0 + len <= L; s0++) {
      if (!noEmpty(s0, s0 + len)) continue;
      const left = j === 0 ? fwd[s0] === 1 : s0 >= 1 && line[s0 - 1] !== FILLED && fwd[j * W1 + s0 - 1] === 1;
      if (!left) continue;
      const e = s0 + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s0]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Whole-grid propagation.
// ---------------------------------------------------------------------------
export class Solver {
  puzzle: Puzzle;
  work = 0; // counted work: line cells solved
  budget: number;
  nodes = 0; // search nodes visited
  probeWork = 0; // work spent in the root probe phase
  scratch: LineScratch;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  trialDr: Uint8Array;
  trialDc: Uint8Array;
  rowU: Int32Array;
  colU: Int32Array;

  constructor(puzzle: Puzzle, budget: number) {
    this.puzzle = puzzle;
    this.budget = budget;
    const maxL = Math.max(puzzle.width, puzzle.height);
    let maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;
    this.scratch = new LineScratch(maxL, maxK);
    this.rowBuf = new Int8Array(puzzle.width);
    this.rowOut = new Int8Array(puzzle.width);
    this.colBuf = new Int8Array(puzzle.height);
    this.colOut = new Int8Array(puzzle.height);
    this.trialDr = new Uint8Array(puzzle.height);
    this.trialDc = new Uint8Array(puzzle.width);
    this.rowU = new Int32Array(puzzle.height);
    this.colU = new Int32Array(puzzle.width);
  }

  get overBudget(): boolean {
    return this.work > this.budget;
  }

  /** Line solving to a fixed point on `grid` (changed in place). */
  propagate(grid: Int8Array, dirtyRows?: Uint8Array, dirtyCols?: Uint8Array): Status {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    const rowBuf = this.rowBuf;
    const rowOut = this.rowOut;
    const colBuf = this.colBuf;
    const colOut = this.colOut;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x]!;
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work += W;
        if (this.overBudget) return 'stuck';
        if (!solveLine(rowBuf, rows[y]!, rowOut, this.scratch)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = grid[y * W + x]!;
          if (colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work += H;
        if (this.overBudget) return 'stuck';
        if (!solveLine(colBuf, cols[x]!, colOut, this.scratch)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    // No unknown cell left: confirm every line still fits its clue.
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x]!;
      if (!solveLine(rowBuf, rows[y]!, rowOut, this.scratch)) return 'contradiction';
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
      if (!solveLine(colBuf, cols[x]!, colOut, this.scratch)) return 'contradiction';
    }
    return 'solved';
  }

  /** Propagation of one cell set, on a copy: the copy and its status. */
  trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const g = grid.slice();
    g[cell] = value;
    const { width: W, height: H } = this.puzzle;
    const dr = this.trialDr;
    const dc = this.trialDc;
    dr.fill(0);
    dc.fill(0);
    dr[((cell / W) | 0)] = 1;
    dc[cell % W] = 1;
    return { grid: g, status: this.propagate(g, dr, dc) };
  }

  /**
   * Probing on `grid` (changed in place): each unknown cell tried filled and
   * empty; a value that contradicts is ruled out, and cells both trials agree
   * on are kept. Cells on the most constrained lines are probed first.
   * Stops early when the work budget runs out.
   */
  probe(grid: Int8Array): Status {
    const { width: W, height: H } = this.puzzle;
    let status = this.propagate(grid);
    if (status !== 'stuck' || this.overBudget) return status;
    // Order unknown cells by the tighter of their row / column unknown counts.
    const order = (): number[] => {
      const rowU = this.rowU;
      const colU = this.colU;
      rowU.fill(0);
      colU.fill(0);
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
          rowU[y]++;
          colU[x]++;
        }
      const cells: number[] = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
      cells.sort((a, b) => {
        const ta = Math.min(rowU[(a / W) | 0]!, colU[a % W]!);
        const tb = Math.min(rowU[(b / W) | 0]!, colU[b % W]!);
        return ta - tb || a - b;
      });
      return cells;
    };
    for (let moved = true; moved; ) {
      moved = false;
      const before = this.work;
      let unknownBefore = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknownBefore++;
      let setThisPass = 0;
      for (const cell of order()) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.overBudget) return 'stuck';
        // A pass that spends much work while setting almost no cell is
        // probing a puzzle probing cannot move: stop, and leave the budget
        // to search.
        if (setThisPass < 10 && this.work - before > 500_000) return 'stuck';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (this.overBudget) return 'stuck';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          setThisPass++;
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          setThisPass++;
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              setThisPass++;
              changed = true;
            }
          }
          if (changed) {
            status = this.propagate(grid);
            if (status !== 'stuck') return status;
          }
        }
        if (changed) moved = true;
      }
      // A pass that barely moves the puzzle is not worth another: stop
      // probing and leave the budget to search.
      {
        let unknownAfter = 0;
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknownAfter++;
        if (unknownAfter > 0 && unknownAfter > unknownBefore * 0.98) return 'stuck';
      }
    }
    return 'stuck';
  }

  /**
   * How many placements of `clue` fit on `line`, counted by dynamic
   * programming with saturating arithmetic: the count stops at cap + 1, so
   * a line with astronomically many placements costs O(k * L) to measure,
   * never an enumeration.
   */
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const emptyBefore = this.scratch.emptyBefore;
    const filledBefore = this.scratch.filledBefore;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
    const LIM = cap + 1;
    const W1 = L + 1;
    // cnt[j * W1 + i]: placements of blocks 0..j-1 in [0, i), capped at LIM.
    // Two rows suffice; keep the full table in the reused fwd scratch.
    const cnt = this.scratch.fwd;
    cnt.fill(0);
    for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let n = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) n += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) n += cnt[prev + s - 1];
        }
        cnt[base + i] = n > LIM ? LIM : n;
      }
    }
    return cnt[k * W1 + L]!;
  }

  /**
   * The placements of `clue` on `line`: every way to lay the blocks on the
   * line's known cells, as FILLED/EMPTY per cell. At most `cap` of them are
   * returned; null when there are more than `cap` or the enumeration takes
   * more than `stepCap` recursive steps.
   */
  placements(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
    const L = line.length;
    const k = clue.length;
    const emptyBefore = this.scratch.emptyBefore;
    const filledBefore = this.scratch.filledBefore;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
    const out: Int8Array[] = [];
    const cur = new Int8Array(L).fill(EMPTY);
    let aborted = false;
    let steps = 0;
    const STEP_CAP = 200_000;
    const rec = (j: number, minStart: number): void => {
      if (aborted) return;
      if (++steps > STEP_CAP) {
        aborted = true;
        return;
      }
      if (j === k) {
        // Every cell past the last block must be empty; the tail starts at
        // the last block's end (minStart - 1), not past the separator the
        // recursion stepped over, and a tail past the line's end is empty.
        const t0 = minStart === 0 ? 0 : minStart - 1;
        if (t0 > L || noFilled(t0, L)) {
          out.push(cur.slice());
          if (out.length > cap) aborted = true;
        }
        return;
      }
      const len = clue[j]!;
      let rest = 0;
      for (let t = j; t < k; t++) rest += clue[t]!;
      rest += k - j - 1;
      const maxStart = L - rest;
      for (let s = minStart; s <= maxStart; s++) {
        // The cells before a block must be empty; a filled cell there blocks
        // this start and every later one.
        if (!noFilled(minStart, s)) break;
        if (!noEmpty(s, s + len)) continue;
        // The separator after the block (unless it is the last) must not
        // be a filled cell, or the two blocks would merge into one.
        if (j < k - 1 && line[s + len] === FILLED) continue;
        for (let c = s; c < s + len; c++) cur[c] = FILLED;
        rec(j + 1, s + len + 1);
        for (let c = s; c < s + len; c++) cur[c] = EMPTY;
        if (aborted) return;
      }
    };
    rec(0, 0);
    return aborted ? null : out;
  }

  /**
   * The line to branch on: among the rows and columns with the fewest
   * unknown cells, the one with the fewest placements (but more than one;
   * propagation would have settled a line with one), counted with a cap so
   * no line costs much to measure. Null when no candidate line has at most
   * BRANCH_CAP placements.
   */
  branchLine(grid: Int8Array): { isRow: boolean; index: number; placements: Int8Array[] } | null {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const BRANCH_CAP = 24;
    // Candidate lines: those with the fewest unknown cells (at most a few
    // more than the minimum), so the placement count is measured only
    // where it can win.
    let minU = Infinity;
    const rowU = this.rowU;
    const colU = this.colU;
    rowU.fill(0);
    colU.fill(0);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
        rowU[y]++;
        colU[x]++;
      }
    for (let y = 0; y < H; y++) if (rowU[y] > 0 && rowU[y] < minU) minU = rowU[y];
    for (let x = 0; x < W; x++) if (colU[x] > 0 && colU[x] < minU) minU = colU[x];
    if (minU === Infinity) return null;
    let best: { isRow: boolean; index: number; count: number } | null = null;
    let bestCount = BRANCH_CAP + 1;
    let measured = 0;
    const MEASURE_CAP = 16;
    const considerRow = (y: number): boolean => {
      if (rowU[y] === 0 || rowU[y] > minU + 4 || measured >= MEASURE_CAP) return false;
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x]!;
      this.work += W;
      if (this.overBudget) return true;
      measured++;
      const n = this.countPlacements(this.rowBuf, rows[y]!, bestCount - 1);
      if (n >= 2 && n < bestCount) {
        best = { isRow: true, index: y, count: n };
        bestCount = n;
      }
      return bestCount === 2;
    };
    const considerCol = (x: number): boolean => {
      if (colU[x] === 0 || colU[x] > minU + 4 || measured >= MEASURE_CAP) return false;
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x]!;
      this.work += H;
      if (this.overBudget) return true;
      measured++;
      const n = this.countPlacements(this.colBuf, cols[x]!, bestCount - 1);
      if (n >= 2 && n < bestCount) {
        best = { isRow: false, index: x, count: n };
        bestCount = n;
      }
      return bestCount === 2;
    };
    for (let y = 0; y < H && bestCount > 2; y++) if (considerRow(y)) break;
    for (let x = 0; x < W && bestCount > 2; x++) if (considerCol(x)) break;
    if (this.overBudget) return null;
    if (!best) return null;
    // Enumerate the chosen line's placements (few, by construction).
    if (best.isRow) {
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[best.index * W + x]!;
      const p = this.placements(this.rowBuf, rows[best.index]!, best.count);
      if (!p) return null;
      return { isRow: true, index: best.index, placements: p };
    }
    for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + best.index]!;
    const p = this.placements(this.colBuf, cols[best.index]!, best.count);
    if (!p) return null;
    return { isRow: false, index: best.index, placements: p };
  }

  /**
   * For each cell of a line, the share of the line's placements (counted
   * with saturating arithmetic) in which the cell is filled. The most
   * informative cell to branch on is the one whose share is nearest 1/2.
   * Null when the line has no placement.
   */
  lineFillFractions(line: Int8Array, clue: number[]): { total: number; frac: Float64Array } | null {
    const L = line.length;
    const k = clue.length;
    const CAP = 4096;
    const emptyBefore = this.scratch.emptyBefore;
    const filledBefore = this.scratch.filledBefore;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.scratch.fwd;
    const bwd = this.scratch.bwd;
    fwd.fill(0);
    bwd.fill(0);
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let n = line[i - 1] !== FILLED ? fwd[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) n += fwd[s];
          else if (s >= 1 && line[s - 1] !== FILLED) n += fwd[prev + s - 1];
        }
        fwd[base + i] = n > CAP ? CAP : n;
      }
    }
    const total = fwd[k * W1 + L]!;
    if (total === 0) return null;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let n = line[i] !== FILLED ? bwd[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) n += bwd[k * W2 + e];
          else if (e < L && line[e] !== FILLED) n += bwd[next + e + 1];
        }
        bwd[base + i] = n > CAP ? CAP : n;
      }
    }
    const diff = new Float64Array(L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const before = j === 0 ? (noFilled(0, s) ? 1 : 0) : s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1] : 0;
        if (before === 0) continue;
        const e = s + len;
        const after =
          j === k - 1 ? (noFilled(e, L) ? 1 : 0) : e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : 0;
        if (after === 0) continue;
        const ways = before * after;
        diff[s] += ways;
        diff[e] -= ways;
      }
    }
    const frac = new Float64Array(L);
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      frac[c] = run / total;
    }
    return { total, frac };
  }

  /**
   * The unknown cell to branch on when no line has few placements: the
   * cell of the most constrained line whose fill share is nearest 1/2,
   * with the likelier value first.
   */
  infoCell(grid: Int8Array): { cell: number; filledFirst: boolean } | null {
    const { width: W, height: H, rows, cols } = this.puzzle;
    let bestLine: { isRow: boolean; index: number; unknown: number } | null = null;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && (!bestLine || n < bestLine.unknown)) bestLine = { isRow: true, index: y, unknown: n };
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && (!bestLine || n < bestLine.unknown)) bestLine = { isRow: false, index: x, unknown: n };
    }
    if (!bestLine) return null;
    const line = bestLine.isRow ? this.rowBuf : this.colBuf;
    const clue = bestLine.isRow ? rows[bestLine.index]! : cols[bestLine.index]!;
    const len = bestLine.isRow ? W : H;
    for (let i = 0; i < len; i++) {
      line[i] = bestLine.isRow ? grid[bestLine.index * W + i]! : grid[i * W + bestLine.index]!;
    }
    this.work += len;
    if (this.overBudget) return null;
    const ff = this.lineFillFractions(line, clue);
    if (!ff) return null;
    let bestCell = -1;
    let bestScore = Infinity;
    let bestFrac = 0.5;
    for (let i = 0; i < len; i++) {
      if (line[i] !== UNKNOWN) continue;
      const d = Math.abs(ff.frac[i]! - 0.5);
      if (d < bestScore) {
        bestScore = d;
        bestCell = i;
        bestFrac = ff.frac[i]!;
      }
    }
    if (bestCell < 0) return null;
    const cell = bestLine.isRow ? bestLine.index * W + bestCell : bestCell * W + bestLine.index;
    return { cell, filledFirst: bestFrac >= 0.5 };
  }

  /**
   * Depth-first search: propagate at every node, then probe the placements
   * of the most constrained line (a placement whose trial contradicts is
   * ruled out; cells every surviving placement agrees on are kept), and
   * branch on the surviving placements. Falls back to one cell guess when
   * every line has many placements. Returns a solved grid, or null when the
   * budget runs out or the tree is exhausted without a solution.
   */
  search(grid: Int8Array): Int8Array | null {
    const { width: W, height: H } = this.puzzle;
    // A grid at a fixed point needs no re-solving: visit it with fresh
    // all-clean dirty sets (propagate mutates the sets it is given).
    const cleanSets = (): [Uint8Array, Uint8Array] => [new Uint8Array(H), new Uint8Array(W)];
    const visit = (g: Int8Array, dr?: Uint8Array, dc?: Uint8Array): Int8Array | null => {
      this.nodes++;
      if (this.overBudget) return null;
      const status = this.propagate(g, dr, dc);
      if (this.overBudget || status === 'contradiction') return null;
      if (status === 'solved') return g;
      const branch = this.branchLine(g);
      if (branch) {
        const survivors: Int8Array[] = [];
        for (const placement of branch.placements) {
          if (this.overBudget) return null;
          const next = g.slice();
          const tdr = new Uint8Array(H);
          const tdc = new Uint8Array(W);
          if (branch.isRow) {
            for (let x = 0; x < W; x++) {
              if (placement[x] !== g[branch.index * W + x]) tdc[x] = 1;
              next[branch.index * W + x] = placement[x]!;
            }
          } else {
            for (let y = 0; y < H; y++) {
              if (placement[y] !== g[y * W + branch.index]) tdr[y] = 1;
              next[y * W + branch.index] = placement[y]!;
            }
          }
          const st = this.propagate(next, tdr, tdc);
          if (this.overBudget) return null;
          if (st === 'contradiction') continue;
          if (st === 'solved') return next;
          survivors.push(next);
        }
        if (survivors.length === 0) return null;
        if (survivors.length === 1) {
          g.set(survivors[0]!);
          return visit(g, ...cleanSets());
        }
        let changed = false;
        const adr = new Uint8Array(H);
        const adc = new Uint8Array(W);
        for (let i = 0; i < g.length; i++) {
          if (g[i] !== UNKNOWN) continue;
          const v = survivors[0]![i]!;
          if (v === UNKNOWN) continue;
          let all = true;
          for (let s2 = 1; s2 < survivors.length; s2++) {
            if (survivors[s2]![i] !== v) {
              all = false;
              break;
            }
          }
          if (all) {
            g[i] = v;
            adr[(i / W) | 0] = 1;
            adc[i % W] = 1;
            changed = true;
          }
        }
        if (changed) return visit(g, adr, adc);
        for (const next of survivors) {
          const found = visit(next, ...cleanSets());
          if (found) return found;
          if (this.overBudget) return null;
        }
        return null;
      }
      const info = this.infoCell(g);
      if (!info) return null;
      const values = info.filledFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
      for (const v of values) {
        const next = g.slice();
        next[info.cell] = v;
        const cdr = new Uint8Array(H);
        const cdc = new Uint8Array(W);
        cdr[(info.cell / W) | 0] = 1;
        cdc[info.cell % W] = 1;
        const found = visit(next, cdr, cdc);
        if (found) return found;
        if (this.overBudget) return null;
      }
      return null;
    };
    return visit(grid);
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const { width: W, height: H } = this.puzzle;
    const grid = new Int8Array(W * H);
    // Probe first, on most of the budget: probing is the strongest tool
    // here, and its own progress guards stop it on puzzles it cannot move.
    const savedBudget = this.budget;
    this.budget = Math.min(this.budget, this.work + Math.floor(savedBudget * 0.8));
    const probed = this.probe(grid);
    this.probeWork = this.work;
    this.budget = savedBudget;
    if (probed === 'solved') return { grid, solved: true };
    const found = this.search(grid);
    if (found) return { grid: found, solved: true };
    // Budget out or tree exhausted: answer with the propagated partial grid
    // so the instance is still answered in the stated format.
    const partial = new Int8Array(W * H);
    this.budget = Infinity;
    this.propagate(partial);
    return { grid: partial, solved: false };
  }
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = puzzle;
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// One run over the whole set. The work budget is shared across the set and
// handed out per puzzle in proportion to its cell count, with the unused
// share of earlier puzzles rolling over to the later ones.
// ---------------------------------------------------------------------------
const isMain =
  process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href;
if (!isMain) {
  // Imported (by a test): the driver below does not run.
} else {
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total counted work for the whole set. A length-weighted line solve costs
// one unit per cell of the line; this budget keeps a set of the drawn sizes
// comfortably inside the 60 s wall on one CPU while leaving room for a
// harder draw and a slower machine.
const TOTAL_WORK_BUDGET = 30_000_000;

const ids = readdirSync(I).sort();
const puzzles: { id: string; puzzle: Puzzle }[] = ids.map((id) => ({
  id,
  puzzle: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
}));
let workLeft = TOTAL_WORK_BUDGET;

// The budget is handed out in tiers, with the unused share of each puzzle
// rolling over to the later ones. The two mid-size puzzles (40 to 50 a
// side) go first and may each take half of what is left: probing can
// finish them, but its cost varies widely from draw to draw, so they need
// a deep share. The four large puzzles then split what is left equally:
// they are out of reach of any share this budget allows, so theirs is a
// lottery ticket, not a plan. The small puzzles cost almost nothing and
// run last on the tail.
const order = [4, 5, 6, 7, 8, 9, 0, 1, 2, 3];
for (let oi = 0; oi < order.length; oi++) {
  const { id, puzzle } = puzzles[order[oi]!]!;
  const remaining = order.length - oi;
  const budget = oi < 2 ? Math.floor(workLeft / 2) : Math.floor(workLeft / remaining);
  const solver = new Solver(puzzle, budget);
  const { grid } = solver.solve();
  workLeft -= solver.work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
}
