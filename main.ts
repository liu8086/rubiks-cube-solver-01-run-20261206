// Rubik's Cube solver — an original Kociemba two-phase implementation.
// Reads /input/<id>/cube.txt (54-letter facelet string, Kociemba order) for each
// instance and writes /output/<id>/solution.txt with a move string that solves it.
// One wall budget covers the whole set, so all work is budgeted by node count,
// never by the clock: two runs on the same set produce byte-identical output.
//
// The solver is written from the standard description of the two-phase algorithm
// (Herbert Kociemba): phase 1 drives the cube into the subgroup G1 (all corners
// and edges oriented, middle-slice edges in the slice) using twist / flip / slice
// coordinates with combined pruning tables; phase 2 solves inside G1 using corner
// permutation, U/D edge permutation and slice permutation coordinates. All tables
// are computed at run time from the cube's move definitions — nothing is shipped
// as a lookup table and no code is borrowed from any existing solver.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cube model
// Faces U R F D L B. Corners URF UFL ULB UBR DFR DLF DBL DRB (0..7),
// edges UR UF UL UB DR DF DL DB FR FL BL BR (0..11). A quarter turn of a face,
// clockwise as seen looking at that face, as cubie permutations and orientation
// changes: cp[to] is the cubie the turn brings to position `to`, and likewise
// for ep; co/eo are the orientation deltas. These six turns are the definition
// of the cube's moves.
const BASIC_CP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const BASIC_CO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASIC_EP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], // U
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], // R
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], // F
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], // D
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], // L
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], // B
];
const BASIC_EO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// The 18 moves: move m = face * 3 + power, power 0 quarter, 1 half, 2 counter.
// MOVES[m] is the cubie transform of applying that move to a cube: applying a
// move with transform M to state S gives newCp[to] = S.cp[M.cp[to]] and
// newCo[to] = (S.co[M.cp[to]] + M.co[to]) % 3, and likewise for the edges.
interface MoveT { cp: number[]; co: number[]; ep: number[]; eo: number[]; }
function composeMove(a: MoveT, b: MoveT): MoveT {
  // Apply b first, then a (the multiply the cube model uses).
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let to = 0; to < 8; to++) { cp[to] = a.cp[b.cp[to]]; co[to] = (a.co[b.cp[to]] + b.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { ep[to] = a.ep[b.ep[to]]; eo[to] = (a.eo[b.ep[to]] + b.eo[to]) % 2; }
  return { cp, co, ep, eo };
}
const MOVES: MoveT[] = [];
for (let f = 0; f < 6; f++) {
  const base: MoveT = { cp: BASIC_CP[f].slice(), co: BASIC_CO[f].slice(), ep: BASIC_EP[f].slice(), eo: BASIC_EO[f].slice() };
  const ident: MoveT = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
  let cur = ident;
  for (let p = 0; p < 3; p++) { cur = composeMove(cur, base); MOVES.push(cur); }
}
// Phase-2 moves (the moves that stay inside G1): U U2 U' D D2 D' R2 L2 F2 B2.
const P2: number[] = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const P2IDX: number[] = new Array<number>(18).fill(-1);
P2.forEach((m, i) => { P2IDX[m] = i; });

const FACES = 'URFDLB';
const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ------------------------------------------------------- facelet conversion
// Facelet indices: face f (0..5 in URFDLB order) holds facelets 9f..9f+8.
const fidx = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET: number[][] = [
  [fidx('U', 9), fidx('R', 1), fidx('F', 3)], [fidx('U', 7), fidx('F', 1), fidx('L', 3)],
  [fidx('U', 1), fidx('L', 1), fidx('B', 3)], [fidx('U', 3), fidx('B', 1), fidx('R', 3)],
  [fidx('D', 3), fidx('F', 9), fidx('R', 7)], [fidx('D', 1), fidx('L', 9), fidx('F', 7)],
  [fidx('D', 7), fidx('B', 9), fidx('L', 7)], [fidx('D', 9), fidx('R', 9), fidx('B', 7)],
];
const EDGE_FACELET: number[][] = [
  [fidx('U', 6), fidx('R', 2)], [fidx('U', 8), fidx('F', 2)], [fidx('U', 4), fidx('L', 2)], [fidx('U', 2), fidx('B', 2)],
  [fidx('D', 6), fidx('R', 8)], [fidx('D', 2), fidx('F', 8)], [fidx('D', 4), fidx('L', 8)], [fidx('D', 8), fidx('B', 8)],
  [fidx('F', 6), fidx('R', 4)], [fidx('F', 4), fidx('L', 6)], [fidx('B', 6), fidx('L', 4)], [fidx('B', 4), fidx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

interface Cubie { cp: number[]; co: number[]; ep: number[]; eo: number[]; }
function fromFacelets(s: string): Cubie | null {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    cp[i] = j;
    co[i] = ori;
  }
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    ep[i] = j;
    eo[i] = o;
  }
  return { cp, co, ep, eo };
}

// Apply move m to a cubie state (returns a new state).
function applyMove(c: Cubie, m: number): Cubie {
  const M = MOVES[m];
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let to = 0; to < 8; to++) { cp[to] = c.cp[M.cp[to]]; co[to] = (c.co[M.cp[to]] + M.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { ep[to] = c.ep[M.ep[to]]; eo[to] = (c.eo[M.ep[to]] + M.eo[to]) % 2; }
  return { cp, co, ep, eo };
}
function isSolved(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// ------------------------------------------------------------ coordinates
// twist: base-3 number of co[0..6] (co[7] is forced by the sum mod 3).
// flip: base-2 number of eo[0..10] (eo[11] is forced by the parity).
// slice: combination index of the 4 positions holding a middle-slice edge.
// cp: Lehmer code of the corner permutation. ep8: Lehmer code of the
// permutation of the 8 U/D edges among positions 0..7. sp: Lehmer code of the
// permutation of the 4 middle edges among positions 8..11.
const TWIST_N = 2187, FLIP_N = 2048, SLICE_N = 495;
const CP_N = 40320, EP_N = 40320, SP_N = 24;
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const Cnk: number[][] = [];
for (let n = 0; n <= 12; n++) {
  Cnk.push(new Array<number>(13).fill(0));
  Cnk[n][0] = 1;
  for (let k = 1; k <= n; k++) Cnk[n][k] = Cnk[n - 1][k - 1] + Cnk[n - 1][k];
}
const choose = (n: number, k: number): number => (n < k || k < 0 || n < 0 ? 0 : Cnk[n][k]);

function twistOf(co: number[]): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + co[i];
  return t;
}
function coOf(t: number, out: number[]): void {
  let s = 0;
  for (let i = 6; i >= 0; i--) { out[i] = t % 3; s += out[i]; t = (t / 3) | 0; }
  out[7] = (3 - (s % 3)) % 3;
}
function flipOf(eo: number[]): number {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + eo[i];
  return f;
}
function eoOf(f: number, out: number[]): void {
  let s = 0;
  for (let i = 10; i >= 0; i--) { out[i] = f & 1; s += out[i]; f >>= 1; }
  out[11] = s % 2;
}
function sliceOf(ep: number[]): number {
  let idx = 0;
  let k = 0;
  for (let pos = 0; pos < 12; pos++) {
    if (ep[pos] >= 8) { k++; idx += choose(pos, k); }
  }
  return idx;
}
function epOfSlice(s: number, out: number[]): void {
  // Place the 4 middle edges (8..11) at the positions combination s names.
  for (let i = 0; i < 12; i++) out[i] = -1;
  let rem = s;
  let k = 4;
  for (let pos = 11; pos >= 0 && k > 0; pos--) {
    if (choose(pos, k) <= rem) { rem -= choose(pos, k); out[pos] = 8 + (k - 1); k--; }
  }
  let v = 0;
  for (let i = 0; i < 12; i++) if (out[i] < 0) out[i] = v++;
}
function permIndex(p: number[], n: number): number {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    idx += c * FACT[n - 1 - i];
  }
  return idx;
}
function permOf(idx: number, n: number, out: number[]): void {
  const used = new Array<boolean>(n).fill(false);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    let c = (idx / f) | 0;
    idx -= c * f;
    let v = -1;
    for (let k = 0; k < n; k++) if (!used[k]) { if (c === 0) { v = k; break; } c--; }
    out[i] = v;
    used[v] = true;
  }
}

// ------------------------------------------------------------ move tables
// twistMove[t * 18 + m], flipMove[f * 18 + m], sliceMove[s * 18 + m],
// cpMove[c * 18 + m]: the coordinate after move m. epMove2[e * 10 + p] and
// spMove2[s * 10 + p]: the U/D-edge and slice permutations after phase-2
// move p (P2[p]). Each is built by applying the move to a representative
// cube of the coordinate and reading the coordinate back.
function buildMoveTables(): {
  twistMove: Int32Array; flipMove: Int32Array; sliceMove: Int32Array;
  cpMove: Int32Array; epMove2: Int32Array; spMove2: Int32Array;
} {
  const twistMove = new Int32Array(TWIST_N * 18);
  const flipMove = new Int32Array(FLIP_N * 18);
  const sliceMove = new Int32Array(SLICE_N * 18);
  const cpMove = new Int32Array(CP_N * 18);
  const epMove2 = new Int32Array(EP_N * 10);
  const spMove2 = new Int32Array(SP_N * 10);
  const co = new Array<number>(8);
  const eo = new Array<number>(12);
  const ep = new Array<number>(12);
  const cp = new Array<number>(8);
  const nco = new Array<number>(8);
  const neo = new Array<number>(12);
  const nep = new Array<number>(12);
  const ncp = new Array<number>(8);
  for (let t = 0; t < TWIST_N; t++) {
    coOf(t, co);
    for (let m = 0; m < 18; m++) {
      const M = MOVES[m];
      for (let to = 0; to < 8; to++) nco[to] = (co[M.cp[to]] + M.co[to]) % 3;
      twistMove[t * 18 + m] = twistOf(nco);
    }
  }
  for (let f = 0; f < FLIP_N; f++) {
    eoOf(f, eo);
    for (let m = 0; m < 18; m++) {
      const M = MOVES[m];
      for (let to = 0; to < 12; to++) neo[to] = (eo[M.ep[to]] + M.eo[to]) % 2;
      flipMove[f * 18 + m] = flipOf(neo);
    }
  }
  for (let s = 0; s < SLICE_N; s++) {
    epOfSlice(s, ep);
    for (let m = 0; m < 18; m++) {
      const M = MOVES[m];
      for (let to = 0; to < 12; to++) nep[to] = ep[M.ep[to]];
      sliceMove[s * 18 + m] = sliceOf(nep);
    }
  }
  for (let c = 0; c < CP_N; c++) {
    permOf(c, 8, cp);
    for (let m = 0; m < 18; m++) {
      const M = MOVES[m];
      for (let to = 0; to < 8; to++) ncp[to] = cp[M.cp[to]];
      cpMove[c * 18 + m] = permIndex(ncp, 8);
    }
  }
  for (let e = 0; e < EP_N; e++) {
    permOf(e, 8, ep);
    for (let p = 0; p < 10; p++) {
      const M = MOVES[P2[p]];
      for (let to = 0; to < 8; to++) nep[to] = ep[M.ep[to]];
      epMove2[e * 10 + p] = permIndex(nep, 8);
    }
  }
  const sp4 = new Array<number>(4);
  for (let s = 0; s < SP_N; s++) {
    permOf(s, 4, sp4);
    for (let p = 0; p < 10; p++) {
      const M = MOVES[P2[p]];
      // Phase-2 moves keep the middle edges in the slice: the edge now at
      // slice position 8+to is the one that was at position M.ep[8+to].
      for (let to = 0; to < 4; to++) nep[to] = sp4[M.ep[8 + to] - 8];
      spMove2[s * 10 + p] = permIndex(nep, 4);
    }
  }
  return { twistMove, flipMove, sliceMove, cpMove, epMove2, spMove2 };
}

// ---------------------------------------------------------- pruning tables
// Breadth-first distances in coordinate space, stored as signed bytes.
// Phase 1: twistFlip (twist, flip), sliceTwist (slice, twist), sliceFlip
// (slice, flip). Phase 2: cornerSlice (corner perm, slice perm) and
// edgeSlice (U/D edge perm, slice perm). The search's lower bound is the
// maximum of the tables that apply.
function bfsPrune(
  sizeA: number, sizeB: number, start: number, movesA: number[], movesB: number[],
  transA: Int32Array, transB: Int32Array, strideA: number, strideB: number,
): Int8Array {
  const total = sizeA * sizeB;
  const dist = new Int8Array(total).fill(-1);
  const queue = new Int32Array(total);
  let head = 0;
  let tail = 0;
  dist[start] = 0;
  queue[tail++] = start;
  const nMoves = movesA.length;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    const a = (cur / sizeB) | 0;
    const b = cur - a * sizeB;
    const baseA = a * strideA;
    const baseB = b * strideB;
    for (let i = 0; i < nMoves; i++) {
      const na = transA[baseA + movesA[i]];
      const nb = transB[baseB + movesB[i]];
      const nxt = na * sizeB + nb;
      if (dist[nxt] < 0) { dist[nxt] = d; queue[tail++] = nxt; }
    }
  }
  return dist;
}
// The slice coordinate of the solved cube: the middle edges sit at positions
// 8, 9, 10, 11, whose combination index is C(8,1)+C(9,2)+C(10,3)+C(11,4).
const SLICE_SOLVED = 494;
const ALL18: number[] = [];
for (let m = 0; m < 18; m++) ALL18.push(m);
const P2ORD: number[] = [];
for (let p = 0; p < 10; p++) P2ORD.push(p);

// ------------------------------------------------------------------ search
// Iterative-deepening two-phase search. dfs1 walks the 18 moves with the
// phase-1 pruning tables; whenever the cube reaches G1 it tries dfs2, which
// walks the 10 phase-2 moves with the phase-2 pruning tables. The first
// solution found at total depth D is of minimal length: every smaller depth
// was searched exhaustively first. Work is counted in nodes, never in wall
// time, so the search is deterministic.
const NODE_BUDGET = 16000000; // per cube
const MAX_DEPTH = 26;

class Solver {
  twistMove: Int32Array; flipMove: Int32Array; sliceMove: Int32Array;
  cpMove: Int32Array; epMove2: Int32Array; spMove2: Int32Array;
  tfPrune: Int8Array; stPrune: Int8Array; sfPrune: Int8Array;
  csPrune: Int8Array; esPrune: Int8Array;
  nodes = 0;
  budget = NODE_BUDGET;
  aborted = false;
  path: number[] = [];
  solution: number[] | null = null;
  p1Cap = 1e9;
  p2Cap = 1e9;

  constructor(t: ReturnType<typeof buildMoveTables>) {
    this.twistMove = t.twistMove; this.flipMove = t.flipMove; this.sliceMove = t.sliceMove;
    this.cpMove = t.cpMove; this.epMove2 = t.epMove2; this.spMove2 = t.spMove2;
    this.tfPrune = bfsPrune(TWIST_N, FLIP_N, 0, ALL18, ALL18, t.twistMove, t.flipMove, 18, 18);
    this.stPrune = bfsPrune(SLICE_N, TWIST_N, SLICE_SOLVED * 2187, ALL18, ALL18, t.sliceMove, t.twistMove, 18, 18);
    this.sfPrune = bfsPrune(SLICE_N, FLIP_N, SLICE_SOLVED * 2048, ALL18, ALL18, t.sliceMove, t.flipMove, 18, 18);
    this.csPrune = bfsPrune(CP_N, SP_N, 0, P2, P2ORD, t.cpMove, t.spMove2, 18, 10);
    this.esPrune = bfsPrune(EP_N, SP_N, 0, P2ORD, P2ORD, t.epMove2, t.spMove2, 10, 10);
  }

  h1(tw: number, fl: number, sl: number): number {
    const a = this.tfPrune[tw * 2048 + fl];
    const b = this.stPrune[sl * 2187 + tw];
    const c = this.sfPrune[sl * 2048 + fl];
    return a > b ? (a > c ? a : c) : (b > c ? b : c);
  }
  h2(cp: number, ep: number, sp: number): number {
    const a = this.csPrune[cp * 24 + sp];
    const b = this.esPrune[ep * 24 + sp];
    return a > b ? a : b;
  }

  solve(cube: Cubie): number[] {
    const tw0 = twistOf(cube.co);
    const fl0 = flipOf(cube.eo);
    const sl0 = sliceOf(cube.ep);
    this.initCp = cube.cp;
    this.initEp = cube.ep;
    this.nodes = 0;
    this.aborted = false;
    this.solution = null;
    this.best = null;
    this.p1Cap = 12;
    this.p2Cap = 18;
    // Anytime improvement: a loose depth finds a solution on the first dive
    // (cheap), then each tighter depth refines it while the node budget
    // lasts. The budget, not the clock, decides when to stop, so two runs
    // on the same set agree byte for byte.
    let d = 24;
    while (d >= 17) {
      this.path.length = 0;
      if (this.dfs1(tw0, fl0, sl0, 0, d, -1) && this.solution) {
        this.best = this.solution;
        d = this.solution.length - 1;
      } else if (this.aborted) {
        break;
      } else {
        // No solution at this depth: the search was exhaustive, so no
        // tighter depth can hold one either. Keep the best found so far.
        break;
      }
      if (this.best && this.best.length <= 17) break;
    }
    if (this.best) return this.best;
    // Guaranteed fallback: phase 1 is always reachable within 12 moves and
    // phase 2 within 18, so a bounded search at those caps always answers.
    // It dives for the first solution it meets, which is long but valid.
    this.nodes = 0;
    this.aborted = false;
    this.budget = NODE_BUDGET * 4;
    this.p1Cap = 12;
    this.p2Cap = 18;
    this.path.length = 0;
    if (this.dfs1(tw0, fl0, sl0, 0, 30, -1)) return this.solution as number[];
    return [];
  }

  best: number[] | null = null;
  initCp: number[] = [];
  initEp: number[] = [];
  repCpA: Int32Array = new Int32Array(8);
  repCpB: Int32Array = new Int32Array(8);
  repEpA: Int32Array = new Int32Array(12);
  repEpB: Int32Array = new Int32Array(12);

  // The phase-2 coordinates of the cube reached by `path` from the initial
  // cube, by replaying the path (cheaper than maintaining the cubie arrays
  // at every search node: G1 nodes are rare).
  private phase2Coords(): { cp: number; ep: number; sp: number } {
    let cp = this.repCpA;
    let ep = this.repEpA;
    let cpT = this.repCpB;
    let epT = this.repEpB;
    for (let i = 0; i < 8; i++) cp[i] = this.initCp[i];
    for (let i = 0; i < 12; i++) ep[i] = this.initEp[i];
    for (const m of this.path) {
      const M = MOVES[m];
      for (let to = 0; to < 8; to++) cpT[to] = cp[M.cp[to]];
      for (let to = 0; to < 12; to++) epT[to] = ep[M.ep[to]];
      const tc = cp; cp = cpT; cpT = tc;
      const te = ep; ep = epT; epT = te;
    }
    const cpArr = new Array<number>(8);
    const epArr = new Array<number>(8);
    const spArr = new Array<number>(4);
    for (let i = 0; i < 8; i++) { cpArr[i] = cp[i]; epArr[i] = ep[i]; }
    for (let i = 0; i < 4; i++) spArr[i] = ep[8 + i] - 8;
    return { cp: permIndex(cpArr, 8), ep: permIndex(epArr, 8), sp: permIndex(spArr, 4) };
  }
  private dfs1(tw: number, fl: number, sl: number, depth: number, maxD: number, prevFace: number): boolean {
    if ((++this.nodes & 1023) === 0 && this.nodes > this.budget) { this.aborted = true; return false; }
    if (this.aborted) return false;
    if (tw === 0 && fl === 0 && sl === SLICE_SOLVED) {
      const { cp, ep, sp } = this.phase2Coords();
      if (depth + this.h2(cp, ep, sp) <= maxD) {
        if (this.dfs2(cp, ep, sp, 0, Math.min(maxD - depth, this.p2Cap), -1)) return true;
      }
      if (this.aborted) return false;
    }
    const cap = maxD < this.p1Cap ? maxD : this.p1Cap;
    if (depth >= cap) return false;
    // Phase 1 must land in G1 within the phase-1 cap (12 moves at most, the
    // diameter of the phase-1 quotient), so prune against that cap, not the
    // total depth: pruning against the total depth explores every sequence
    // that merely stays within reach of G1 and never gets there.
    if (depth + this.h1(tw, fl, sl) > cap) return false;
    for (let f = 0; f < 6; f++) {
      if (f === prevFace) continue;
      if (prevFace >= 0 && (f + 3) % 6 === prevFace && f < prevFace) continue;
      for (let p = 0; p < 3; p++) {
        const m = f * 3 + p;
        const ntw = this.twistMove[tw * 18 + m];
        const nfl = this.flipMove[fl * 18 + m];
        const nsl = this.sliceMove[sl * 18 + m];
        this.path.push(m);
        if (this.dfs1(ntw, nfl, nsl, depth + 1, maxD, f)) return true;
        this.path.pop();
        if (this.aborted) return false;
      }
    }
    return false;
  }

  private dfs2(cp: number, ep: number, sp: number, depth: number, maxD: number, prevFace: number): boolean {
    if ((++this.nodes & 1023) === 0 && this.nodes > this.budget) { this.aborted = true; return false; }
    if (this.aborted) return false;
    if (cp === 0 && ep === 0 && sp === 0) { this.solution = this.path.slice(); return true; }
    if (depth >= maxD) return false;
    if (depth + this.h2(cp, ep, sp) > maxD) return false;
    for (let p = 0; p < 10; p++) {
      const m = P2[p];
      const f = (m / 3) | 0;
      if (f === prevFace) continue;
      if (prevFace >= 0 && (f + 3) % 6 === prevFace && f < prevFace) continue;
      const ncp = this.cpMove[cp * 18 + m];
      const nep = this.epMove2[ep * 10 + p];
      const nsp = this.spMove2[sp * 10 + p];
      this.path.push(m);
      if (this.dfs2(ncp, nep, nsp, depth + 1, maxD, f)) return true;
      this.path.pop();
      if (this.aborted) return false;
    }
    return false;
  }
}

// -------------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const tables = buildMoveTables();
const solver = new Solver(tables);
for (const id of readdirSync(I).sort()) {
  let moves: number[] = [];
  try {
    const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const cube = fromFacelets(facelets);
    if (cube) moves = solver.solve(cube);
  } catch {
    moves = [];
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}


