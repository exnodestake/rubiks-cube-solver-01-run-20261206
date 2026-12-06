// Rubik's Cube solver for rubiks-cube-solver-01-run-20261129.
//
// Written from scratch: Herbert Kociemba's two-phase algorithm, implemented
// here in my own code. Phase 1 drives the cube into the subgroup
// <U, D, R2, F2, L2, B2> (edges and corners oriented, UD-slice edges in the
// slice); phase 2 solves inside that subgroup. Both phases search by
// iterative deepening over node budgets that are FIXED constants, never the
// wall clock, so two runs write byte-identical output.
//
// Budgeting: for each cube we first find a solution of at most 20 moves,
// then spend fixed node budgets trying 19, 18, ... moves, keeping the best.
// The whole run is bounded by fixed node counts, so it is deterministic and
// stays far inside the 60 second wall.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cube model
// Faces in Kociemba order. Corners URF UFL ULB UBR DFR DLF DBL DRB (0..7),
// edges UR UF UL UB DR DF DL DB FR FL BL BR (0..11).
const FACES = 'URFDLB';

// The six clockwise quarter turns as cubie permutations. For a move,
// newCp[to] = oldCp[cp[to]] and newCo[to] = (oldCo[cp[to]] + co[to]) % 3,
// and likewise for the edges. These are the standard face-turn definitions.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

/** A cube as four plain arrays. */
function freshCube() {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}

/** Applies one basic face turn (0..5) to the cube, in place. */
function turnFace(c, f) {
  const m = BASIC[f];
  const cp = new Array(8);
  const co = new Array(8);
  for (let to = 0; to < 8; to++) {
    const from = m.cp[to];
    cp[to] = c.cp[from];
    co[to] = (c.co[from] + m.co[to]) % 3;
  }
  const ep = new Array(12);
  const eo = new Array(12);
  for (let to = 0; to < 12; to++) {
    const from = m.ep[to];
    ep[to] = c.ep[from];
    eo[to] = (c.eo[from] + m.eo[to]) % 2;
  }
  c.cp = cp; c.co = co; c.ep = ep; c.eo = eo;
  return c;
}

/** Applies move number m (face*3 + power: 0 quarter, 1 half, 2 counter-quarter). */
function turn(c, m) {
  const f = (m / 3) | 0;
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) turnFace(c, f);
  return c;
}

function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// Facelet positions of each corner / edge (Kociemba order U R F D L B).
const faceIndex = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [faceIndex('U', 9), faceIndex('R', 1), faceIndex('F', 3)],
  [faceIndex('U', 7), faceIndex('F', 1), faceIndex('L', 3)],
  [faceIndex('U', 1), faceIndex('L', 1), faceIndex('B', 3)],
  [faceIndex('U', 3), faceIndex('B', 1), faceIndex('R', 3)],
  [faceIndex('D', 3), faceIndex('F', 9), faceIndex('R', 7)],
  [faceIndex('D', 1), faceIndex('L', 9), faceIndex('F', 7)],
  [faceIndex('D', 7), faceIndex('B', 9), faceIndex('L', 7)],
  [faceIndex('D', 9), faceIndex('R', 9), faceIndex('B', 7)],
];
const EDGE_FACELET = [
  [faceIndex('U', 6), faceIndex('R', 2)], [faceIndex('U', 8), faceIndex('F', 2)],
  [faceIndex('U', 4), faceIndex('L', 2)], [faceIndex('U', 2), faceIndex('B', 2)],
  [faceIndex('D', 6), faceIndex('R', 8)], [faceIndex('D', 2), faceIndex('F', 8)],
  [faceIndex('D', 4), faceIndex('L', 8)], [faceIndex('D', 8), faceIndex('B', 8)],
  [faceIndex('F', 6), faceIndex('R', 4)], [faceIndex('F', 4), faceIndex('L', 6)],
  [faceIndex('B', 6), faceIndex('L', 4)], [faceIndex('B', 4), faceIndex('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

/** The cube a 54-letter facelet string names, or null when it names none. */
function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = freshCube();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set();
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
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return c;
}

// ---------------------------------------------------------------- combinatorics
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800];
function binom(n, k) {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}

// A permutation coordinate tracks k cubies (ids lo..hi) among n positions.
// index = comb * k! + lehmer, where comb is the colex rank of the sorted
// positions of the tracked cubies and lehmer is the Lehmer code of their
// order. `get` reads it off a perm array; `set` writes it (other slots -1).
function permGet(perm, lo, hi, n) {
  const k = hi - lo + 1;
  const pos = [];
  const ids = [];
  for (let p = 0; p < n; p++) {
    const v = perm[p];
    if (v >= lo && v <= hi) {
      pos.push(p);
      ids.push(v);
    }
  }
  let comb = 0;
  for (let i = 0; i < k; i++) comb += binom(pos[i], i + 1);
  let leh = 0;
  for (let i = 0; i < k; i++) {
    let cnt = 0;
    for (let j = i + 1; j < k; j++) if (ids[j] < ids[i]) cnt++;
    leh += cnt * FACT[k - 1 - i];
  }
  return comb * FACT[k] + leh;
}

function permSet(perm, lo, hi, n, index) {
  const k = hi - lo + 1;
  const leh = index % FACT[k];
  let rem = (index / FACT[k]) | 0;
  const pos = new Array(k);
  for (let i = k - 1; i >= 0; i--) {
    let p = i;
    while (binom(p + 1, i + 1) <= rem) p++;
    pos[i] = p;
    rem -= binom(p, i + 1);
  }
  const avail = [];
  for (let v = lo; v <= hi; v++) avail.push(v);
  const ids = new Array(k);
  let r = leh;
  for (let i = 0; i < k; i++) {
    const f = FACT[k - 1 - i];
    const c = (r / f) | 0;
    r -= c * f;
    ids[i] = avail.splice(c, 1)[0];
  }
  for (let p = 0; p < n; p++) perm[p] = -1;
  for (let i = 0; i < k; i++) perm[pos[i]] = ids[i];
}

// ---------------------------------------------------------------- coordinates
// twist: base-3 number of co[0..6] (2187). flip: base-2 of eo[0..10] (2048).
function twistGet(c) {
  let v = 0;
  for (let i = 0; i <= 6; i++) v = 3 * v + c.co[i];
  return v;
}
function twistSet(c, v) {
  let parity = 0;
  for (let i = 6; i >= 0; i--) {
    c.co[i] = v % 3;
    parity += c.co[i];
    v = (v / 3) | 0;
  }
  c.co[7] = (3 - (parity % 3)) % 3;
}
function flipGet(c) {
  let v = 0;
  for (let i = 0; i <= 10; i++) v = 2 * v + c.eo[i];
  return v;
}
function flipSet(c, v) {
  let parity = 0;
  for (let i = 10; i >= 0; i--) {
    c.eo[i] = v % 2;
    parity += c.eo[i];
    v = (v / 2) | 0;
  }
  c.eo[11] = (2 - (parity % 2)) % 2;
}

// Permutation coordinates (sizes: FRtoBR 11880, URFtoDLF 20160, URtoDF 20160,
// URtoUL 1320, UBtoDF 1320). FRtoBR's combination part is the slice: which
// 4 of the 12 edge positions hold the UD-slice edges (495 values); its low
// part (index % 24) is the order of those four edges.
const frtobrGet = (c) => permGet(c.ep, 8, 11, 12);
const frtobrSet = (c, v) => permSet(c.ep, 8, 11, 12, v);
const urftodlfGet = (c) => permGet(c.cp, 0, 5, 8);
const urftodlfSet = (c, v) => permSet(c.cp, 0, 5, 8, v);
const urtodfGet = (c) => permGet(c.ep, 0, 5, 12);
const urtodfSet = (c, v) => permSet(c.ep, 0, 5, 12, v);
const urtoulGet = (c) => permGet(c.ep, 0, 2, 12);
const urtoulSet = (c, v) => permSet(c.ep, 0, 2, 12, v);
const ubtodfGet = (c) => permGet(c.ep, 3, 5, 12);
const ubtodfSet = (c, v) => permSet(c.ep, 3, 5, 12, v);

/** Parity (0 even, 1 odd) of the corner permutation. */
function cornerParity(c) {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (c.cp[j] > c.cp[i]) s++;
  return s % 2;
}

// ---------------------------------------------------------------- tables
const N_TWIST = 2187;
const N_FLIP = 2048;
const N_FRTOBR = 11880;
const N_SLICE = 495; // combination part of FRtoBR
const N_SLICE_PERM = 24; // order part of FRtoBR; in phase 2 the slice edges
// sit at positions 8..11, whose combination rank is 494, so a phase-2
// FRtoBR index is 494*24 + perm.
const SLICE_HOME = 494;
const N_URFTODLF = 20160;
const N_URTODF = 20160;
const N_URTOUL = 1320;
const N_UBTODF = 1320;

/** Phase 2's moves: U, U2, U', R2, F2, D, D2, D', L2, B2. */
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];

/** Moves allowed after a move of face `last` (6 = none yet): never the same
 * face twice running, and opposite faces only in the order U D, R L, F B,
 * which keeps each commuting pair in one order and avoids duplicate paths. */
function allowedAfter(last, moves) {
  const out = [];
  for (const m of moves) {
    const f = (m / 3) | 0;
    if (last !== 6 && (f === last || f === last - 3)) continue;
    out.push(m);
  }
  return out;
}
const ALL_MOVES = Array.from({ length: 18 }, (_, m) => m);
const NEXT1 = Array.from({ length: 7 }, (_, last) => allowedAfter(last, ALL_MOVES));
const NEXT2 = Array.from({ length: 7 }, (_, last) => allowedAfter(last, MOVES2));

const T = {};

function buildMoveTable(size, get, set, corners) {
  const table = new Int32Array(size * 18);
  const cube = freshCube();
  for (let i = 0; i < size; i++) {
    set(cube, i);
    for (let f = 0; f < 6; f++) {
      for (let p = 0; p < 3; p++) {
        if (corners) {
          const m = BASIC[f];
          const cp = new Array(8);
          const co = new Array(8);
          for (let to = 0; to < 8; to++) {
            const from = m.cp[to];
            cp[to] = cube.cp[from];
            co[to] = (cube.co[from] + m.co[to]) % 3;
          }
          cube.cp = cp;
          cube.co = co;
        } else {
          const m = BASIC[f];
          const ep = new Array(12);
          const eo = new Array(12);
          for (let to = 0; to < 12; to++) {
            const from = m.ep[to];
            ep[to] = cube.ep[from];
            eo[to] = (cube.eo[from] + m.eo[to]) % 2;
          }
          cube.ep = ep;
          cube.eo = eo;
        }
        table[i * 18 + f * 3 + p] = get(cube);
      }
      // One more quarter turn restores the face, so the next face starts clean.
      if (corners) {
        const m = BASIC[f];
        const cp = new Array(8);
        const co = new Array(8);
        for (let to = 0; to < 8; to++) {
          const from = m.cp[to];
          cp[to] = cube.cp[from];
          co[to] = (cube.co[from] + m.co[to]) % 3;
        }
        cube.cp = cp;
        cube.co = co;
      } else {
        const m = BASIC[f];
        const ep = new Array(12);
        const eo = new Array(12);
        for (let to = 0; to < 12; to++) {
          const from = m.ep[to];
          ep[to] = cube.ep[from];
          eo[to] = (cube.eo[from] + m.eo[to]) % 2;
        }
        cube.ep = ep;
        cube.eo = eo;
      }
    }
  }
  return table;
}

/** Breadth-first pruning table: t[i] = moves from i to `start` under `next`.
 * `start` is the solved state's index: 0 except for the slice tables, where
 * the solved slice combination is 494 (positions 8..11), not 0. */
function buildPruneTable(size, moves, next, start = 0) {
  const t = new Uint8Array(size).fill(255);
  t[start] = 0;
  let frontier = [start];
  let depth = 0;
  while (frontier.length > 0) {
    const nxt = [];
    depth++;
    for (const i of frontier) {
      for (const m of moves) {
        const j = next(i, m);
        if (t[j] === 255) {
          t[j] = depth;
          nxt.push(j);
        }
      }
    }
    frontier = nxt;
  }
  return t;
}

function initTables() {
  if (T.ready) return;
  T.twist = buildMoveTable(N_TWIST, twistGet, twistSet, true);
  T.flip = buildMoveTable(N_FLIP, flipGet, flipSet, false);
  T.frtobr = buildMoveTable(N_FRTOBR, frtobrGet, frtobrSet, false);
  T.urftodlf = buildMoveTable(N_URFTODLF, urftodlfGet, urftodlfSet, true);
  T.urtodf = buildMoveTable(N_URTODF, urtodfGet, urtodfSet, false);
  T.urtoul = buildMoveTable(N_URTOUL, urtoulGet, urtoulSet, false);
  T.ubtodf = buildMoveTable(N_UBTODF, ubtodfGet, ubtodfSet, false);
  // Merge: URtoDF from the two halves. Inside phase 1's subgroup the edges
  // 0..5 sit in positions 0..7, so each half index is below 336 there.
  T.merge = new Int32Array(336 * 336);
  const a = freshCube();
  const b = freshCube();
  for (let x = 0; x < 336; x++) {
    for (let y = 0; y < 336; y++) {
      urtoulSet(a, x);
      ubtodfSet(b, y);
      let bad = false;
      for (let i = 0; i < 8; i++) {
        if (a.ep[i] !== -1) {
          if (b.ep[i] !== -1) {
            bad = true;
            break;
          }
          b.ep[i] = a.ep[i];
        }
      }
      T.merge[x * 336 + y] = bad ? -1 : urtodfGet(b);
    }
  }
  const sliceOf = (fr) => (fr / N_SLICE_PERM) | 0;
  T.sliceTwist = buildPruneTable(N_SLICE * N_TWIST, ALL_MOVES, (i, m) => {
    const slice = i % N_SLICE;
    const twist = (i / N_SLICE) | 0;
    return T.twist[twist * 18 + m] * N_SLICE + sliceOf(T.frtobr[slice * N_SLICE_PERM * 18 + m]);
  }, SLICE_HOME);
  T.sliceFlip = buildPruneTable(N_SLICE * N_FLIP, ALL_MOVES, (i, m) => {
    const slice = i % N_SLICE;
    const flip = (i / N_SLICE) | 0;
    return T.flip[flip * 18 + m] * N_SLICE + sliceOf(T.frtobr[slice * N_SLICE_PERM * 18 + m]);
  }, SLICE_HOME);
  // Phase 2 pruning, indexed ((coord * 24 + slicePerm) * 2 + parity).
  // A quarter turn flips corner parity, a half turn does not.
  const parAfter = (p, m) => (m % 3 === 1 ? p : p ^ 1);
  T.p2Corners = buildPruneTable(N_URFTODLF * N_SLICE_PERM * 2, MOVES2, (i, m) => {
    const parity = i % 2;
    const slice = ((i / 2) | 0) % N_SLICE_PERM;
    const c = (i / 2 / N_SLICE_PERM) | 0;
    const fr = T.frtobr[(SLICE_HOME * N_SLICE_PERM + slice) * 18 + m];
    return (T.urftodlf[c * 18 + m] * N_SLICE_PERM + (fr % N_SLICE_PERM)) * 2 + parAfter(parity, m);
  });
  T.p2Edges = buildPruneTable(N_URTODF * N_SLICE_PERM * 2, MOVES2, (i, m) => {
    const parity = i % 2;
    const slice = ((i / 2) | 0) % N_SLICE_PERM;
    const c = (i / 2 / N_SLICE_PERM) | 0;
    const fr = T.frtobr[(SLICE_HOME * N_SLICE_PERM + slice) * 18 + m];
    return (T.urtodf[c * 18 + m] * N_SLICE_PERM + (fr % N_SLICE_PERM)) * 2 + parAfter(parity, m);
  });
  // Combined twist+flip phase-1 pruning: exact distance of the (twist,flip)
  // pair, ignoring the slice. Strictly stronger than either alone.
  T.twistFlip = new Uint8Array(N_TWIST * N_FLIP).fill(255);
  T.twistFlip[0] = 0;
  {
    const q = new Int32Array(N_TWIST * N_FLIP);
    let qh = 0, qt = 1;
    q[0] = 0;
    let depth = 0;
    while (qh < qt) {
      const end = qt;
      depth++;
      for (; qh < end; qh++) {
        const i = q[qh];
        const tw = (i / N_FLIP) | 0;
        const fl = i % N_FLIP;
        for (let m = 0; m < 18; m++) {
          const j = T.twist[tw * 18 + m] * N_FLIP + T.flip[fl * 18 + m];
          if (T.twistFlip[j] === 255) {
            T.twistFlip[j] = depth;
            q[qt++] = j;
          }
        }
      }
    }
  }
  T.ready = true;
}

// ---------------------------------------------------------------- the search
const dist1 = (flip, twist, slice) => { const a = T.sliceFlip[flip * N_SLICE + slice]; const b = T.sliceTwist[twist * N_SLICE + slice]; const c = T.twistFlip[twist * N_FLIP + flip]; return a > b ? (a > c ? a : c) : (b > c ? b : c); };
const dist2 = (urtodf, urftodlf, slicePerm, parity) => { const a = T.p2Edges[(urtodf * N_SLICE_PERM + slicePerm) * 2 + parity]; const b = T.p2Corners[(urftodlf * N_SLICE_PERM + slicePerm) * 2 + parity]; return a > b ? a : b; };

/**
 * First solution of `cube` with at most maxLen moves, or null. The search
 * counts nodes against `nodeLimit` and stops there: deterministic.
 */
function searchFirst(cube, maxLen, nodeLimit) {
  const flip0 = flipGet(cube);
  const twist0 = twistGet(cube);
  const frtobr0 = frtobrGet(cube);
  const slice0 = (frtobr0 / N_SLICE_PERM) | 0;
  const urftodlf0 = urftodlfGet(cube);
  const urtoul0 = urtoulGet(cube);
  const ubtodf0 = ubtodfGet(cube);
  const parity0 = cornerParity(cube);
  const d1min = dist1(flip0, twist0, slice0);

  const path = new Int8Array(40);
  let nodes = 0;
  let found = null;

  function phase2(depth, togo, urtodf, urftodlf, frtobr, parity, last) {
    if (found !== null || nodes > nodeLimit) return false;
    nodes++;
    const d = dist2(urtodf, urftodlf, frtobr % N_SLICE_PERM, parity);
    if (togo === 0) return d === 0;
    if (d > togo) return false;
    const next = NEXT2[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      if (
        phase2(
          depth + 1,
          togo - 1,
          T.urtodf[urtodf * 18 + m],
          T.urftodlf[urftodlf * 18 + m],
          T.frtobr[frtobr * 18 + m],
          (m % 3 === 1 ? parity : parity ^ 1),
          (m / 3) | 0,
        )
      ) return true;
      if (found !== null || nodes > nodeLimit) return false;
    }
    return false;
  }

  // From a phase-1 solution of length d1, try phase 2 at every depth that
  // still fits inside maxLen. Returns the solution or null.
  function tryPhase2(d1) {
    let urftodlf = urftodlf0;
    let frtobr = frtobr0;
    let parity = parity0;
    let urtoul = urtoul0;
    let ubtodf = ubtodf0;
    for (let i = 0; i < d1; i++) {
      const m = path[i];
      urftodlf = T.urftodlf[urftodlf * 18 + m];
      frtobr = T.frtobr[frtobr * 18 + m];
      parity = m % 3 === 1 ? parity : parity ^ 1;
      urtoul = T.urtoul[urtoul * 18 + m];
      ubtodf = T.ubtodf[ubtodf * 18 + m];
    }
    const urtodf = T.merge[urtoul * 336 + ubtodf];
    if (urtodf < 0) return null;
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    const d2min = dist2(urtodf, urftodlf, frtobr % N_SLICE_PERM, parity);
    for (let d2 = d2min; d1 + d2 <= maxLen; d2++) {
      if (phase2(d1, d2, urtodf, urftodlf, frtobr, parity, last)) {
        found = Array.from(path.subarray(0, d1 + d2));
        return found;
      }
      if (nodes > nodeLimit) return null;
    }
    return null;
  }

  function phase1(depth, togo, flip, twist, slice, last) {
    if (found !== null || nodes > nodeLimit) return;
    nodes++;
    if (togo === 0) {
      // In the subgroup. Skip when the last move was a phase-2 move: the
      // cube was already in the subgroup one move earlier, and that shorter
      // prefix is tried on its own.
      if (dist1(flip, twist, slice) === 0 && (depth === 0 || !MOVES2.includes(path[depth - 1]))) tryPhase2(depth);
      return;
    }
    if (dist1(flip, twist, slice) > togo) return;
    const next = NEXT1[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(
        depth + 1,
        togo - 1,
        T.flip[flip * 18 + m],
        T.twist[twist * 18 + m],
        (T.frtobr[slice * N_SLICE_PERM * 18 + m] / N_SLICE_PERM) | 0,
        (m / 3) | 0,
      );
      if (found !== null || nodes > nodeLimit) return;
    }
  }

  for (let d1 = d1min; d1 <= maxLen && found === null && nodes <= nodeLimit; d1++) {
    phase1(0, d1, flip0, twist0, slice0, 6);
  }
  return { moves: found, nodes };
}

// Fixed node budgets (deterministic; no clock anywhere). The run is
// budgeted by node count: the whole set gets NODES_TOTAL nodes, shared
// across cubes by (remaining / cubes left), so a slow cube cannot starve
// the rest and the wall stays far inside 60 s.
const NODES_TOTAL = 700_000_000;
const NODES_VIEW_FIRST = 8_000_000; // first solution (<=20) in one view
const NODES_IMPROVE_1 = 6_000_000; // improvement attempt, round 1
const NODES_IMPROVE_2 = 12_000_000; // improvement attempt, round 2
const NODES_DEEPDIVE = 20_000_000; // deep dive on a view that found nothing yet

// ---------------------------------------------------------------- views
// A view is a conjugation of the cube by a whole-cube rotation (and, for
// the inverse views, the group inverse). Solving the conjugated cube and
// mapping the moves back solves the original cube. Six views: the U, F and
// R axes as the phase-1 axis, each plain and inverted.
function toFacelets(c) {
  const s = new Array(54);
  for (let i = 0; i < 8; i++) {
    const j = c.cp[i], o = c.co[i];
    s[CORNER_FACELET[i][o]] = CORNER_COLOR[j][0];
    s[CORNER_FACELET[i][(o + 1) % 3]] = CORNER_COLOR[j][1];
    s[CORNER_FACELET[i][(o + 2) % 3]] = CORNER_COLOR[j][2];
  }
  for (let i = 0; i < 12; i++) {
    const j = c.ep[i], o = c.eo[i];
    s[EDGE_FACELET[i][0]] = EDGE_COLOR[j][o];
    s[EDGE_FACELET[i][1]] = EDGE_COLOR[j][1 - o];
  }
  for (let f = 0; f < 6; f++) s[f * 9 + 4] = FACES[f];
  return s.join('');
}
// Facelet (face, slot) -> 3D position. U: x=c-1,y=1,z=r-1 ; R: x=1,y=1-r,z=1-c ;
// F: x=c-1,y=1-r,z=1 ; D: x=c-1,y=-1,z=1-r ; L: x=-1,y=1-r,z=c-1 ; B: x=1-c,y=1-r,z=-1.
function faceletXYZ(f, slot) {
  const c = slot % 3, r = (slot / 3) | 0;
  switch (f) {
    case 0: return [c - 1, 1, r - 1];
    case 1: return [1, 1 - r, 1 - c];
    case 2: return [c - 1, 1 - r, 1];
    case 3: return [c - 1, -1, 1 - r];
    case 4: return [-1, 1 - r, c - 1];
    default: return [1 - c, 1 - r, -1];
  }
}
// (position, normal) -> (face, slot): the face comes from the normal, the
// slot from the position inside that face's plane.
const FACE_NORMAL = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
function xyzFacelet(x, y, z, nx, ny, nz) {
  if (ny === 1) return [0, (z + 1) * 3 + (x + 1)];
  if (ny === -1) return [3, (1 - z) * 3 + (x + 1)];
  if (nx === 1) return [1, (1 - y) * 3 + (1 - z)];
  if (nx === -1) return [4, (1 - y) * 3 + (z + 1)];
  if (nz === 1) return [2, (1 - y) * 3 + (x + 1)];
  return [5, (1 - y) * 3 + (1 - x)];
}
// Rotations as (x,y,z) maps. rxp takes U->F, rzm takes U->R.
const ROTS = {
  id: (x, y, z) => [x, y, z],
  rxp: (x, y, z) => [x, -z, y],
  rzm: (x, y, z) => [y, -x, z],
};
function faceletPerm(rot) {
  const p = new Int8Array(54);
  for (let f = 0; f < 6; f++) for (let s = 0; s < 9; s++) {
    const [x, y, z] = faceletXYZ(f, s);
    const [nx, ny, nz] = FACE_NORMAL[f];
    const [x2, y2, z2] = rot(x, y, z);
    const [nx2, ny2, nz2] = rot(nx, ny, nz);
    const [f2, s2] = xyzFacelet(x2, y2, z2, nx2, ny2, nz2);
    p[f * 9 + s] = f2 * 9 + s2;
  }
  return p;
}
const PERMS = { id: faceletPerm(ROTS.id), rxp: faceletPerm(ROTS.rxp), rzm: faceletPerm(ROTS.rzm) };
function faceMap(rotName) {
  const normals = FACE_NORMAL;
  return normals.map(([x, y, z]) => {
    const [x2, y2, z2] = ROTS[rotName](x, y, z);
    if (y2 === 1) return 0; if (y2 === -1) return 3;
    if (x2 === 1) return 1; if (x2 === -1) return 4;
    if (z2 === 1) return 2; return 5;
  });
}
const FACEMAPS = { id: faceMap('id'), rxp: faceMap('rxp'), rzm: faceMap('rzm') };
// Conjugate by a rotation: positions permute by rho AND colors rename by
// rho (a sticker's color is the face it belongs to, which also moves).
function rotateCube(c, rotName) {
  const p = PERMS[rotName];
  const fm = FACEMAPS[rotName];
  const s = toFacelets(c);
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[p[i]] = FACES[fm[FACES.indexOf(s[i])]];
  const r = fromFacelets(out.join(''));
  if (r === null) throw new Error('rotation produced invalid cube ' + rotName);
  return r;
}
function inverseCube(c) {
  const r = freshCube();
  for (let i = 0; i < 8; i++) { r.cp[c.cp[i]] = i; r.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { r.ep[c.ep[i]] = i; r.eo[c.ep[i]] = c.eo[i]; }
  return r;
}
// Map a solution found in the rotated frame back: move on face f' becomes a
// move on face rho^-1(f'), same power (rotations preserve clockwise-ness).
function unconjugate(moves, rotName) {
  const fm = FACEMAPS[rotName];
  const inv = new Array(6);
  for (let f = 0; f < 6; f++) inv[fm[f]] = f;
  return moves.map((m) => inv[(m / 3) | 0] * 3 + (m % 3));
}
function invertMoves(moves) {
  return moves.slice().reverse().map((m) => ((m / 3) | 0) * 3 + (m % 3 === 1 ? 1 : 2 - (m % 3)));
}
// Each view: transform the cube, and map a solution of the transformed cube
// back to a solution of the original.
const VIEWS = [
  { name: 'id', to: (c) => c, back: (m) => m },
  { name: 'inv', to: (c) => inverseCube(c), back: (m) => invertMoves(m) },
  { name: 'rxp', to: (c) => rotateCube(c, 'rxp'), back: (m) => unconjugate(m, 'rxp') },
  { name: 'rxpInv', to: (c) => inverseCube(rotateCube(c, 'rxp')), back: (m) => unconjugate(invertMoves(m), 'rxp') },
  { name: 'rzm', to: (c) => rotateCube(c, 'rzm'), back: (m) => unconjugate(m, 'rzm') },
  { name: 'rzmInv', to: (c) => inverseCube(rotateCube(c, 'rzm')), back: (m) => unconjugate(invertMoves(m), 'rzm') },
];

/**
 * Solve one cube across all views, spending at most `budget` nodes.
 * Phase A: a first (<=20) solution in every view. Phase B: two improvement
 * rounds on the best views, searching for one move shorter than the best.
 * Returns the best moves found (never null: the identity view always has a
 * fallback at 21/22 moves when the budget allows).
 */
function solveCube6(cube, budget) {
  let spent = 0;
  let best = null;
  const viewCubes = VIEWS.map((v) => v.to(cube));
  const firsts = [];
  for (let vi = 0; vi < VIEWS.length && spent < budget; vi++) {
    const cap = Math.min(NODES_VIEW_FIRST, budget - spent);
    const r = searchFirst(viewCubes[vi], 20, cap);
    spent += r.nodes;
    if (r.moves !== null) {
      const moves = VIEWS[vi].back(r.moves);
      firsts.push({ vi, len: moves.length });
      if (best === null || moves.length < best.length) best = moves;
    }
  }
  if (best === null) {
    // No view found 20 moves in its cap: fall back to a longer search in
    // the identity view, as the old solver did.
    const longer = searchFirst(cube, 21, Math.max(0, budget - spent));
    spent += longer.nodes;
    if (longer.moves !== null) return { moves: longer.moves, nodes: spent };
    const longest = searchFirst(cube, 22, Math.max(0, budget - spent));
    spent += longest.nodes;
    if (longest.moves !== null) return { moves: longest.moves, nodes: spent };
    return { moves: null, nodes: spent };
  }
  // Phase B round 1: improve. Rank views by their first-solution length.
  firsts.sort((a, b) => a.len - b.len);
  for (const { vi } of firsts) {
    if (spent >= budget || best.length <= 16) break;
    const cap = Math.min(NODES_IMPROVE_1, budget - spent);
    const r = searchFirst(viewCubes[vi], best.length - 1, cap);
    spent += r.nodes;
    if (r.moves !== null) {
      const moves = VIEWS[vi].back(r.moves);
      if (moves.length < best.length) best = moves;
    }
  }
  // Phase C: deep dive. A view that found nothing in phase A may still hide
  // a short solution (its first solution is just expensive). Only worth it
  // while the best is still 19+; stop once the best reaches 18.
  if (best.length >= 19) {
    // Rotation views first: the short solutions hide there more often than
    // in the plain / inverse views (i004's 15 lives in rxp).
    const deepOrder = [2, 4, 3, 5, 0, 1]; // rxp, rzm, rxpInv, rzmInv, id, inv
    const failed = deepOrder.filter((vi) => !firsts.some((f) => f.vi === vi));
    for (const vi of failed) {
      if (spent >= budget || best.length <= 18) break;
      const cap = Math.min(NODES_DEEPDIVE, budget - spent);
      const r = searchFirst(viewCubes[vi], best.length - 1, cap);
      spent += r.nodes;
      if (r.moves !== null) {
        const moves = VIEWS[vi].back(r.moves);
        if (moves.length < best.length) best = moves;
      }
    }
  }
  // Phase B round 2 (after the deep dive): a deeper improvement attempt
  // on the best views, if the budget survived and the best is still > 16.
  if (best.length > 16) {
    for (const { vi } of firsts) {
      if (spent >= budget || best.length <= 16) break;
      const cap = Math.min(NODES_IMPROVE_2, budget - spent);
      const r = searchFirst(viewCubes[vi], best.length - 1, cap);
      spent += r.nodes;
      if (r.moves !== null) {
        const moves = VIEWS[vi].back(r.moves);
        if (moves.length < best.length) best = moves;
      }
    }
  }
  return { moves: best, nodes: spent };
}

// ---------------------------------------------------------------- driver
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

initTables();
let totalNodes = 0;
const ids = readdirSync(I).sort();
for (let ci = 0; ci < ids.length; ci++) {
  const id = ids[ci];
  const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
  const budget = Math.max(1, Math.floor((NODES_TOTAL - totalNodes) / (ids.length - ci)));
  const solved = solveCube6(cube, budget);
  totalNodes += solved.nodes;
  let moves = solved.moves;
  // Safety net: replay the answer; if it does not solve, search longer.
  if (moves !== null) {
    const check = freshCube();
    check.cp = cube.cp.slice();
    check.co = cube.co.slice();
    check.ep = cube.ep.slice();
    check.eo = cube.eo.slice();
    for (const m of moves) turn(check, m);
    if (!isSolved(check)) moves = null;
  }
  if (moves === null) {
    const rescue = searchFirst(cube, 22, 60_000_000);
    moves = rescue.moves ?? [];
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
