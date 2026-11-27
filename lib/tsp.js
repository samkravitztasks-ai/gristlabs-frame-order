'use strict';
/**
 * Shortest open Hamiltonian path through n frames (symmetric distance matrix D).
 *
 * The open path is solved as a closed tour over n+1 cities, where a dummy city is at
 * distance 0 from everyone; removing the dummy leaves the path.
 *   - start: greedy edge matching on nearest-neighbour candidate edges
 *   - local search: 2-opt and Or-opt (move 1-3 frames, either way round) over candidate
 *     lists, with a work queue ("don't-look bits")
 *   - iterated local search: double-bridge kicks, alternately local (short segments) and
 *     global (cut points anywhere), kept only if the tour improves
 * Tiny inputs are solved exactly by enumeration.
 */
const { kNearest } = require('./distance');
const { rng } = require('./util');

const CAND_K = 10;
const KICK_SPAN = 30;   // max length of each segment moved by a kick
const EPS = 1e-9;

function pathCost(D, n, p) {
  let s = 0;
  for (let k = 0; k + 1 < p.length; k++) s += D[p[k] * n + p[k + 1]];
  return s;
}

function bruteForce(D, n) {
  const idx = [...Array(n).keys()];
  let best = idx.slice(), bestCost = pathCost(D, n, idx);
  const used = new Uint8Array(n), cur = [];
  const rec = (cost) => {
    if (cost >= bestCost) return;
    if (cur.length === n) { bestCost = cost; best = cur.slice(); return; }
    for (let i = 0; i < n; i++) {
      if (used[i]) continue;
      used[i] = 1; cur.push(i);
      const add = cur.length > 1 ? D[cur[cur.length - 2] * n + i] : 0;
      rec(cost + add);
      cur.pop(); used[i] = 0;
    }
  };
  rec(0);
  return best;
}

function greedyEdges(D, n, cand) {
  const edges = [];
  for (let a = 0; a < n; a++) for (const b of cand[a]) if (b < n && a < b) edges.push([D[a * n + b], a, b]);
  for (let a = 0; a < n; a++) for (const b of cand[a]) if (b < n && b < a && !cand[b].includes(a)) edges.push([D[a * n + b], b, a]);
  edges.sort((x, y) => x[0] - y[0]);
  const parent = Int32Array.from({ length: n }, (_, i) => i);
  const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
  const deg = new Uint8Array(n);
  const adj = new Int32Array(2 * n).fill(-1);
  for (const [, a, b] of edges) {
    if (deg[a] >= 2 || deg[b] >= 2) continue;
    const ra = find(a), rb = find(b);
    if (ra === rb) continue;
    parent[ra] = rb;
    adj[2 * a + deg[a]++] = b;
    adj[2 * b + deg[b]++] = a;
  }
  // walk fragments
  const seen = new Uint8Array(n);
  const frags = [];
  for (let s = 0; s < n; s++) {
    if (seen[s] || deg[s] === 2) continue;
    const f = [s];
    seen[s] = 1;
    let prev = -1, cur = s;
    for (;;) {
      let nx = -1;
      for (let q = 0; q < deg[cur]; q++) if (adj[2 * cur + q] !== prev) nx = adj[2 * cur + q];
      if (nx < 0 || seen[nx]) break;
      f.push(nx); seen[nx] = 1; prev = cur; cur = nx;
    }
    frags.push(f);
  }
  // join fragments greedily, nearest free endpoint first
  const order = frags.shift();
  const left = new Set(frags.keys());
  while (left.size) {
    const tail = order[order.length - 1];
    let bi = -1, brev = false, bd = Infinity;
    for (const i of left) {
      const f = frags[i];
      const d0 = D[tail * n + f[0]], d1 = D[tail * n + f[f.length - 1]];
      if (d0 < bd) { bd = d0; bi = i; brev = false; }
      if (d1 < bd) { bd = d1; bi = i; brev = true; }
    }
    left.delete(bi);
    const f = brev ? frags[bi].slice().reverse() : frags[bi];
    for (const x of f) order.push(x);
  }
  return order;
}

function openPath(D, n, opts = {}) {
  if (n <= 1) return [...Array(n).keys()];
  if (n <= 8) return bruteForce(D, n);
  const N = n + 1, DUMMY = n;
  const dist = (a, b) => (a === DUMMY || b === DUMMY ? 0 : D[a * n + b]);

  // candidate lists, sorted by distance; the dummy (distance 0) leads every list
  const cand = new Array(N);
  const k = Math.min(CAND_K, n - 1);
  const nnd = new Float64Array(n);
  for (let a = 0; a < n; a++) {
    const nn = kNearest(D, n, a, k);
    nnd[a] = D[a * n + nn[0]];
    cand[a] = Int32Array.from([DUMMY, ...nn]);
  }
  // the dummy's own list: frames whose nearest neighbour is farthest (likely path ends)
  cand[DUMMY] = Int32Array.from([...Array(n).keys()].sort((x, y) => nnd[y] - nnd[x]).slice(0, Math.min(n, 50)));
  const realCand = cand.map((c, i) => (i === DUMMY ? c : c.filter((x) => x !== DUMMY)));

  const t = new Int32Array(N);
  const pos = new Int32Array(N);
  const init = greedyEdges(D, n, realCand);
  init.push(DUMMY);
  for (let i = 0; i < N; i++) { t[i] = init[i]; pos[init[i]] = i; }
  let cost = 0;
  for (let i = 0; i < N; i++) cost += dist(t[i], t[(i + 1) % N]);

  const succ = (a) => t[pos[a] + 1 === N ? 0 : pos[a] + 1];
  const pred = (a) => t[pos[a] === 0 ? N - 1 : pos[a] - 1];

  function reverseRange(i, j) {
    let len = j - i;
    if (len < 0) len += N;
    len += 1;
    if (2 * len > N) {
      const ni = j + 1 === N ? 0 : j + 1;
      const nj = i === 0 ? N - 1 : i - 1;
      i = ni; j = nj; len = N - len;
    }
    for (let s = 0; s < len >> 1; s++) {
      const a = t[i], b = t[j];
      t[i] = b; pos[b] = i; t[j] = a; pos[a] = j;
      i = i + 1 === N ? 0 : i + 1;
      j = j === 0 ? N - 1 : j - 1;
    }
  }

  // work queue
  const inQ = new Uint8Array(N);
  let queue = [];
  const push = (...xs) => { for (const x of xs) if (!inQ[x]) { inQ[x] = 1; queue.push(x); } };

  function try2opt(a) {
    for (let dir = 0; dir < 2; dir++) {
      const b = dir === 0 ? succ(a) : pred(a);
      const dab = dist(a, b);
      for (const c of cand[a]) {
        const dac = dist(a, c);
        if (dac >= dab - EPS) break;
        if (c === b) continue;
        const d = dir === 0 ? succ(c) : pred(c);
        if (d === a) continue;
        const delta = dac + dist(b, d) - dab - dist(c, d);
        if (delta < -EPS) {
          if (dir === 0) reverseRange(pos[b], pos[c]);
          else reverseRange(pos[a], pos[d]);
          cost += delta;
          push(a, b, c, d);
          return true;
        }
      }
    }
    return false;
  }

  function applyOrOpt(s1, L, c, e, end) {
    const seg = [];
    let x = s1;
    for (let q = 0; q < L; q++) { seg.push(x); x = succ(x); }
    const rest = [];
    for (let q = 0; q < N - L; q++) { rest.push(x); x = succ(x); }
    const M = rest.length;
    const i = rest.indexOf(c);
    const other = end === s1 ? seg[L - 1] : s1;
    let out;
    if (rest[(i + 1) % M] === e) {
      const ins = end === s1 ? seg : seg.slice().reverse();     // c, end, ..., other, e
      out = [...rest.slice(0, i + 1), ...ins, ...rest.slice(i + 1)];
    } else {
      const ins = other === s1 ? seg : seg.slice().reverse();   // e, other, ..., end, c
      out = [...rest.slice(0, i), ...ins, ...rest.slice(i)];
    }
    for (let q = 0; q < N; q++) { t[q] = out[q]; pos[out[q]] = q; }
  }

  function tryOrOpt(a) {
    for (let L = 1; L <= 3; L++) {
      if (N - L < 4) break;
      const s1 = a;
      let s2 = a;
      for (let q = 1; q < L; q++) s2 = succ(s2);
      const p = pred(s1), nx = succ(s2);
      if (p === s2 || nx === s1 || p === nx) continue;
      const gRem = dist(p, s1) + dist(s2, nx) - dist(p, nx);
      if (gRem <= EPS) continue;
      const ps1 = pos[s1];
      const inSeg = (y) => { let d = pos[y] - ps1; if (d < 0) d += N; return d < L; };
      for (const end of L === 1 ? [s1] : [s1, s2]) {
        const other = end === s1 ? s2 : s1;
        for (const c of cand[end]) {
          if (dist(end, c) >= gRem - EPS) break;
          if (inSeg(c)) continue;
          for (let side = 0; side < 2; side++) {
            const e = side === 0 ? succ(c) : pred(c);
            if (inSeg(e)) continue;
            const add = dist(c, end) + dist(other, e) - dist(c, e);
            if (add < gRem - EPS) {
              applyOrOpt(s1, L, c, e, end);
              cost += add - gRem;
              push(p, nx, s1, s2, c, e);
              return true;
            }
          }
        }
      }
    }
    return false;
  }

  function localSearch() {
    let h = 0;
    while (h < queue.length) {
      const a = queue[h++];
      inQ[a] = 0;
      if (h > 4 * N) { queue = queue.slice(h); h = 0; }
      if (a === DUMMY) continue;
      if (try2opt(a) || tryOrOpt(a)) push(a);
    }
    queue = [];
  }

  for (let i = 0; i < N; i++) push(t[i]);
  localSearch();

  // iterated local search with local double-bridge kicks
  const iters = opts.iters !== undefined ? opts.iters : Math.min(60000, 25 * n);
  const deadline = Date.now() + (opts.timeLimitMs || 30000);
  const rand = rng(opts.seed || 12345);
  const span = Math.max(1, Math.min(KICK_SPAN, Math.floor((N - 2) / 3)));
  const saveT = new Int32Array(N), saveP = new Int32Array(N);
  if (N >= 8) {
    for (let it = 0; it < iters; it++) {
      if ((it & 255) === 0 && Date.now() > deadline) break;
      saveT.set(t); saveP.set(pos);
      const before = cost;
      // alternate local kicks (short segments) with global ones (cut points anywhere)
      const sp = it & 1 ? span : Math.max(1, Math.floor((N - 2) / 3));
      const l1 = 1 + Math.floor(rand() * sp), lm = 1 + Math.floor(rand() * sp), l2 = 1 + Math.floor(rand() * sp);
      if (l1 + lm + l2 + 2 > N) continue;
      const i0 = Math.floor(rand() * N);
      const at = (q) => t[(i0 + q) % N];
      // x | A (l1) | m (lm) | B (l2) | y   ->   x | B | m | A | y
      const x = at(0), y = at(l1 + lm + l2 + 1);
      const A = [], Mid = [], B = [];
      for (let q = 1; q <= l1; q++) A.push(at(q));
      for (let q = l1 + 1; q <= l1 + lm; q++) Mid.push(at(q));
      for (let q = l1 + lm + 1; q <= l1 + lm + l2; q++) B.push(at(q));
      const oldE = dist(x, A[0]) + dist(A[l1 - 1], Mid[0]) + dist(Mid[lm - 1], B[0]) + dist(B[l2 - 1], y);
      const newE = dist(x, B[0]) + dist(B[l2 - 1], Mid[0]) + dist(Mid[lm - 1], A[0]) + dist(A[l1 - 1], y);
      const seq = [...B, ...Mid, ...A];
      for (let q = 0; q < seq.length; q++) { const ix = (i0 + 1 + q) % N; t[ix] = seq[q]; pos[seq[q]] = ix; }
      cost += newE - oldE;
      push(x, y, A[0], A[l1 - 1], B[0], B[l2 - 1], Mid[0], Mid[lm - 1]);
      localSearch();
      if (cost > before - EPS) {
        t.set(saveT); pos.set(saveP); cost = before;
      }
    }
  }

  const out = [];
  let q = pos[DUMMY];
  for (let s = 1; s < N; s++) out.push(t[(q + s) % N]);
  return out;
}

module.exports = { openPath, pathCost };
