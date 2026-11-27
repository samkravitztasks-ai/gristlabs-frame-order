'use strict';
/**
 * Pairwise frame distance, an n*n Float32Array (row-major):
 *   L1 between thumbnails,
 *   discounted when two frames share many bit-identical pixels (codec skip blocks are
 *   only shared inside one GOP, so this marks frames that are truly close in time),
 *   then locally scaled so stretches of fast motion are not penalised.
 */
const { runJobs, nThreads } = require('./pool');
const { median } = require('./util');

const K_NEIGH = 40;      // candidate neighbours per frame (pixel-equality check)
const EQ_ALPHA = 0.6;    // weight of the bit-identical pixel discount
const LOCAL_K = 20;      // neighbours used for local scaling
const FULL_L1_MAX = 2500; // above this, pick candidates on half-size thumbnails first
const COARSE_K = 60;

async function l1Matrix(X, n, dim) {
  const Xbuf = X.buffer instanceof SharedArrayBuffer ? X.buffer : (() => {
    const b = new SharedArrayBuffer(X.byteLength); new Float32Array(b).set(X); return b;
  })();
  const Dbuf = new SharedArrayBuffer(n * n * 4);
  // interleave rows so each job has a similar amount of work (row i costs n-i)
  const nj = Math.max(1, Math.min(n, nThreads() * 8));
  const jobs = [];
  for (let t = 0; t < nj; t++) {
    const rows = [];
    for (let i = t; i < n; i += nj) rows.push(i);
    jobs.push({ task: 'l1', Xbuf, dim, n, Dbuf, rows });
  }
  await runJobs(jobs);
  return new Float32Array(Dbuf);
}

/** Half-resolution copy of the thumbnails (2x2 average), for candidate search. */
function halfThumbs(T, n, g) {
  const w = Math.max(1, g.tw >> 1), h = Math.max(1, g.th >> 1);
  const dim = w * h * 3;
  const out = new Float32Array(new SharedArrayBuffer(n * dim * 4));
  for (let f = 0; f < n; f++) {
    const so = f * g.thumbLen, dout = f * dim;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) {
      let s = 0, m = 0;
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
        const yy = 2 * y + dy, xx = 2 * x + dx;
        if (yy < g.th && xx < g.tw) { s += T[so + (yy * g.tw + xx) * 3 + c]; m++; }
      }
      out[dout + (y * w + x) * 3 + c] = s / m;
    }
  }
  return { X: out, dim };
}

/** Indices of the k smallest entries of row i (excluding i), sorted ascending. */
function kNearest(D, n, i, k) {
  const row = i * n;
  k = Math.min(k, n - 1);
  if (k <= 0) return [];
  // quickselect the k-th smallest value, then collect and sort the k winners
  const vals = new Float64Array(n - 1);
  for (let j = 0, q = 0; j < n; j++) if (j !== i) vals[q++] = D[row + j];
  let lo = 0, hi = vals.length - 1;
  const kk = k - 1;
  while (lo < hi) {
    const piv = vals[(lo + hi) >> 1];
    let a = lo, b = hi;
    while (a <= b) {
      while (vals[a] < piv) a++;
      while (vals[b] > piv) b--;
      if (a <= b) { const t = vals[a]; vals[a] = vals[b]; vals[b] = t; a++; b--; }
    }
    if (kk <= b) hi = b; else if (kk >= a) lo = a; else break;
  }
  const thr = vals[kk];
  const less = [], equal = [];
  for (let j = 0; j < n; j++) {
    if (j === i) continue;
    const v = D[row + j];
    if (v < thr) less.push(j); else if (v === thr) equal.push(j);
  }
  less.sort((a, b) => D[row + a] - D[row + b]);
  for (const j of equal) { if (less.length >= k) break; less.push(j); }
  return less.slice(0, k);
}

async function distanceMatrix(frames) {
  const { n, geom, T, G } = frames;
  const k = Math.min(K_NEIGH, n - 1);
  let D;
  if (n <= FULL_L1_MAX) {
    D = await l1Matrix(T, n, geom.thumbLen);
  } else {
    // coarse L1 everywhere, exact L1 only between each frame and its coarse neighbours
    const { X, dim } = halfThumbs(T, n, geom);
    D = await l1Matrix(X, n, dim);
    const kc = Math.min(COARSE_K, n - 1);
    const exact = [];
    const ratios = [];
    const len = geom.thumbLen;
    for (let i = 0; i < n; i++) {
      for (const j of kNearest(D, n, i, kc)) {
        let s = 0;
        for (let q = 0; q < len; q++) s += Math.abs(T[i * len + q] - T[j * len + q]);
        exact.push(i, j, s);
        if (D[i * n + j] > 0) ratios.push(s / D[i * n + j]);
      }
    }
    const r = ratios.length ? median(ratios) : 1;
    for (let q = 0; q < n * n; q++) D[q] *= r;
    for (let q = 0; q < exact.length; q += 3) {
      D[exact[q] * n + exact[q + 1]] = exact[q + 2];
      D[exact[q + 1] * n + exact[q]] = exact[q + 2];
    }
  }
  for (let i = 0; i < n; i++) D[i * n + i] = 0;

  // bit-identical pixel discount on each frame's nearest neighbours
  const seen = new Set();
  const pairs = [];
  for (let i = 0; i < n; i++) {
    for (const j of kNearest(D, n, i, k)) {
      const a = Math.min(i, j), b = Math.max(i, j);
      const key = a * n + b;
      if (!seen.has(key)) { seen.add(key); pairs.push(a, b); }
    }
  }
  const np = pairs.length / 2;
  const outBuf = new SharedArrayBuffer(np * 8);
  const Gbuf = G.buffer;
  const per = Math.max(1, Math.ceil(np / (nThreads() * 4)));
  const jobs = [];
  for (let s = 0; s < np; s += per) {
    jobs.push({ task: 'eq', Gbuf, len: geom.gridLen, pairs: pairs.slice(2 * s, 2 * Math.min(np, s + per)), outBuf, outOff: s });
  }
  await runJobs(jobs);
  const eq = new Float64Array(outBuf);
  for (let p = 0; p < np; p++) {
    if (eq[p] > 0) {
      const a = pairs[2 * p], b = pairs[2 * p + 1];
      const v = D[a * n + b] * (1 - EQ_ALPHA * eq[p]);
      D[a * n + b] = v;
      D[b * n + a] = v;
    }
  }

  // local scaling: divide by each frame's typical distance to its nearest neighbours
  if (n > LOCAL_K + 1) {
    const sig = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const nn = kNearest(D, n, i, LOCAL_K);
      let s = 0;
      for (const j of nn) s += D[i * n + j];
      sig[i] = s / nn.length;
    }
    const floor = median(sig) * 1e-3 + 1e-9;
    for (let i = 0; i < n; i++) sig[i] = Math.max(sig[i], floor);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) D[i * n + j] /= Math.sqrt(sig[i] * sig[j]);
  }
  return D;
}

module.exports = { distanceMatrix, kNearest };
