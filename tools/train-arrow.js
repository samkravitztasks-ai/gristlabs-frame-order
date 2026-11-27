'use strict';
/**
 * Fit the arrow-of-time weights (arrow_model.json) from local test cases.
 *
 *   node tools/train-arrow.js           write arrow_model.json from every case
 *   node tools/train-arrow.js --lovo    report leave-one-video-out accuracy instead
 *
 * The model is a linear score on time-antisymmetric features. It is fitted as
 * L2-regularised logistic regression without intercept (Newton's method) on
 * (features, +1) and (-features, -1) for random windows of each true-order sequence.
 */
const fs = require('fs');
const path = require('path');
const { cases, loadCase, videoOf } = require('./common');
const arrow = require('../lib/arrow');
const { rng, dot } = require('../lib/util');

const LENS = [40, 80, 150, 300];
const C = 0.1;

function* windows(n, k, rand, lens) {
  for (let i = 0; i < k; i++) {
    const L = Math.min(n, lens[Math.floor(rand() * lens.length)]);
    const s = Math.floor(rand() * (n - L + 1));
    yield [s, s + L];
  }
}

/** minimise 0.5|w|^2 + C * sum log(1 + exp(-y w.x)) over samples x with labels y=+-1 */
function fitLogistic(X, y) {
  const d = X[0].length;
  const w = new Float64Array(d);
  for (let it = 0; it < 50; it++) {
    const g = Float64Array.from(w);
    const H = Array.from({ length: d }, (_, i) => Float64Array.from({ length: d }, (_, j) => (i === j ? 1 : 0)));
    for (let s = 0; s < X.length; s++) {
      const x = X[s];
      const z = y[s] * dot(w, x);
      const sig = 1 / (1 + Math.exp(z));           // sigma(-z)
      const h = sig * (1 - sig);
      for (let i = 0; i < d; i++) {
        g[i] -= C * y[s] * x[i] * sig;
        if (x[i] === 0) continue;
        for (let j = 0; j < d; j++) H[i][j] += C * h * x[i] * x[j];
      }
    }
    const step = solve(H, g);
    let mx = 0;
    for (let i = 0; i < d; i++) { w[i] -= step[i]; mx = Math.max(mx, Math.abs(step[i])); }
    if (mx < 1e-9) break;
  }
  return Array.from(w);
}

/** Gaussian elimination with partial pivoting (H is small and positive definite). */
function solve(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

const SERIES = new Map();
const TRAIN = new Map();

async function prepare() {
  if (TRAIN.size) return;
  const rand = rng(0);
  for (const c of cases()) {
    const { truth, frames } = await loadCase(c);
    const s = arrow.pairSeries(frames.G, frames.geom.gridLen, truth);
    SERIES.set(c, s);
    const X = [];
    for (const [a, b] of windows(s.ch.length, 60, rand, LENS)) {
      X.push(Array.from(arrow.arrowFeatures(s.ch.subarray(a, b), s.mad.subarray(a, b))));
    }
    TRAIN.set(c, X);
  }
}

async function modelFrom(cs) {
  await prepare();
  const X = [], y = [];
  for (const c of cs) for (const x of TRAIN.get(c)) {
    X.push(x); y.push(1);
    X.push(x.map((v) => -v)); y.push(-1);
  }
  return { spike: fitLogistic(X, y) };
}

/** Model trained on every video except the one this case comes from. */
async function lovoModel(c) {
  return modelFrom(cases().filter((o) => videoOf(o) !== videoOf(c)));
}

async function main() {
  await prepare();
  if (process.argv.includes('--lovo')) {
    const rand = rng(1);
    for (const L of [100, Infinity]) {
      let right = 0, wrong = 0;
      for (const c of cases()) {
        arrow.setModel(await lovoModel(c));
        const { ch, mad } = SERIES.get(c);
        const wins = L === Infinity ? [[0, ch.length]] : [...windows(ch.length, 20, rand, [L])];
        for (const [a, b] of wins) {
          const x = ch.slice(a, b), m = mad.slice(a, b);
          for (const [sgn, cc, mm] of [[1, x, m], [-1, x.slice().reverse(), m.slice().reverse()]]) {
            const s = arrow.arrowScore(cc, mm) * sgn;
            if (s > 0) right++; else if (s < 0) wrong++;
          }
        }
      }
      console.log(`window ${L === Infinity ? 'whole clip' : L}: accuracy ${(right / (right + wrong)).toFixed(3)} (${right} right, ${wrong} wrong)`);
    }
    return;
  }
  const m = await modelFrom(cases());
  const out = path.join(__dirname, '..', 'arrow_model.json');
  fs.writeFileSync(out, JSON.stringify({ spike: m.spike.map((v) => Math.round(v * 1e6) / 1e6) }, null, 1) + '\n');
  console.log('wrote', out);
}

module.exports = { lovoModel, modelFrom, fitLogistic };

if (require.main === module) main().catch((e) => { console.error(e); process.exit(1); });
