'use strict';
/**
 * Which way does time run? Codec artefacts around keyframes.
 *
 * Along a path, per step: ch = fraction of grid pixels that changed at all, mad = mean
 * absolute difference. At a keyframe nearly every pixel changes (a spike in ch). Just
 * after it the series relaxes (ramps up from ~0, or decays from a burst) while before it
 * they sit at steady state. Features compare the J steps after each isolated spike with
 * the J steps before; they flip sign exactly under time reversal, so a linear score with
 * no bias term is antisymmetric in time.
 */
const fs = require('fs');
const path = require('path');
const { median, dot } = require('./util');

const J = 4;
const NFEAT = 4 * J;

function pairSeries(G, len, p) {
  const n = Math.max(0, p.length - 1);
  const ch = new Float64Array(n);
  const mad = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const a = p[k] * len, b = p[k + 1] * len;
    let c = 0, s = 0;
    for (let q = 0; q < len; q++) {
      const d = G[a + q] - G[b + q];
      if (d !== 0) { c++; s += d < 0 ? -d : d; }
    }
    ch[k] = c / len;
    mad[k] = s / len;
  }
  return { ch, mad };
}

function normMad(mad) {
  const m = median(mad) + 1e-6;
  return Float64Array.from(mad, (v) => Math.log(v / m + 0.05));
}

function findSpikes(ch, rel = 0.2, rad = 5) {
  const n = ch.length;
  const out = [];
  for (let k = 0; k < n; k++) {
    const lo = Math.max(0, k - rad), hi = Math.min(n, k + rad + 1);
    const nb = [];
    let mx = -Infinity;
    for (let q = lo; q < hi; q++) {
      if (ch[q] > mx) mx = ch[q];
      if (q !== k) nb.push(ch[q]);
    }
    if (nb.length < 4) continue;
    if (ch[k] === mx && ch[k] - median(nb) >= rel && ch[k] >= 0.4) out.push(k);
  }
  return out;
}

function spikeVec(S, k, typ, out) {
  let q = 0;
  for (const name of ['ch', 'mad']) {
    const s = S[name], t = typ[name];
    for (let j = 1; j <= J; j++) {
      const a = s[k + j], b = s[k - j];
      out[q++] += a - b;
      out[q++] += Math.abs(a - t) - Math.abs(b - t);
    }
  }
  return out;
}

/** Sum of spike feature vectors over isolated keyframe spikes in a series. */
function arrowFeatures(ch, mad) {
  const S = { ch, mad: normMad(mad) };
  const n = ch.length;
  const sp = findSpikes(ch);
  const spset = new Set(sp);
  const typ = {};
  for (const name of ['ch', 'mad']) {
    const keep = [];
    for (let i = 0; i < n; i++) if (!spset.has(i)) keep.push(S[name][i]);
    typ[name] = keep.length ? median(keep) : median(S[name]);
  }
  const out = new Float64Array(NFEAT);
  for (const k of sp) {
    if (k - J < 0 || k + J >= n) continue;
    let crowded = false;
    for (let d = -J; d <= J; d++) if (d && spset.has(k + d)) crowded = true;
    if (crowded) continue;
    spikeVec(S, k, typ, out);
  }
  return out;
}

let MODEL = null;
function model() {
  if (!MODEL) MODEL = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'arrow_model.json'), 'utf8'));
  return MODEL;
}
function setModel(m) { MODEL = m; }

/** > 0: looks like forward time (roughly a log-odds). 0: no evidence. */
function arrowScore(ch, mad) {
  if (ch.length < 2 * J + 1) return 0;
  return dot(arrowFeatures(ch, mad), model().spike);
}

/** Evidence for 'forward' from a known cut at step k of a short series. */
function junctionScore(ch, mad, k) {
  if (k - J < 0 || k + J >= ch.length) return 0;
  const S = { ch, mad: normMad(mad) };
  const typ = {};
  for (const name of ['ch', 'mad']) {
    const v = S[name];
    typ[name] = median([...v.subarray(0, k), ...v.subarray(k + 1)]);
  }
  return dot(spikeVec(S, k, typ, new Float64Array(NFEAT)), model().spike);
}

module.exports = { J, NFEAT, pairSeries, findSpikes, arrowFeatures, arrowScore, junctionScore, setModel };
