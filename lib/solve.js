'use strict';
/**
 * From frames to an ordering:
 *   distance matrix -> shortest open path -> re-cut the cycle at the most anomalous join
 *   -> orient (whole path, then each cut-separated shot with a Viterbi pass).
 */
const { distanceMatrix } = require('./distance');
const { openPath } = require('./tsp');
const { J, pairSeries, arrowScore, junctionScore } = require('./arrow');
const { median } = require('./util');

const CUT_REL = 4.0;  // edge cost vs neighbouring edges to count as a cut...
const CUT_CH = 0.9;   // ...and at least this fraction of pixels changed (nothing shared)
const MIN_SEG = 12;

/**
 * Treat the path as a cycle and cut it at the edge most out of line with the edges
 * around it (a jump between unrelated moments, rather than a stretch of fast motion).
 */
function recut(p, D, n, win = 6) {
  const m = p.length;
  if (m < 4 * win) return p;
  const e = new Float64Array(m);
  for (let k = 0; k < m; k++) e[k] = D[p[k] * n + p[(k + 1) % m]];
  let best = -Infinity, bk = 0;
  for (let k = 0; k < m; k++) {
    const nb = [];
    for (let d = 1; d <= win; d++) {
      nb.push(e[(k - d + m) % m]);
      nb.push(e[(k + d) % m]);
    }
    const rel = e[k] / (median(nb) + 1e-9);
    if (rel > best) { best = rel; bk = k; }
  }
  return [...p.slice(bk + 1), ...p.slice(0, bk + 1)];
}

function splitPoints(p, D, n, ch, win = 6) {
  const m = p.length;
  const e = new Float64Array(m - 1);
  for (let k = 0; k < m - 1; k++) e[k] = D[p[k] * n + p[k + 1]];
  const cuts = [];
  for (let k = 0; k < e.length; k++) {
    const nb = [];
    for (let q = Math.max(0, k - win); q < k; q++) nb.push(e[q]);
    for (let q = k + 1; q < Math.min(e.length, k + 1 + win); q++) nb.push(e[q]);
    if (!nb.length) continue;
    if (e[k] / (median(nb) + 1e-9) >= CUT_REL && ch[k] >= CUT_CH) cuts.push(k);
  }
  const out = [];
  let last = -1;
  for (const k of cuts) {
    if (k - last >= MIN_SEG && m - 1 - k >= MIN_SEG) { out.push(k); last = k; }
  }
  return out;
}

function orient(p, D, frames) {
  const { n, G, geom } = frames;
  const len = geom.gridLen;
  let { ch, mad } = pairSeries(G, len, p);
  if (arrowScore(ch, mad) < 0) {
    p = p.slice().reverse();
    ch = ch.slice().reverse();
    mad = mad.slice().reverse();
  }
  const cuts = splitPoints(p, D, n, ch);
  if (!cuts.length) return p;

  // Orient each cut-separated piece, keeping the piece order. Evidence: each piece's own
  // codec cues, plus each junction (a new shot starts with a keyframe, so the relaxation
  // should sit just after the cut). The pieces form a chain -> Viterbi over flips.
  const bounds = [0, ...cuts.map((k) => k + 1), p.length];
  const segs = [], node = [];
  for (let i = 0; i + 1 < bounds.length; i++) {
    const a = bounds[i], b = bounds[i + 1];
    segs.push(p.slice(a, b));
    node.push(arrowScore(ch.subarray(a, b - 1), mad.subarray(a, b - 1)));
  }
  const oriented = (i, o) => (o === 0 ? segs[i] : segs[i].slice().reverse());
  const junction = (i, oi, oj) => {
    const x = oriented(i, oi).slice(-(J + 1));
    const y = oriented(i + 1, oj).slice(0, J + 1);
    const s = pairSeries(G, len, [...x, ...y]);
    return junctionScore(s.ch, s.mad, x.length - 1);
  };
  let best = [node[0], -node[0]];
  const back = [];
  for (let i = 1; i < segs.length; i++) {
    const cur = [0, 0], bk = [0, 0];
    for (const oj of [0, 1]) {
      const cand = [0, 1].map((oi) => best[oi] + junction(i - 1, oi, oj));
      bk[oj] = cand[1] > cand[0] ? 1 : 0;
      cur[oj] = Math.max(cand[0], cand[1]) + (oj === 0 ? node[i] : -node[i]);
    }
    best = cur;
    back.push(bk);
  }
  const o = [best[1] > best[0] ? 1 : 0];
  for (let i = back.length - 1; i >= 0; i--) o.push(back[i][o[o.length - 1]]);
  o.reverse();
  const out = [];
  for (let i = 0; i < segs.length; i++) out.push(...oriented(i, o[i]));
  return out;
}

async function solve(frames) {
  const { n } = frames;
  if (n <= 1) return [...Array(n).keys()];
  const D = await distanceMatrix(frames);
  let p = openPath(D, n);
  p = recut(p, D, n);
  return orient(p, D, frames);
}

module.exports = { solve, recut, orient, splitPoints };
