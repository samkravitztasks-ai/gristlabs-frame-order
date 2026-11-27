#!/usr/bin/env node
'use strict';
/**
 * Put the shuffled frames of a video back in order.
 *
 *   node order.js [frames_dir]      (default /frames)
 *
 * Prints the frame file names, one per line, in predicted order. See NOTES.md.
 */
const fs = require('fs');
const { loadFrames } = require('./lib/load');
const { solve } = require('./lib/solve');

function greedyFallback(frames) {
  // nearest-neighbour chain on thumbnail L1, used only if the main solver throws
  const { n, geom, T } = frames;
  const len = geom.thumbLen;
  const d = (i, j) => { let s = 0; for (let q = 0; q < len; q++) s += Math.abs(T[i * len + q] - T[j * len + q]); return s; };
  const seen = new Uint8Array(n);
  const p = [0];
  seen[0] = 1;
  for (let s = 1; s < n; s++) {
    const cur = p[p.length - 1];
    let best = -1, bd = Infinity;
    for (let j = 0; j < n; j++) if (!seen[j]) { const v = d(cur, j); if (v < bd) { bd = v; best = j; } }
    seen[best] = 1;
    p.push(best);
  }
  return p;
}

async function orderFrames(dir) {
  const names = fs.readdirSync(dir).filter((f) => f.toLowerCase().endsWith('.png')).sort();
  if (names.length <= 1) return names;
  const frames = await loadFrames(dir, names);
  let p;
  try {
    p = await solve(frames);
  } catch (e) {
    process.stderr.write(`solver failed (${e && e.stack || e}); falling back to greedy path\n`);
    p = greedyFallback(frames);
  }
  const check = Array.from(p).sort((a, b) => a - b);
  if (check.length !== names.length || check.some((v, i) => v !== i)) throw new Error('internal error: not a permutation');
  return p.map((i) => names[i]);
}

async function main() {
  const dir = process.argv[2] || '/frames';
  const out = await orderFrames(dir);
  process.stdout.write(out.map((n) => n + '\n').join(''));
}

if (require.main === module) {
  main().catch((e) => {
    process.stderr.write(String(e && e.stack || e) + '\n');
    process.exit(1);
  });
}

module.exports = { orderFrames };
