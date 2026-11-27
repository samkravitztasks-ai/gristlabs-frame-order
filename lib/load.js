'use strict';
const path = require('path');
const { decodeRGB, geometry } = require('./frames');
const { runJobs, nThreads } = require('./pool');

/**
 * Load all frames into shared memory.
 * Returns { n, geom, T: Float32Array(n*thumbLen), G: Uint8Array(n*gridLen) }.
 */
async function loadFrames(dir, names) {
  const n = names.length;
  const first = decodeRGB(path.join(dir, names[0]));
  const geom = geometry(first.w, first.h);
  const Tbuf = new SharedArrayBuffer(n * geom.thumbLen * 4);
  const Gbuf = new SharedArrayBuffer(n * geom.gridLen);
  const items = names.map((nm, i) => [i, path.join(dir, nm)]);
  const chunk = Math.max(1, Math.min(16, Math.ceil(n / (nThreads() * 4))));
  const jobs = [];
  for (let i = 0; i < n; i += chunk) {
    jobs.push({ task: 'load', geom, Tbuf, Gbuf, items: items.slice(i, i + chunk) });
  }
  await runJobs(jobs);
  return { n, geom, T: new Float32Array(Tbuf), G: new Uint8Array(Gbuf) };
}

module.exports = { loadFrames };
