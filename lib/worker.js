'use strict';
/** Worker thread: decodes frames or computes rows of the L1 distance matrix. */
const { parentPort } = require('worker_threads');
const { loadInto } = require('./frames');

function l1Rows({ X, dim, n, D, rows }) {
  for (const i of rows) {
    const oi = i * dim;
    for (let j = i + 1; j < n; j++) {
      const oj = j * dim;
      let s = 0;
      for (let k = 0; k < dim; k++) s += Math.abs(X[oi + k] - X[oj + k]);
      D[i * n + j] = s;
      D[j * n + i] = s;
    }
  }
}

const EQ_SAMPLES = 40000; // a strided sample estimates the shared fraction well enough

function eqPairs({ G, len, pairs, out }) {
  const stride = Math.max(1, Math.floor(len / EQ_SAMPLES));
  for (let p = 0; p < pairs.length; p += 2) {
    const a = pairs[p] * len;
    const b = pairs[p + 1] * len;
    let m = 0, e = 0;
    for (let k = 0; k < len; k += stride) {
      const v = G[a + k];
      if (v > 2 && v < 253) {
        m++;
        if (v === G[b + k]) e++;
      }
    }
    out[p >> 1] = m ? e / m : 0;
  }
}

parentPort.on('message', (job) => {
  try {
    if (job.task === 'load') {
      const T = new Float32Array(job.Tbuf);
      const G = new Uint8Array(job.Gbuf);
      for (const [i, path] of job.items) loadInto(path, job.geom, T, G, i);
    } else if (job.task === 'l1') {
      l1Rows({ X: new Float32Array(job.Xbuf), dim: job.dim, n: job.n, D: new Float32Array(job.Dbuf), rows: job.rows });
    } else if (job.task === 'eq') {
      eqPairs({ G: new Uint8Array(job.Gbuf), len: job.len, pairs: job.pairs, out: new Float64Array(job.outBuf, job.outOff * 8, job.pairs.length / 2) });
    }
    parentPort.postMessage({ ok: true });
  } catch (e) {
    parentPort.postMessage({ ok: false, error: String(e && e.stack || e) });
  }
});
