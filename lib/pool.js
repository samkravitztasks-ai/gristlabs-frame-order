'use strict';
/** Tiny worker pool: run a list of jobs across worker threads, resolve when all finish. */
const os = require('os');
const path = require('path');
const { Worker } = require('worker_threads');

function nThreads() {
  const n = typeof os.availableParallelism === 'function' ? os.availableParallelism() : os.cpus().length;
  return Math.max(1, Math.min(8, n));
}

async function runJobs(jobs, threads = nThreads()) {
  if (jobs.length === 0) return;
  const k = Math.min(threads, jobs.length);
  const workers = [];
  for (let i = 0; i < k; i++) workers.push(new Worker(path.join(__dirname, 'worker.js')));
  let next = 0;
  try {
    await Promise.all(workers.map((w) => new Promise((resolve, reject) => {
      const feed = () => {
        if (next >= jobs.length) return resolve();
        w.postMessage(jobs[next++]);
      };
      w.on('message', (m) => (m.ok ? feed() : reject(new Error(m.error))));
      w.on('error', reject);
      feed();
    })));
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
}

module.exports = { runJobs, nThreads };
