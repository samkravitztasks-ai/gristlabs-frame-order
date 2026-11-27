'use strict';
/**
 * Run the pipeline on every local test case and report scores.
 *   node tools/evaluate.js [--lovo] [name-filter...]
 * --lovo retrains the direction model for each case without any case from the same
 * source video, so direction is scored only on unseen videos.
 */
const { cases, loadCase, score } = require('./common');
const { solve } = require('../lib/solve');
const arrow = require('../lib/arrow');

async function main() {
  const args = process.argv.slice(2);
  const lovo = args.includes('--lovo');
  const which = args.filter((a) => !a.startsWith('--'));
  let lovoModel;
  if (lovo) lovoModel = require('./train-arrow').lovoModel;
  const rows = [];
  for (const c of cases()) {
    if (which.length && !which.some((w) => c.includes(w))) continue;
    const { names, truth, frames } = await loadCase(c);
    if (lovo) arrow.setModel(await lovoModel(c));
    const t0 = Date.now();
    const p = await solve(frames);
    const s = score(p, truth);
    rows.push(s);
    console.log(`${c.padEnd(45)} n=${String(names.length).padStart(4)} adj_any=${s.adjAny.toFixed(3)} adj_dir=${s.adjDir.toFixed(3)} tau=${(s.tau >= 0 ? '+' : '') + s.tau.toFixed(3)} ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  }
  const mean = (f) => rows.reduce((a, r) => a + f(r), 0) / rows.length;
  console.log(`MEAN adj_any=${mean((r) => r.adjAny).toFixed(4)} adj_dir=${mean((r) => r.adjDir).toFixed(4)} tau=${mean((r) => r.tau).toFixed(4)} |tau|=${mean((r) => Math.abs(r.tau)).toFixed(4)} dir_ok=${mean((r) => (r.tau > 0 ? 1 : 0)).toFixed(3)}`);
}

main().catch((e) => { console.error(e); process.exit(1); });
