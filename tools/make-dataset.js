'use strict';
/**
 * Build shuffled-frame test cases from real videos (needs ffmpeg on PATH).
 *   FO_VIDEOS  directory holding the source videos (default ./videos)
 *   FO_DATA    output directory (default ./data)
 * Each case: <data>/<case>/frames/<random>.png and <data>/<case>/truth.txt.
 *
 * Source videos used for the reported results (all public):
 *   github.com/opencv/opencv           samples/data: Megamind.avi, tree.avi, vtest.avi
 *   github.com/opencv/opencv_extra     testdata/highgui/video/big_buck_bunny.mp4
 *   github.com/imageio/imageio-binaries images/cockatoo.mp4
 *   github.com/intel-iot-devkit/sample-videos  the *-detection.mp4 and classroom.mp4 files
 */
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');
const { rng } = require('../lib/util');

const VID = process.env.FO_VIDEOS || 'videos';
const OUT = process.env.FO_DATA || 'data';

// [video, start seconds, frames, scale width or null]
const CASES = [
  ['Megamind.avi', 0, 270, null],
  ['big_buck_bunny.mp4', 0, 125, null],
  ['tree.avi', 0, 68, null],
  ['vtest.avi', 10, 300, null],
  ['cockatoo.mp4', 0, 280, 640],
  ['bolt-detection.mp4', 5, 250, 512],
  ['bottle-detection.mp4', 3, 300, null],
  ['car-detection.mp4', 0, 377, null],
  ['classroom.mp4', 4, 200, 480],
  ['face-demographics-walking.mp4', 10, 300, null],
  ['face-demographics-walking-and-pause.mp4', 20, 400, null],
  ['fruit-and-vegetable-detection.mp4', 10, 400, 480],
  ['head-pose-face-detection-female.mp4', 30, 300, null],
  ['one-by-one-person-detection.mp4', 20, 400, null],
  ['people-detection.mp4', 0, 596, null],
  ['person-bicycle-car-detection.mp4', 5, 300, 384],
  ['store-aisle-detection.mp4', 10, 500, 360],
  ['worker-zone-detection.mp4', 15, 400, 480],
  ['people-detection.mp4', 10, 200, 64],
  ['car-detection.mp4', 5, 200, 96],
  ['Megamind.avi', 3, 150, 128],
];

function main() {
  const rand = rng(1234);
  const hex = () => Math.floor(rand() * 2 ** 32).toString(16).padStart(8, '0');
  for (const [vid, start, n, w] of CASES) {
    const name = `${path.parse(vid).name}_${start}_${n}${w ? `_w${w}` : ''}`;
    const d = path.join(OUT, name);
    if (fs.existsSync(path.join(d, 'truth.txt'))) continue;
    fs.rmSync(d, { recursive: true, force: true });
    const tmp = path.join(d, 'tmp');
    fs.mkdirSync(tmp, { recursive: true });
    const args = ['-loglevel', 'error', '-ss', String(start), '-i', path.join(VID, vid), '-frames:v', String(n), '-vsync', '0'];
    if (w) args.push('-vf', `scale=${w}:-2`);
    args.push(path.join(tmp, '%06d.png'));
    const r = spawnSync('ffmpeg', args, { stdio: 'inherit' });
    if (r.status !== 0) throw new Error(`ffmpeg failed for ${vid}`);
    const files = fs.readdirSync(tmp).filter((f) => f.endsWith('.png')).sort();
    const fd = path.join(d, 'frames');
    fs.mkdirSync(fd);
    const used = new Set(), truth = [];
    for (const f of files) {
      let h;
      do { h = hex(); } while (used.has(h));
      used.add(h);
      fs.renameSync(path.join(tmp, f), path.join(fd, h + '.png'));
      truth.push(h + '.png');
    }
    fs.rmSync(tmp, { recursive: true });
    fs.writeFileSync(path.join(d, 'truth.txt'), truth.join('\n') + '\n');
    console.log(name, truth.length);
  }
}

main();
