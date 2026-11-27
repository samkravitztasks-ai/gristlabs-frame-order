# Notes

`order.js` (Node, run by the `Dockerfile`; one dependency, `pngjs`) treats the task as
two separate problems: **which frames are neighbours**, and **which way time runs**.

## What it does

1. **Load** (`lib/frames.js`, `lib/load.js`). Frames are decoded in parallel with worker
   threads into shared memory. For each frame it keeps a 64px area-averaged colour
   thumbnail, used to compare appearance, and a subsampled grid of untouched
   full-resolution grey pixels (~120k per frame), used for codec artefacts.
2. **Distance** (`lib/distance.js`). L1 between thumbnails. In my tests L1 beat L2,
   greyscale, mean-removed and multi-scale variants. Two codec- and motion-aware
   adjustments:
   - *Bit-identical pixels.* Lossy codecs copy "skip" blocks exactly from frame to frame
     within a GOP. Two frames that share many exactly equal pixels are close in time, even
     when another moment looks just as similar (an empty room, a repeating motion). The
     distance is discounted by the shared fraction.
   - *Local scaling.* Each distance is divided by the two frames' typical distance to
     their 20 nearest neighbours. Without it, a fast burst of motion looks like a "jump"
     and the path prefers a cheap join between unrelated quiet moments.
3. **Path** (`lib/tsp.js`). Shortest Hamiltonian path, solved as a tour with a zero-cost
   dummy city. It starts from a greedy-edge construction, then runs 2-opt and Or-opt over
   nearest-neighbour candidate lists, then iterated local search with double-bridge kicks
   (alternately local and global). On all 21 test clips it finds a path at least as short
   as the true order, and its adjacency matches LKH. The path is then closed into a cycle
   and cut at the join most out of line with the joins around it. Static-camera clips
   often start and end on the same empty scene, and the solver would otherwise glue the
   end to the start.
4. **Direction** (`lib/arrow.js`). Time-reversal cues come from the codec. At a keyframe
   nearly every pixel changes. Right after it, the per-step "fraction of pixels changed"
   and the mean difference *relax* (ramp up from almost zero, or decay from a burst).
   Before it, they sit at steady state. A small linear model on features that flip sign
   under reversal scores this around each detected keyframe spike
   (`tools/train-arrow.js` → `arrow_model.json`).
5. **Shots** (`lib/solve.js`). The path is split at joins that are both visual jumps and
   share no identical pixels (shot cuts). Each piece is oriented on its own evidence, plus
   the evidence at each cut (encoders start a new shot with a keyframe), with a two-state
   Viterbi pass over the chain of pieces.

## How I tested

No real test set was provided, so I built one: 21 shuffled clips (68–596 frames) from 17
public videos (OpenCV samples, Intel IoT sample videos, imageio test data). They cover
H.264 with and without B-frames, MPEG-4 part 2, MS-MPEG4, Cinepak, native and downscaled
sizes, down to 64px wide like the example. `tools/make-dataset.js` builds them (needs
ffmpeg) and `tools/evaluate.js --lovo` scores them. With `--lovo`, the direction model is
retrained for each clip without any clip from the same source video, so the numbers below
come from videos the model never saw.

| | adjacent pairs found (either way) | adjacent & correct direction | Kendall tau | overall direction right |
|---|---|---|---|---|
| template (reverse name order) | ~0 | ~0 | ~0 | coin flip |
| pixel L2 + shortest path | 0.939 | 0.418 | −0.10 | 8/21 |
| **this solution** | **0.971** | **0.791** | **+0.50** | **16/21** |

On clips with keyframe evidence, the direction model is right on 34 of 38 whole sequences
it has not seen (each clip scored both forwards and backwards). In the container, 3,000
frames at 640×360 take ~70 s and ~950 MB on 2 cores. Above 2,500 frames, exact L1 is
computed only between each frame and its 60 nearest neighbours on half-size thumbnails.

## Where it still goes wrong

- **Direction without codec evidence.** If the frames were encoded at high quality (almost
  every pixel changes every frame), heavily rescaled, or come from a codec without skip
  blocks, there is nothing to read and the direction is a coin flip. I tried global
  third-order asymmetry statistics as a fallback. They were right ~75% of the time on
  windows but worse end-to-end, so I took them out: a confident wrong guess costs more
  than no guess. Content cues (people walk forward, water falls, the camera moves
  forward) would need a learned model, and I did not have the data to train one honestly.
- **Order of shots.** Each shot comes out internally right and usually in the right
  direction, but nothing tells me the order of the shots. Megamind's 4 shots are in the
  wrong order (tau −0.16 despite 99% correct directed adjacency).
- **Keyframe "pops" vs fake joins.** In people-detection, a keyframe makes a real join
  look like a jump, and the cycle is cut there instead of at the fake end→start join
  (tau 0.35 despite 98% directed adjacency).
- **Repeating motion / identical moments.** Jump-rope loops (big_buck_bunny, 81%
  adjacency) and long empty-conveyor stretches (bolt-detection, 83%) still zig-zag
  between visually identical moments. Near-ties like these also make a few clips
  sensitive to tiny numerical differences (car-detection at 96px).
- **Small evaluation set.** 17 source videos, mostly static cameras. The thresholds
  (`CUT_REL`, `EQ_ALPHA`, `LOCAL_K`) were chosen on that set and may not transfer to
  archive footage with a different mix.
- **Docker.** My sandbox cannot pull from Docker Hub. I built and ran this exact
  Dockerfile on a stand-in `node:22-slim` made from a local Node 22.23. `npm ci` worked,
  and the image ran with `--network none` on every test clip, the example and edge cases
  (one frame, empty folder, 16-bit/palette/alpha PNGs).
