'use strict';
/**
 * Frame decoding and the two per-frame representations:
 *   thumb: small colour thumbnail (area-averaged), Float32, for appearance distance
 *   grid:  untouched grey pixels on a regular subsampling grid, Uint8, for codec artefacts
 */
const fs = require('fs');
const { PNG } = require('pngjs');

const THUMB = 64;          // long side of appearance thumbnails
const GRID_TARGET = 120000; // approx pixels kept per frame for codec statistics

/** Decode a PNG to 8-bit RGB (alpha composited over black). */
function decodeRGB(path) {
  const png = PNG.sync.read(fs.readFileSync(path));
  const { width: w, height: h, data } = png; // pngjs always gives 8-bit RGBA
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < w * h; i++, j += 4) {
    const a = data[j + 3];
    if (a === 255) {
      rgb[i * 3] = data[j];
      rgb[i * 3 + 1] = data[j + 1];
      rgb[i * 3 + 2] = data[j + 2];
    } else {
      rgb[i * 3] = Math.round((data[j] * a) / 255);
      rgb[i * 3 + 1] = Math.round((data[j + 1] * a) / 255);
      rgb[i * 3 + 2] = Math.round((data[j + 2] * a) / 255);
    }
  }
  return { w, h, rgb };
}

/** Geometry shared by every frame of a video, decided from the first frame. */
function geometry(w, h) {
  const sc = THUMB / Math.max(w, h);
  const tw = sc < 1 ? Math.max(1, Math.round(w * sc)) : w;
  const th = sc < 1 ? Math.max(1, Math.round(h * sc)) : h;
  const step = Math.max(1, Math.floor(Math.sqrt((w * h) / GRID_TARGET)));
  const gw = Math.ceil(w / step);
  const gh = Math.ceil(h / step);
  return { w, h, tw, th, step, gw, gh, thumbLen: tw * th * 3, gridLen: gw * gh };
}

/** Nearest-neighbour resample, only used if a frame's size differs from the first. */
function resizeNearest(img, w, h) {
  const out = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const sy = Math.min(img.h - 1, Math.floor(((y + 0.5) * img.h) / h));
    for (let x = 0; x < w; x++) {
      const sx = Math.min(img.w - 1, Math.floor(((x + 0.5) * img.w) / w));
      const s = (sy * img.w + sx) * 3;
      const d = (y * w + x) * 3;
      out[d] = img.rgb[s];
      out[d + 1] = img.rgb[s + 1];
      out[d + 2] = img.rgb[s + 2];
    }
  }
  return { w, h, rgb: out };
}

/** For each output index: list of [source index, weight] covering its interval (area average). */
function boxWeights(src, dst) {
  const r = src / dst;
  const out = [];
  for (let o = 0; o < dst; o++) {
    const a = o * r;
    const b = (o + 1) * r;
    const ws = [];
    for (let s = Math.floor(a); s < Math.min(src, Math.ceil(b)); s++) {
      const wgt = Math.min(b, s + 1) - Math.max(a, s);
      if (wgt > 1e-12) ws.push([s, wgt / r]);
    }
    out.push(ws);
  }
  return out;
}

function makeThumb(img, g, out, off) {
  const { w, h, rgb } = img;
  if (g.tw === w && g.th === h) {
    for (let i = 0; i < g.thumbLen; i++) out[off + i] = rgb[i];
    return;
  }
  const wx = boxWeights(w, g.tw);
  const wy = boxWeights(h, g.th);
  const tmp = new Float32Array(h * g.tw * 3);
  for (let y = 0; y < h; y++) {
    const row = y * w * 3;
    for (let ox = 0; ox < g.tw; ox++) {
      let r = 0, gg = 0, b = 0;
      for (const [s, wt] of wx[ox]) {
        const p = row + s * 3;
        r += rgb[p] * wt; gg += rgb[p + 1] * wt; b += rgb[p + 2] * wt;
      }
      const q = (y * g.tw + ox) * 3;
      tmp[q] = r; tmp[q + 1] = gg; tmp[q + 2] = b;
    }
  }
  for (let oy = 0; oy < g.th; oy++) {
    for (let ox = 0; ox < g.tw; ox++) {
      let r = 0, gg = 0, b = 0;
      for (const [s, wt] of wy[oy]) {
        const p = (s * g.tw + ox) * 3;
        r += tmp[p] * wt; gg += tmp[p + 1] * wt; b += tmp[p + 2] * wt;
      }
      const q = off + (oy * g.tw + ox) * 3;
      out[q] = r; out[q + 1] = gg; out[q + 2] = b;
    }
  }
}

function makeGrid(img, g, out, off) {
  const { w, rgb } = img;
  let k = off;
  for (let y = 0; y < img.h; y += g.step) {
    for (let x = 0; x < w; x += g.step) {
      const p = (y * w + x) * 3;
      // ITU-R 601 luma, same integer formula as PIL's convert("L")
      out[k++] = (rgb[p] * 19595 + rgb[p + 1] * 38470 + rgb[p + 2] * 7471 + 0x8000) >> 16;
    }
  }
}

/** Decode one file into slot `i` of the shared thumb/grid arrays. */
function loadInto(path, g, T, G, i) {
  let img = decodeRGB(path);
  if (img.w !== g.w || img.h !== g.h) img = resizeNearest(img, g.w, g.h);
  makeThumb(img, g, T, i * g.thumbLen);
  makeGrid(img, g, G, i * g.gridLen);
}

module.exports = { decodeRGB, geometry, loadInto, THUMB, GRID_TARGET };
