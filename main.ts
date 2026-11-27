// png-squeeze-01: lossless PNG re-encoder, written from scratch.
// Reads /input/<id>/image.png (1280x720 RGBA), writes the smallest
// lossless PNG it can to /output/<id>/image.png.
// Strategy: decode -> analyse (palette / grey / alpha reduction) ->
// per-row adaptive filtering (several strategies) -> zlib level 9 ->
// keep the smallest complete PNG. Deterministic: fixed parameters,
// no clock, no randomness.
import { inflateSync, deflateSync } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- CRC32 ----------
const CRC_TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_TABLE[n] = c >>> 0;
}
function crc32(buf, start, end) {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length);
  out.set(type, 4);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc32(out, 4, 8 + data.length));
  return out;
}
function concat(parts) {
  let n = 0;
  for (const p of parts) n += p.length;
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

// ---------- PNG decode (input is RGBA8, non-interlaced) ----------
function decodePng(buf) {
  if (buf[0] !== 0x89 || buf[1] !== 0x50 || buf[2] !== 0x4e || buf[3] !== 0x47) throw new Error('bad PNG signature');
  let pos = 8;
  let w = 0, h = 0, bitDepth = 0, colorType = 0;
  const idat = [];
  while (pos + 8 <= buf.length) {
    const len = (buf[pos] << 24) | (buf[pos + 1] << 16) | (buf[pos + 2] << 8) | buf[pos + 3];
    const type = String.fromCharCode(buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]);
    const data = buf.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      w = (data[0] << 24) | (data[1] << 16) | (data[2] << 8) | data[3];
      h = (data[4] << 24) | (data[5] << 16) | (data[6] << 8) | data[7];
      bitDepth = data[8]; colorType = data[9];
      if (bitDepth !== 8 || colorType !== 6 || data[12] !== 0) throw new Error('unsupported input PNG');
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') break;
    pos += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat));
  const stride = w * 4;
  const rgba = new Uint8Array(w * h * 4);
  let p = 0;
  for (let y = 0; y < h; y++) {
    const f = raw[p++];
    const row = rgba.subarray(y * stride, (y + 1) * stride);
    const prev = y > 0 ? rgba.subarray((y - 1) * stride, y * stride) : null;
    const src = raw.subarray(p, p + stride); p += stride;
    if (f === 0) {
      row.set(src);
    } else if (f === 1) {
      for (let i = 0; i < stride; i++) {
        const left = i >= 4 ? row[i - 4] : 0;
        row[i] = (src[i] + left) & 0xff;
      }
    } else if (f === 2) {
      for (let i = 0; i < stride; i++) row[i] = (src[i] + (prev ? prev[i] : 0)) & 0xff;
    } else if (f === 3) {
      for (let i = 0; i < stride; i++) {
        const left = i >= 4 ? row[i - 4] : 0;
        const up = prev ? prev[i] : 0;
        row[i] = (src[i] + ((left + up) >> 1)) & 0xff;
      }
    } else if (f === 4) {
      for (let i = 0; i < stride; i++) {
        const a = i >= 4 ? row[i - 4] : 0;
        const b = prev ? prev[i] : 0;
        const c = (i >= 4 && prev) ? prev[i - 4] : 0;
        const pa = Math.abs(b - c), pb = Math.abs(a - c), pc = Math.abs(a + b - 2 * c);
        const pr = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
        row[i] = (src[i] + pr) & 0xff;
      }
    } else throw new Error('bad filter ' + f);
  }
  return { w, h, rgba };
}

// ---------- filters ----------
// Filter one row (raw bytes, bpp bytes per pixel) against the previous
// raw row; returns filtered bytes (without the filter-type byte).
function filterRow(cur, prev, bpp, f) {
  const n = cur.length;
  const out = new Uint8Array(n);
  if (f === 0) { out.set(cur); return out; }
  if (f === 1) {
    for (let i = 0; i < n; i++) out[i] = (cur[i] - (i >= bpp ? cur[i - bpp] : 0)) & 0xff;
  } else if (f === 2) {
    for (let i = 0; i < n; i++) out[i] = (cur[i] - (prev ? prev[i] : 0)) & 0xff;
  } else if (f === 3) {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev ? prev[i] : 0;
      out[i] = (cur[i] - ((a + b) >> 1)) & 0xff;
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev ? prev[i] : 0;
      const c = (i >= bpp && prev) ? prev[i - bpp] : 0;
      const pa = b - c < 0 ? c - b : b - c;
      const pb = a - c < 0 ? c - a : a - c;
      const pc = (a + b - 2 * c) < 0 ? 2 * c - a - b : a + b - 2 * c;
      const pr = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
      out[i] = (cur[i] - pr) & 0xff;
    }
  }
  return out;
}
function sadScore(bytes) {
  let s = 0;
  for (let i = 0; i < bytes.length; i++) {
    const v = bytes[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}
const LOG2 = new Float64Array(257);
for (let i = 1; i <= 256; i++) LOG2[i] = Math.log2(i);
function entropyScore(bytes) {
  // estimated bits for this row under a zero-order model, in bytes
  const hist = new Uint32Array(256);
  for (let i = 0; i < bytes.length; i++) hist[bytes[i]]++;
  const n = bytes.length;
  let bits = 0;
  for (let v = 0; v < 256; v++) {
    const c = hist[v];
    if (c) bits += c * (LOG2[n] - LOG2[c]);
  }
  return bits / 8;
}

// Build the filtered byte stream for one representation.
// planes: Uint8Array of row-major pixel data, rowBytes bytes per row.
// mode: 'sad' | 'entropy' | 'paeth'
function buildFiltered(planes, w, h, bpp, mode) {
  const rowBytes = w * bpp;
  const out = new Uint8Array(h * (rowBytes + 1));
  const cands = new Array(5);
  let prev = null;
  for (let y = 0; y < h; y++) {
    const cur = planes.subarray(y * rowBytes, (y + 1) * rowBytes);
    let best = 0;
    if (mode === 'paeth') {
      best = 4;
    } else {
      let bestScore = Infinity;
      for (let f = 0; f < 5; f++) {
        const fb = filterRow(cur, prev, bpp, f);
        cands[f] = fb;
        const s = mode === 'sad' ? sadScore(fb) : entropyScore(fb);
        if (s < bestScore) { bestScore = s; best = f; }
      }
    }
    const fb = mode === 'paeth' ? filterRow(cur, prev, bpp, 4) : cands[best];
    const o = y * (rowBytes + 1);
    out[o] = best;
    out.set(fb, o + 1);
    prev = cur;
  }
  return out;
}

// ---------- PNG encode ----------
function encodePng(w, h, colorType, filtered, plte, trns) {
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, w); dv.setUint32(4, h);
  ihdr[8] = 8; ihdr[9] = colorType; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  const parts = [
    new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk(new Uint8Array([0x49, 0x48, 0x44, 0x52]), ihdr),
  ];
  if (plte) parts.push(chunk(new Uint8Array([0x50, 0x4c, 0x54, 0x45]), plte));
  if (trns) parts.push(chunk(new Uint8Array([0x74, 0x52, 0x4e, 0x53]), trns));
  const z = deflateSync(filtered, { level: 9 });
  parts.push(chunk(new Uint8Array([0x49, 0x44, 0x41, 0x54]), z));
  parts.push(chunk(new Uint8Array([0x49, 0x45, 0x4e, 0x44]), new Uint8Array(0)));
  return concat(parts);
}

// ---------- analysis + representation choice ----------
function analyse(rgba) {
  const n = rgba.length / 4;
  const colorMap = new Map();
  let allGrey = true, allOpaque = true;
  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2], a = rgba[i * 4 + 3];
    if (r !== g || g !== b) allGrey = false;
    if (a !== 255) allOpaque = false;
    if (colorMap.size <= 256) {
      const key = (r << 24) | (g << 16) | (b << 8) | a;
      if (!colorMap.has(key)) colorMap.set(key, colorMap.size);
    }
  }
  return { colorMap, allGrey, allOpaque, paletteSize: colorMap.size };
}

function processImage(rgba, w, h) {
  const { colorMap, allGrey, allOpaque, paletteSize } = analyse(rgba);
  const n = w * h;
  const candidates = [];
  const addCandidate = (colorType, bpp, planes, plte, trns) => {
    for (const mode of ['sad', 'entropy', 'paeth']) {
      const filtered = buildFiltered(planes, w, h, bpp, mode);
      candidates.push(encodePng(w, h, colorType, filtered, plte, trns));
    }
  };
  // palette
  if (paletteSize <= 256) {
    const plte = new Uint8Array(paletteSize * 3);
    const alphas = new Uint8Array(paletteSize);
    for (const [key, idx] of colorMap) {
      plte[idx * 3] = (key >>> 24) & 0xff;
      plte[idx * 3 + 1] = (key >>> 16) & 0xff;
      plte[idx * 3 + 2] = (key >>> 8) & 0xff;
      alphas[idx] = key & 0xff;
    }
    let lastA = -1;
    for (let i = paletteSize - 1; i >= 0; i--) if (alphas[i] !== 255) { lastA = i; break; }
    const trns = lastA >= 0 ? alphas.subarray(0, lastA + 1) : null;
    const idx = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const key = (rgba[i * 4] << 24) | (rgba[i * 4 + 1] << 16) | (rgba[i * 4 + 2] << 8) | rgba[i * 4 + 3];
      idx[i] = colorMap.get(key);
    }
    addCandidate(3, 1, idx, plte, trns);
  }
  // grey
  if (allGrey && allOpaque) {
    const g = new Uint8Array(n);
    for (let i = 0; i < n; i++) g[i] = rgba[i * 4];
    addCandidate(0, 1, g, null, null);
  }
  // grey + alpha
  if (allGrey) {
    const ga = new Uint8Array(n * 2);
    for (let i = 0; i < n; i++) { ga[i * 2] = rgba[i * 4]; ga[i * 2 + 1] = rgba[i * 4 + 3]; }
    addCandidate(4, 2, ga, null, null);
  }
  // RGB
  if (allOpaque) {
    const rgb = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) {
      rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    addCandidate(2, 3, rgb, null, null);
  }
  // RGBA (always)
  addCandidate(6, 4, rgba, null, null);
  let best = candidates[0];
  for (const c of candidates) if (c.length < best.length) best = c;
  return best;
}

for (const id of readdirSync(I).sort()) {
  const { w, h, rgba } = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  const png = processImage(rgba, w, h);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), png);
}
