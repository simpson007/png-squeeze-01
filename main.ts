// png-squeeze-01: lossless PNG re-encoder, written from scratch.
// Reads /input/<id>/image.png (1280x720 RGBA), writes the smallest
// lossless PNG it can to /output/<id>/image.png.
// Strategy: decode -> analyse (palette / grey / alpha reduction) ->
// per-row adaptive filtering (single pass computing all 5 filters,
// scored by zero-order entropy) plus fixed-filter variants ->
// zlib level 9 -> keep the smallest complete PNG. Deterministic:
// fixed parameters, no clock, no randomness.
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

// ---------- filtering ----------
// One pass over a row computing all five filters; returns the five
// filtered rows plus their zero-order entropy costs (in bytes).
function filterRowAll(cur, prev, bpp) {
  const n = cur.length;
  const rows = [new Uint8Array(n), new Uint8Array(n), new Uint8Array(n), new Uint8Array(n), new Uint8Array(n)];
  const hist = [new Uint32Array(256), new Uint32Array(256), new Uint32Array(256), new Uint32Array(256), new Uint32Array(256)];
  const hasPrev = !!prev;
  for (let i = 0; i < n; i++) {
    const x = cur[i];
    const a = i >= bpp ? cur[i - bpp] : 0;
    const b = hasPrev ? prev[i] : 0;
    const c = (i >= bpp && hasPrev) ? prev[i - bpp] : 0;
    const p = b - c;
    const q = a - c;
    const r = a + b - 2 * c;
    const pa = p < 0 ? -p : p, pb = q < 0 ? -q : q, pc = r < 0 ? -r : r;
    const pr = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
    const v0 = x;
    const v1 = (x - a) & 0xff;
    const v2 = (x - b) & 0xff;
    const v3 = (x - ((a + b) >> 1)) & 0xff;
    const v4 = (x - pr) & 0xff;
    rows[0][i] = v0; rows[1][i] = v1; rows[2][i] = v2; rows[3][i] = v3; rows[4][i] = v4;
    hist[0][v0]++; hist[1][v1]++; hist[2][v2]++; hist[3][v3]++; hist[4][v4]++;
  }
  const logN = Math.log2(n);
  const costs = new Float64Array(5);
  for (let f = 0; f < 5; f++) {
    let bits = 0;
    const hf = hist[f];
    for (let v = 0; v < 256; v++) {
      const cnt = hf[v];
      if (cnt) bits += cnt * (logN - Math.log2(cnt));
    }
    costs[f] = bits / 8;
  }
  return { rows, costs };
}

// Build candidate filtered streams for one representation.
// modes: 'ent' (per-row min entropy), 'fix0', 'fix2', 'fix4'.
function buildCandidates(planes, w, h, bpp) {
  const rowBytes = w * bpp;
  const streamLen = h * (rowBytes + 1);
  const streams = {
    ent: new Uint8Array(streamLen),
    fix0: new Uint8Array(streamLen),
    fix2: new Uint8Array(streamLen),
    fix4: new Uint8Array(streamLen),
  };
  let prev = null;
  for (let y = 0; y < h; y++) {
    const cur = planes.subarray(y * rowBytes, (y + 1) * rowBytes);
    const { rows, costs } = filterRowAll(cur, prev, bpp);
    let best = 0;
    for (let f = 1; f < 5; f++) if (costs[f] < costs[best]) best = f;
    const o = y * (rowBytes + 1);
    streams.ent[o] = best;
    streams.ent.set(rows[best], o + 1);
    streams.fix0[o] = 0;
    streams.fix0.set(rows[0], o + 1);
    streams.fix2[o] = 2;
    streams.fix2.set(rows[2], o + 1);
    streams.fix4[o] = 4;
    streams.fix4.set(rows[4], o + 1);
    prev = cur;
  }
  // dedup identical streams
  const uniq = [];
  const names = Object.keys(streams);
  for (let i = 0; i < names.length; i++) {
    let dup = false;
    for (let j = 0; j < i; j++) {
      if (Buffer.compare(Buffer.from(streams[names[i]]), Buffer.from(streams[names[j]])) === 0) { dup = true; break; }
    }
    if (!dup) uniq.push(streams[names[i]]);
  }
  return uniq;
}

// ---------- PNG encode ----------
function encodePng(w, h, colorType, zdata, plte, trns) {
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
  parts.push(chunk(new Uint8Array([0x49, 0x44, 0x41, 0x54]), zdata));
  parts.push(chunk(new Uint8Array([0x49, 0x45, 0x4e, 0x44]), new Uint8Array(0)));
  return concat(parts);
}

// Deflate candidate filtered streams at level 9 and keep the smallest,
// plus a Z_FILTERED try on the winner. (Level 1 ranking mis-ranks
// streams whose level 9 win relies on long matches, so rank at 9.)
function bestDeflate(streams) {
  let best = null;
  let bestStream = null;
  for (const s of streams) {
    const z = deflateSync(s, { level: 9 });
    if (!best || z.length < best.length) { best = z; bestStream = s; }
  }
  const zf = deflateSync(bestStream, { level: 9, strategy: 1 });
  if (zf.length < best.length) best = zf;
  return best;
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
  const reps = [];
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
    reps.push({ colorType: 3, bpp: 1, planes: idx, plte, trns });
  }
  if (allGrey && allOpaque) {
    const g = new Uint8Array(n);
    for (let i = 0; i < n; i++) g[i] = rgba[i * 4];
    reps.push({ colorType: 0, bpp: 1, planes: g, plte: null, trns: null });
  }
  if (allGrey) {
    const ga = new Uint8Array(n * 2);
    for (let i = 0; i < n; i++) { ga[i * 2] = rgba[i * 4]; ga[i * 2 + 1] = rgba[i * 4 + 3]; }
    reps.push({ colorType: 4, bpp: 2, planes: ga, plte: null, trns: null });
  }
  if (allOpaque) {
    const rgb = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) {
      rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    reps.push({ colorType: 2, bpp: 3, planes: rgb, plte: null, trns: null });
  }
  reps.push({ colorType: 6, bpp: 4, planes: rgba, plte: null, trns: null });
  let best = null;
  for (const r of reps) {
    const streams = buildCandidates(r.planes, w, h, r.bpp);
    const z = bestDeflate(streams);
    const png = encodePng(w, h, r.colorType, z, r.plte, r.trns);
    if (!best || png.length < best.length) best = png;
  }
  return best;
}

for (const id of readdirSync(I).sort()) {
  const { w, h, rgba } = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  const png = processImage(rgba, w, h);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), png);
}
