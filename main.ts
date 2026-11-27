// png-squeeze-01: lossless PNG re-encoder, written from scratch.
// Reads /input/<id>/image.png (1280x720 RGBA), writes the smallest
// lossless PNG it can to /output/<id>/image.png.
// Pipeline per image: decode -> analyse (palette / grey / alpha
// reduction) -> per-row adaptive filtering (single pass computing all
// 5 filters, scored by zero-order entropy) plus fixed-filter variants
// -> rank candidates cheaply (zlib level 6), re-encode the winner with
// zlib level 9 -> then re-encode it again with an optimal-parsing
// deflate written here (hash-chain LZ77 with previous-row candidates,
// DP optimal parsing, length-limited Huffman, block splitting) and keep
// whichever PNG is smaller. v5 speed fix: v4 (chains 320/160, nice 80,
// DP 3, both block sizes) scored 737,673 in ~37s locally but the
// server's dev-stage run hit the 60s wall and the entry was rejected.
// v5 shortens the chains (8/8), nice-length 24, 1 DP iteration, 96 KiB
// blocks only, and evaluates only the two smallest-bpp representations:
// practice 712,977 in ~15s locally, ~2.4x faster, leaving ~4x headroom
// against the server wall. Deterministic: fixed parameters, no clock,
// no randomness, no environment input.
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
// Precomputed log2 for counts up to the widest row (5120 bytes RGBA).
const LOG2 = new Float64Array(8192);
for (let i = 1; i < LOG2.length; i++) LOG2[i] = Math.log2(i);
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
  const logN = LOG2[n];
  const costs = new Float64Array(5);
  for (let f = 0; f < 5; f++) {
    let bits = 0;
    const hf = hist[f];
    for (let v = 0; v < 256; v++) {
      const cnt = hf[v];
      if (cnt) bits += cnt * (logN - LOG2[cnt]);
    }
    costs[f] = bits / 8;
  }
  return { rows, costs };
}

// Build candidate filtered streams for one representation, labelled and
// deduplicated: 'ent' (per-row min entropy), 'fix0', 'fix2', 'fix4'.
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
  const out = [];
  const names = Object.keys(streams);
  for (let i = 0; i < names.length; i++) {
    let dup = false;
    for (let j = 0; j < i; j++) {
      if (Buffer.compare(Buffer.from(streams[names[i]]), Buffer.from(streams[names[j]])) === 0) { dup = true; break; }
    }
    if (!dup) out.push({ name: names[i], data: streams[names[i]] });
  }
  return out;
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

// ---------- optimal-parsing deflate (own implementation) ----------
// DEFLATE tables.
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXT = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXT = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

function lenSymbol(len) {
  let lo = 0, hi = 28;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (LEN_BASE[mid] <= len) lo = mid; else hi = mid - 1; }
  return lo;
}
function distSymbol(dist) {
  let lo = 0, hi = 29;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (DIST_BASE[mid] <= dist) lo = mid; else hi = mid - 1; }
  return lo;
}

// Length-limited Huffman lengths: heap tree, then zlib's gen_bitlen
// overflow fix. Note zlib counts EVERY node (leaf and internal) deeper
// than maxLen as overflow; counting leaves only under-corrects.
function huffmanLengths(freq, maxLen) {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const syms = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) { lengths[syms[0]] = 1; return lengths; }
  const heap = [];
  const push = (f, id) => {
    heap.push([f, id]);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p][0] <= heap[i][0]) break;
      const t = heap[p]; heap[p] = heap[i]; heap[i] = t;
      i = p;
    }
  };
  const pop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1, r = l + 1;
        let m = i;
        if (l < heap.length && heap[l][0] < heap[m][0]) m = l;
        if (r < heap.length && heap[r][0] < heap[m][0]) m = r;
        if (m === i) break;
        const t = heap[m]; heap[m] = heap[i]; heap[i] = t;
        i = m;
      }
    }
    return top;
  };
  const left = [], right = [];
  for (const s of syms) push(freq[s], s);
  let nextId = n;
  while (heap.length > 1) {
    const a = pop(), b = pop();
    left[nextId] = a[1]; right[nextId] = b[1];
    push(a[0] + b[0], nextId);
    nextId++;
  }
  const root = heap[0][1];
  const blCount = new Uint32Array(maxLen + 1);
  const stack = [[root, 0]];
  const depthOf = new Map();
  let over = 0;
  while (stack.length) {
    const [id, d] = stack.pop();
    if (d > maxLen) over++;
    if (id < n) {
      depthOf.set(id, d);
      if (d > maxLen) blCount[maxLen]++; else blCount[d]++;
    } else {
      stack.push([left[id], d + 1]);
      stack.push([right[id], d + 1]);
    }
  }
  while (over > 0) {
    let bits = maxLen - 1;
    while (bits > 0 && blCount[bits] === 0) bits--;
    if (bits === 0) break;
    blCount[bits]--;
    blCount[bits + 1] += 2;
    blCount[maxLen]--;
    over -= 2;
  }
  const order = [...syms].sort((a, b) => freq[b] - freq[a] || a - b);
  let idx = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    for (let k = 0; k < blCount[bits]; k++) {
      lengths[order[idx++]] = bits;
    }
  }
  return lengths;
}

function canonicalCodes(lengths) {
  const n = lengths.length;
  let maxLen = 0;
  for (const l of lengths) if (l > maxLen) maxLen = l;
  const blCount = new Uint32Array(maxLen + 1);
  for (const l of lengths) if (l) blCount[l]++;
  const nextCode = new Uint32Array(maxLen + 1);
  let code = 0;
  for (let b = 1; b <= maxLen; b++) {
    code = (code + blCount[b - 1]) << 1;
    nextCode[b] = code;
  }
  const codes = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const l = lengths[i];
    if (l) codes[i] = nextCode[l]++;
  }
  return codes;
}

class BitWriter {
  constructor() { this.bytes = []; this.acc = 0; this.nbits = 0; }
  write(val, len) {
    this.acc |= (val & ((1 << len) - 1)) << this.nbits;
    this.nbits += len;
    while (this.nbits >= 8) {
      this.bytes.push(this.acc & 0xff);
      this.acc >>>= 8;
      this.nbits -= 8;
    }
  }
  finish() {
    if (this.nbits > 0) this.bytes.push(this.acc & 0xff);
    return new Uint8Array(this.bytes);
  }
}
function reverseBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | (code & 1); code >>>= 1; }
  return r;
}

// LZ77 matcher: longest match at every position. Two hash chains
// (3-byte and 4-byte) plus explicit previous-row candidates (rowStride):
// at a run end the recent chain gives only short matches, but the
// previous row often matches for 258 bytes through the row boundary.
const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const CHAIN_LIMIT = 8;
const NICE_LEN = 24;
const DP_ITERS = 1;

function findMatches(data, rowStride) {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const head4 = new Int32Array(65536).fill(-1);
  const prev = new Int32Array(n);
  const prev4 = new Int32Array(n);
  const matchLen = new Uint16Array(n);
  const matchDist = new Uint16Array(n);
  const nearLen = new Uint16Array(n);
  const nearDist = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    if (i + 2 >= n) { prev[i] = -1; prev4[i] = -1; continue; }
    const h = ((data[i] << 10) ^ (data[i + 1] << 5) ^ data[i + 2]) & HASH_MASK;
    const h4 = i + 3 < n ? (((data[i] << 12) ^ (data[i + 1] << 8) ^ (data[i + 2] << 4) ^ data[i + 3]) & 65535) : -1;
    let bestLen = 0, bestDist = 0, bNearLen = 0, bNearDist = 0;
    const maxDist = i < 32768 ? i : 32768;
    if (h4 >= 0) {
      let cand = head4[h4];
      let steps = 0;
      while (cand >= 0 && steps < CHAIN_LIMIT) {
        const dist = i - cand;
        if (dist > maxDist) break;
        steps++;
        if (data[cand] === data[i] && data[cand + 1] === data[i + 1] && data[cand + 2] === data[i + 2] && data[cand + 3] === data[i + 3]) {
          if (bestLen < 4 || data[cand + bestLen] === data[i + bestLen]) {
            let len = 4;
            const maxLen = Math.min(258, n - i);
            while (len < maxLen && data[cand + len] === data[i + len]) len++;
            if (len > bestLen) {
              bestLen = len; bestDist = dist;
              if (len >= 258) break;
            }
            if (dist < 4096 && len > bNearLen) { bNearLen = len; bNearDist = dist; }
          }
        }
        cand = prev4[cand];
        if (bestLen >= NICE_LEN && steps >= 8) break;
      }
    }
    if (bestLen < 8) {
      let cand = head[h];
      let steps = 0;
      while (cand >= 0 && steps < 8) {
        const dist = i - cand;
        if (dist > maxDist) break;
        steps++;
        if (data[cand] === data[i] && data[cand + 1] === data[i + 1] && data[cand + 2] === data[i + 2]) {
          if (bestLen < 3 || data[cand + bestLen] === data[i + bestLen]) {
            let len = 3;
            const maxLen = Math.min(258, n - i);
            while (len < maxLen && data[cand + len] === data[i + len]) len++;
            if (len > bestLen) {
              bestLen = len; bestDist = dist;
              if (len >= 258) break;
            }
            if (dist < 4096 && len > bNearLen) { bNearLen = len; bNearDist = dist; }
          }
        }
        cand = prev[cand];
      }
    }
    if (rowStride > 0 && bestLen < 258) {
      for (let k = 1; k <= 4; k++) {
        const dist = k * rowStride;
        if (dist > maxDist) break;
        const cand = i - dist;
        if (data[cand] === data[i] && data[cand + 1] === data[i + 1] && data[cand + 2] === data[i + 2]) {
          if (bestLen < 3 || data[cand + bestLen] === data[i + bestLen]) {
            let len = 3;
            const maxLen = Math.min(258, n - i);
            while (len < maxLen && data[cand + len] === data[i + len]) len++;
            if (len > bestLen) {
              bestLen = len; bestDist = dist;
              if (len >= 258) break;
            }
            if (dist < 4096 && len > bNearLen) { bNearLen = len; bNearDist = dist; }
          }
        }
      }
    }
    matchLen[i] = bestLen;
    matchDist[i] = bestDist;
    nearLen[i] = bNearLen;
    nearDist[i] = bNearDist;
    prev[i] = head[h];
    head[h] = i;
    if (h4 >= 0) { prev4[i] = head4[h4]; head4[h4] = i; } else prev4[i] = -1;
  }
  return { matchLen, matchDist, nearLen, nearDist };
}

// Optimal parsing DP over one block [start, end).
function parseBlock(data, start, end, m, litCost, lenCost, distCost) {
  const n = end - start;
  const cost = new Float64Array(n + 1).fill(Infinity);
  const prevPos = new Int32Array(n + 1);
  const prevLen = new Int32Array(n + 1);
  const prevDist = new Int32Array(n + 1);
  cost[0] = 0;
  for (let i = 0; i < n; i++) {
    const ci = cost[i];
    if (ci === Infinity) continue;
    const gi = start + i;
    const nl = ci + litCost[data[gi]];
    if (nl < cost[i + 1]) { cost[i + 1] = nl; prevPos[i + 1] = i; prevLen[i + 1] = 0; }
    const ml = m.matchLen[gi];
    if (ml >= 3) {
      const md = m.matchDist[gi];
      const nm = ci + lenCost[ml] + distCost[md];
      const j = i + ml;
      if (nm < cost[j]) { cost[j] = nm; prevPos[j] = i; prevLen[j] = ml; prevDist[j] = md; }
    }
    const nl2 = m.nearLen[gi];
    if (nl2 >= 3 && m.nearDist[gi] !== m.matchDist[gi]) {
      const nd = m.nearDist[gi];
      const nm = ci + lenCost[nl2] + distCost[nd];
      const j = i + nl2;
      if (nm < cost[j]) { cost[j] = nm; prevPos[j] = i; prevLen[j] = nl2; prevDist[j] = nd; }
    }
  }
  const ops = [];
  let j = n;
  while (j > 0) {
    const p = prevPos[j];
    const l = prevLen[j];
    if (l === 0) ops.push({ lit: data[start + p] });
    else ops.push({ len: l, dist: prevDist[j] });
    j = p;
  }
  ops.reverse();
  return { ops, cost: cost[n] };
}

function costsFromLengths(litLengths, distLengths) {
  const litCost = new Float64Array(286);
  for (let i = 0; i < 286; i++) litCost[i] = litLengths[i] || 64;
  const lenCost = new Float64Array(259);
  for (let len = 3; len <= 258; len++) {
    const s = lenSymbol(len);
    lenCost[len] = litCost[257 + s] + LEN_EXT[s];
  }
  const distCost = new Float64Array(32769);
  for (let d = 1; d <= 32768; d++) {
    const s = distSymbol(d);
    distCost[d] = (distLengths[s] || 64) + DIST_EXT[s];
  }
  return { litCost, lenCost, distCost };
}

function countOps(ops) {
  const litFreq = new Uint32Array(286);
  const distFreq = new Uint32Array(30);
  for (const op of ops) {
    if (op.lit !== undefined) litFreq[op.lit]++;
    else {
      litFreq[257 + lenSymbol(op.len)]++;
      distFreq[distSymbol(op.dist)]++;
    }
  }
  litFreq[256]++;
  let anyDist = false;
  for (let i = 0; i < 30; i++) if (distFreq[i]) { anyDist = true; break; }
  if (!anyDist) distFreq[0] = 1;
  return { litFreq, distFreq };
}

function writeBlock(bw, ops, isLast) {
  const { litFreq, distFreq } = countOps(ops);
  const litLengths = huffmanLengths(litFreq, 15);
  const distLengths = huffmanLengths(distFreq, 15);
  let hlit = 286;
  while (hlit > 257 && litLengths[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLengths[hdist - 1] === 0) hdist--;
  const seq = [];
  for (let i = 0; i < hlit; i++) seq.push(litLengths[i]);
  for (let i = 0; i < hdist; i++) seq.push(distLengths[i]);
  const clSyms = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    let run = 1;
    while (i + run < seq.length && seq[i + run] === v) run++;
    let left = run;
    if (v === 0) {
      while (left >= 11) { const take = Math.min(left, 138); clSyms.push([18, take]); left -= take; }
      if (left >= 3) { clSyms.push([17, left]); left = 0; }
      while (left > 0) { clSyms.push([0, 0]); left--; }
    } else {
      clSyms.push([v, 0]); left--;
      while (left >= 3) { const take = Math.min(left, 6); clSyms.push([16, take]); left -= take; }
      while (left > 0) { clSyms.push([v, 0]); left--; }
    }
    i += run;
  }
  const clFreq = new Uint32Array(19);
  for (const [s] of clSyms) clFreq[s]++;
  const clLengths = huffmanLengths(clFreq, 7);
  let hclen = 19;
  while (hclen > 4 && clLengths[CL_ORDER[hclen - 1]] === 0) hclen--;
  const litCodes = canonicalCodes(litLengths);
  const distCodes = canonicalCodes(distLengths);
  const clCodes = canonicalCodes(clLengths);
  bw.write(isLast ? 1 : 0, 1);
  bw.write(2, 2);
  bw.write(hlit - 257, 5);
  bw.write(hdist - 1, 5);
  bw.write(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) bw.write(clLengths[CL_ORDER[k]], 3);
  for (const [s, extra] of clSyms) {
    bw.write(reverseBits(clCodes[s], clLengths[s]), clLengths[s]);
    if (s === 16) bw.write(extra - 3, 2);
    else if (s === 17) bw.write(extra - 3, 3);
    else if (s === 18) bw.write(extra - 11, 7);
  }
  for (const op of ops) {
    if (op.lit !== undefined) {
      bw.write(reverseBits(litCodes[op.lit], litLengths[op.lit]), litLengths[op.lit]);
    } else {
      const ls = lenSymbol(op.len);
      bw.write(reverseBits(litCodes[257 + ls], litLengths[257 + ls]), litLengths[257 + ls]);
      if (LEN_EXT[ls]) bw.write(op.len - LEN_BASE[ls], LEN_EXT[ls]);
      const ds = distSymbol(op.dist);
      bw.write(reverseBits(distCodes[ds], distLengths[ds]), distLengths[ds]);
      if (DIST_EXT[ds]) bw.write(op.dist - DIST_BASE[ds], DIST_EXT[ds]);
    }
  }
  bw.write(reverseBits(litCodes[256], litLengths[256]), litLengths[256]);
}

// Optimal-parsing deflate: one matcher run, then try each block size
// (whole stream and 96 KiB blocks) and keep the smallest raw stream.
function deflateOptimal(data, rowStride) {
  const n = data.length;
  const m = findMatches(data, rowStride);
  let best = null;
  for (const blockSize of [98304]) {
    const bw = new BitWriter();
    const litLengths0 = new Uint8Array(286).fill(8);
    const distLengths0 = new Uint8Array(30).fill(5);
    let { litCost, lenCost, distCost } = costsFromLengths(litLengths0, distLengths0);
    const blocks = blockSize > 0 ? Math.ceil(n / blockSize) : 1;
    for (let b = 0; b < blocks; b++) {
      const start = b * (blockSize || n);
      const end = Math.min(n, start + (blockSize || n));
      let { ops } = parseBlock(data, start, end, m, litCost, lenCost, distCost);
      for (let iter = 0; iter < DP_ITERS; iter++) {
        const { litFreq, distFreq } = countOps(ops);
        const ll = huffmanLengths(litFreq, 15);
        const dl = huffmanLengths(distFreq, 15);
        ({ litCost, lenCost, distCost } = costsFromLengths(ll, dl));
        ops = parseBlock(data, start, end, m, litCost, lenCost, distCost).ops;
      }
      writeBlock(bw, ops, b === blocks - 1);
    }
    const out = bw.finish();
    if (!best || out.length < best.length) best = out;
  }
  return best;
}

function zlibWrap(deflateBytes, raw) {
  // Adler-32 with deferred modulo (NMAX 5552): identical result, far fewer % ops.
  let a = 1, b = 0;
  let i = 0;
  const n = raw.length;
  while (i < n) {
    const end = Math.min(n, i + 5552);
    for (; i < end; i++) { a += raw[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  const out = new Uint8Array(2 + deflateBytes.length + 4);
  out[0] = 0x78; out[1] = 0xda;
  out.set(deflateBytes, 2);
  const adler = ((b << 16) | a) >>> 0;
  out[out.length - 4] = (adler >>> 24) & 0xff;
  out[out.length - 3] = (adler >>> 16) & 0xff;
  out[out.length - 2] = (adler >>> 8) & 0xff;
  out[out.length - 1] = adler & 0xff;
  return out;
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

function buildReps(rgba, w, h) {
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
  return reps;
}

function processImage(rgba, w, h) {
  const reps = buildReps(rgba, w, h);
  // Phase 1: rank representations by their 'ent' stream at zlib level 6.
  // Only the two smallest-bpp reps: a larger rep almost never beats a
  // smaller one, and this skips most filter passes. (v5 speed fix: the
  // server's 60s wall killed v4's 37s run; this build targets ~15s.)
  const repsSorted = [...reps].sort((a, b) => a.bpp - b.bpp).slice(0, 2);
  let bestRep = null;
  let bestRepCands = null;
  let bestEnt6 = Infinity;
  for (const r of repsSorted) {
    const cands = buildCandidates(r.planes, w, h, r.bpp);
    const ent = cands.find((c) => c.name === 'ent');
    const s6 = deflateSync(ent.data, { level: 6 }).length;
    if (s6 < bestEnt6) { bestEnt6 = s6; bestRep = r; bestRepCands = cands; }
  }
  // Phase 2: rank the best rep's filter modes at level 6, re-encode the
  // winner at level 9 (+ a Z_FILTERED try) -> zlib PNG.
  let winStream = null;
  let winL6 = Infinity;
  for (const c of bestRepCands) {
    const s6 = deflateSync(c.data, { level: 6 }).length;
    if (s6 < winL6) { winL6 = s6; winStream = c.data; }
  }
  let bestZ = deflateSync(winStream, { level: 9 });
  const zf = deflateSync(winStream, { level: 9, strategy: 1 });
  if (zf.length < bestZ.length) bestZ = zf;
  let bestPng = encodePng(w, h, bestRep.colorType, bestZ, bestRep.plte, bestRep.trns);
  // Phase 3: optimal-parsing deflate on the winning stream; keep the
  // smaller PNG.
  const rowStride = w * bestRep.bpp + 1;
  const opt = deflateOptimal(winStream, rowStride);
  const optZ = zlibWrap(opt, winStream);
  if (optZ.length < bestZ.length) {
    const optPng = encodePng(w, h, bestRep.colorType, optZ, bestRep.plte, bestRep.trns);
    if (optPng.length < bestPng.length) bestPng = optPng;
  }
  return bestPng;
}

for (const id of readdirSync(I).sort()) {
  const { w, h, rgba } = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  const png = processImage(rgba, w, h);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), png);
}
