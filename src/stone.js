// 石料体积：主存在 storage buffer，每次改动后把脏区拷进 3D 纹理供硬件三线性采样
import { layout, group, compute } from './gpu.js';
import code from './shaders/stone.wgsl?raw';

const FULL = [384, 512, 384], LOW = [96, 128, 96];
const UNDO_BYTES = 256 << 20;

export class Stone {
  constructor(device, hi) {
    this.d = device; this.k = hi ? 1 : 2; this.dim = FULL.map((n) => n / this.k);
    const [x, y, z] = this.dim;
    this.buf = device.createBuffer({ size: x * y * z * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const tex = (size, format, extra = 0) => device.createTexture({ size, format, dimension: '3d', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | extra });
    this.tex = tex(this.dim, 'rgba8unorm', GPUTextureUsage.COPY_SRC);
    this.target = tex(this.dim, 'r8unorm'); this.targetLow = tex(LOW, 'r8snorm');
    this.smp = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.count = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.countRead = device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.lay = layout(device, ['u', 'sw', 't3', 't3', 't3', 's', 'sw', 'sr']);
    this.brickBuf = device.createBuffer({ size: 48 * 64 * 48 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); this.slabs = null;
    this.ops = []; this.undoList = []; this.undoBytes = 0; this.stroke = null; this.cache = new Map(); this.guard = true; this.low = null;
  }
  async init() { [this.pTime, this.pCarve, this.pCount, this.pBricks] = await Promise.all(['timeline', 'carve', 'count', 'bricks'].map((e) => compute(this.d, code, [this.lay], e))); }

  // —— 雕像数据 ——
  async load(name, onProgress) {
    if (!this.cache.has(name)) this.cache.set(name, name === 'free' ? null : await this.fetch(name, onProgress));
    const t = this.cache.get(name), q = this.d.queue, [x, y, z] = this.dim;
    this.low = t ? t.low : new Int8Array(LOW[0] * LOW[1] * LOW[2]).fill(127);
    q.writeTexture({ texture: this.targetLow }, this.low, { bytesPerRow: LOW[0], rowsPerImage: LOW[1] }, LOW);
    q.writeTexture({ texture: this.target }, t ? t.vol : new Uint8Array(x * y * z).fill(255), { bytesPerRow: x, rowsPerImage: y }, this.dim);
    this.guard = !!t; this.clearUndo(); this.ops = [];
    // 贴近雕像表面的砖块，按 z 分成 6 段轮流打磨
    this.slabs = []; if (t) { const all = []; let n = 0; for (let g = 0; g < 6; g++) { const a = n; for (let bz = g * 8; bz < g * 8 + 8; bz++) for (let by = 0; by < 64; by++) for (let bx = 0; bx < 48; bx++) if (Math.abs(this.low[(bz * 2 * 128 + by * 2) * 96 + bx * 2]) < 20) { all.push(bx + 48 * (by + 64 * bz)); n++; } this.slabs.push([a, n - a]); } q.writeBuffer(this.brickBuf, 0, new Uint32Array(all)); }
    this.schedule = this.plan(!!t);
  }
  async fetch(name, onProgress) {
    const r = await fetch(`${import.meta.env.BASE_URL}statues/${name}.bin`); if (!r.ok) throw new Error('statue ' + r.status);
    const total = +r.headers.get('content-length') || 3e6; let got = 0;
    const meter = new TransformStream({ transform(c, ctl) { got += c.byteLength; onProgress?.(Math.min(got / total, 1)); ctl.enqueue(c); } });
    const raw = new Uint8Array(await new Response(r.body.pipeThrough(meter).pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
    const dv = new DataView(raw.buffer), nb = dv.getUint32(20, true); let o = 24;
    const low = new Int8Array(raw.buffer, o, LOW[0] * LOW[1] * LOW[2]).slice(); o += low.length;
    const idx = new Uint32Array(raw.buffer.slice(o, o + nb * 4)); o += nb * 4;
    const [X, Y, Z] = FULL, vol = new Uint8Array(X * Y * Z);
    // 非边界砖块只需内外符号
    for (let bz = 0; bz < 48; bz++) for (let by = 0; by < 64; by++) for (let bx = 0; bx < 48; bx++) {
      const v = low[(bz * 2 * 128 + by * 2) * 96 + bx * 2] < 0 ? 1 : 255;
      for (let c = 0; c < 8; c++) for (let b = 0; b < 8; b++) { const s = ((bz * 8 + c) * Y + by * 8 + b) * X + bx * 8; vol.fill(v, s, s + 8); }
    }
    const b8 = new Uint8Array(512);
    for (let n = 0; n < nb; n++) {
      for (let v = 0; v < 512; v++) b8[v] = raw[o + v * nb + n];
      for (let v = 64; v < 512; v++) b8[v] += b8[v - 64];
      for (let v = 0; v < 512; v++) if ((v >> 3) & 7) b8[v] += b8[v - 8];
      for (let v = 0; v < 512; v++) if (v & 7) b8[v] += b8[v - 1];
      const i = idx[n], bx = i % 48, by = ((i / 48) | 0) % 64, bz = (i / 3072) | 0;
      for (let c = 0; c < 8; c++) for (let b = 0; b < 8; b++) vol.set(b8.subarray(c * 64 + b * 8, c * 64 + b * 8 + 8), ((bz * 8 + c) * Y + by * 8 + b) * X + bx * 8);
      if ((n & 2047) === 2047) await new Promise((r) => setTimeout(r));
    }
    if (this.k === 1) return { low, vol };
    const [x, y, z] = this.dim, h = new Uint8Array(x * y * z);
    for (let c = 0; c < z; c++) for (let b = 0; b < y; b++) for (let a = 0; a < x; a++) {
      const s = ((c * 2) * Y + b * 2) * X + a * 2; h[(c * y + b) * x + a] = (vol[s] + vol[s + 1] + vol[s + X] + vol[s + X + 1] + vol[s + X * Y] + vol[s + X * Y + 1] + vol[s + X * Y + X] + vol[s + X * Y + X + 1] + 4) >> 3;
    }
    return { low, vol: h };
  }
  lowAt(x, y, z) { const i = (x / 4) | 0, j = (y / 4) | 0, k = (z / 4) | 0; return i < 0 || j < 0 || k < 0 || i > 95 || j > 127 || k > 95 ? 127 : this.low[(k * 128 + j) * 96 + i]; }

  // —— 崩落计划：与着色器同一套沃罗诺伊碎块，在 CPU 上算出每块的崩落时刻 ——
  plan(guided) {
    const out = []; for (const [size, lim, t0, t1, sd] of [[58, 1e9, .02, .34, 0], [26, 17, .26, .60, 20], [11, 5.5, .52, .84, 40]]) {
      for (let k = -1; (k - 1) * size < 384; k++) for (let j = -1; (j - 1) * size < 512; j++) for (let i = -1; (i - 1) * size < 384; i++) {
        const c = [i + .12 + .76 * hash(i, j, k, sd), j + .12 + .76 * hash(i, j, k, sd + 1), k + .12 + .76 * hash(i, j, k, sd + 2)].map((v) => v * size);
        const D = this.lowAt(...c); if (D > lim + 4 || D < -size * .8) continue; const u = .74 * (1 - Math.min(1, Math.max(0, c[1] / 512))) + .26 * hash(i, j, k, sd + 3); out.push({ t: t0 + (t1 - t0) * u, c, size, D });
      } }
    return guided ? out.sort((a, b) => a.t - b.t) : [];
  }
  // 从 a 推进到 b：只重算这段时间里崩落的碎块周围；返回崩落的碎块供特效使用
  advance(a, b) {
    const S = this.schedule; let lo = 0, hi = S.length; while (lo < hi) { const m = (lo + hi) >> 1; if (S[m].t <= a) lo = m + 1; else hi = m; } const cut = [];
    for (; lo < S.length && S[lo].t <= b; lo++) { cut.push(S[lo]); this.ops.push({ kind: 'cell', t: b, c: S[lo].c, r: S[lo].size * 1.85 }); }
    for (const e of [.345, .605, .845]) if (a < e && b >= e) this.sweep = { t: e, z: 0 };
    if (this.sweep) { this.ops.push({ kind: 'slab', t: Math.max(this.sweep.t, b), z: this.sweep.z }); if (++this.sweep.z > 11) this.sweep = null; }
    if (b > .8) this.ops.push({ kind: 'bricks', t: b, g: (this.bg = ((this.bg ?? 0) + 1) % 6) });
    if (b >= 1) { this.sweep = null; this.setTime(1, true); }
    return cut;
  }
  // —— 操作排队 ——（坐标均为全分辨率体素）
  setTime(t, merge) { this.ops = this.ops.filter((o) => o.kind !== 'time'); this.ops.push({ kind: 'time', t, merge }); }
  strike(o) { this.ops.push({ kind: 'carve', ...o }); }
  beginStroke() { this.stroke = []; }
  endStroke() { if (this.stroke?.length) this.undoList.push(this.stroke); this.stroke = null; }
  clearUndo() { for (const s of this.undoList) for (const e of s) e.buf.destroy(); this.undoList = []; this.undoBytes = 0; }
  undo() {
    const s = this.undoList.pop(); if (!s) return false;
    const enc = this.d.createCommandEncoder(), [X, Y] = this.dim;
    for (const e of s.reverse()) {
      const [x, y, z] = e.lo, sz = e.size;
      enc.copyBufferToTexture({ buffer: e.buf, bytesPerRow: sz[0] * 4, rowsPerImage: sz[1] }, { texture: this.tex, origin: e.lo }, sz);
      enc.copyTextureToBuffer({ texture: this.tex, origin: e.lo }, { buffer: this.buf, offset: ((z * Y + y) * X + x) * 4, bytesPerRow: X * 4, rowsPerImage: Y }, sz);
    }
    this.d.queue.submit([enc.finish()]); for (const e of s) { this.undoBytes -= e.buf.size; e.buf.destroy(); } return true;
  }

  op(lo, hi, mode, seed, f) {
    const u = this.d.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true }), a = u.getMappedRange();
    new Uint32Array(a, 0, 8).set([...lo, mode, ...hi, seed]); new Float32Array(a, 32).set([...f, ...this.dim, this.k]); u.unmap(); return u;
  }
  bind(u) { return group(this.d, this.lay, [u, this.buf, this.tex, this.target, this.targetLow, this.smp, this.count, this.brickBuf]); }
  // 返回本帧是否改动了石料
  flush() {
    if (!this.ops.length) return false;
    const [X, Y, Z] = this.dim, ops = this.ops.splice(0, 48), used = [];
    for (const o of ops) {
      const enc = this.d.createCommandEncoder(); let lo = [0, 0, 0], hi = [X, Y, Z], u;
      const tl = (m) => this.op(lo, hi, 0, 0, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, o.t, m ? 1 : 0, 0, 0]);
      if (o.kind === 'time') u = tl(o.merge);
      else if (o.kind === 'slab') { lo[2] = o.z * Z / 12; hi[2] = lo[2] + Z / 12; u = tl(true); }
      else if (o.kind === 'bricks') { lo = [this.slabs[o.g][0], 0, 0]; u = tl(true); lo = [0, 0, o.g * Z / 6]; hi[2] = lo[2] + Z / 6; }
      else if (o.kind === 'cell') { lo = o.c.map((v) => Math.max(0, Math.floor((v - o.r) / this.k))); hi = o.c.map((v, i) => Math.min(this.dim[i], Math.ceil((v + o.r) / this.k))); if (lo.some((v, i) => v >= hi[i])) continue; u = tl(true); }
      else {
        const r = o.r * (o.tool < 3 ? 1.75 : 1.05) + 5; lo = o.p.map((v, i) => Math.max(0, Math.floor((v - r) / this.k))); hi = o.p.map((v, i) => Math.min(this.dim[i], Math.ceil((v + r) / this.k)));
        lo[0] &= ~63; hi[0] = Math.min(X, (hi[0] + 63) & ~63); if (lo.some((v, i) => v >= hi[i])) continue;
        u = this.op(lo, hi, 1, (Math.random() * 1e6) | 0, [...o.p, o.r, ...o.n, o.depth, ...o.t, this.guard && o.guard !== false ? o.g ?? 0 : -99, 0, 0, o.tool, o.power ?? 1]);
      }
      const sz = hi.map((v, i) => v - lo[i]);
      if (this.stroke && o.kind === 'carve') {
        const b = this.d.createBuffer({ size: sz[0] * sz[1] * sz[2] * 4, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        enc.copyTextureToBuffer({ texture: this.tex, origin: lo }, { buffer: b, bytesPerRow: sz[0] * 4, rowsPerImage: sz[1] }, sz);
        this.stroke.push({ buf: b, lo, size: sz }); this.undoBytes += b.size;
        while (this.undoBytes > UNDO_BYTES && this.undoList.length) for (const e of this.undoList.shift()) { this.undoBytes -= e.buf.size; e.buf.destroy(); }
      }
      const p = enc.beginComputePass(); p.setPipeline(o.kind === 'carve' ? this.pCarve : o.kind === 'bricks' ? this.pBricks : this.pTime); p.setBindGroup(0, this.bind(u));
      if (o.kind === 'bricks') { const w = this.k === 1 ? 2 : 1; if (this.slabs[o.g][1]) p.dispatchWorkgroups(this.slabs[o.g][1], w, w * w); } else p.dispatchWorkgroups(...sz.map((s) => Math.ceil(s / 4))); p.end();
      enc.copyBufferToTexture({ buffer: this.buf, offset: ((lo[2] * Y + lo[1]) * X + lo[0]) * 4, bytesPerRow: X * 4, rowsPerImage: Y }, { texture: this.tex, origin: lo }, sz);
      this.d.queue.submit([enc.finish()]); used.push(u);
    }
    this.d.queue.onSubmittedWorkDone().then(() => used.forEach((u) => u.destroy()));
    return true;
  }
  async measure() {
    if (this.busy) return null; this.busy = true;
    try {
      const u = this.op([0, 0, 0], this.dim, 2, 0, new Array(16).fill(0)), enc = this.d.createCommandEncoder();
      enc.clearBuffer(this.count); const p = enc.beginComputePass(); p.setPipeline(this.pCount); p.setBindGroup(0, this.bind(u)); p.dispatchWorkgroups(...this.dim.map((s) => Math.ceil(s / 16))); p.end();
      enc.copyBufferToBuffer(this.count, 0, this.countRead, 0, 32); this.d.queue.submit([enc.finish()]);
      await this.countRead.mapAsync(GPUMapMode.READ); const c = new Uint32Array(this.countRead.getMappedRange()).slice(); this.countRead.unmap(); u.destroy();
      return { excess: c[4] ? c[1] / c[4] : 0, lost: c[2] ? c[3] / c[2] : 0, finish: c[5] ? c[6] / c[5] / 100 : 0, solid: c[0] };
    } finally { this.busy = false; }
  }
}

function hash(x, y, z, s) {
  let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(z, 1440662683) + Math.imul(s, 2246822519)) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0; h = Math.imul(h ^ (h >>> 16), 2654435761) >>> 0; h = (h ^ (h >>> 15)) >>> 0; return (h & 0xffffff) / 16777215;
}
