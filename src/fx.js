// 碎石物理、石尘、工具网格与特效层绘制
import { layout } from './gpu.js';
import common from './shaders/common.wgsl?raw';
import scene from './shaders/scene.wgsl?raw';
import code from './shaders/fx.wgsl?raw';

const MAX = 1400, DUST = 220, MOTES = 520, FLOOR = -1.7;
const PLINTH = 0.66;

function lathe(prof, seg, mat, out, facet = 0) {
  for (let i = 0; i < prof.length - 1; i++) for (let j = 0; j < seg; j++) {
    const [y0, r0] = prof[i], [y1, r1] = prof[i + 1], q = [];
    for (const [y, r, a] of [[y0, r0, j], [y1, r1, j], [y1, r1, j + 1], [y0, r0, j + 1]]) { const t = (a / seg) * Math.PI * 2; q.push([Math.cos(t) * r, y, Math.sin(t) * r, t]); }
    const nr = y1 - y0, ny = r0 - r1, l = Math.hypot(nr, ny) || 1, mid = ((j + .5) / seg) * Math.PI * 2;
    for (const k of [0, 1, 2, 0, 2, 3]) { const t = facet ? mid : q[k][3]; out.push(q[k][0], q[k][1], q[k][2], (Math.cos(t) * nr) / l, ny / l, (Math.sin(t) * nr) / l, mat); }
  }
}

export class FX {
  constructor(device, r) {
    this.d = device; this.r = r;
    this.chips = []; this.puffs = []; this.settled = 0;
    const vb = (n) => device.createBuffer({ size: n, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.chipBuf = vb(MAX * 48); this.chipData = new Float32Array(MAX * 12);
    this.dustBuf = vb(DUST * 32); this.dustData = new Float32Array(DUST * 8);
    this.uni = device.createBuffer({ size: 4 * 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); this.ud = new Float32Array(80);
    const ch = [], ma = [];
    // 八棱钢凿：尖在原点，沿 +y
    lathe([[0, .0004], [.018, .0045], [.05, .0085], [.075, .0095]], 8, 0, ch, 1); lathe([[.075, .0095], [.27, .0105], [.285, .0125], [.30, .0135], [.306, .0115], [.306, 0]], 8, 0, ch, 1);
    // 石匠木槌：钟形槌头，柄沿 -x 方向后面用矩阵摆
    lathe([[0, 0], [0, .034], [.006, .042], [.05, .050], [.10, .052], [.13, .044], [.138, .028], [.138, 0]], 40, 1, ma); lathe([[-.19, 0], [-.19, .010], [-.18, .0135], [-.10, .012], [0, .0125]], 20, 1, ma);
    this.nCh = ch.length / 7; this.nMa = ma.length / 7; this.toolBuf = vb((ch.length + ma.length) * 4); device.queue.writeBuffer(this.toolBuf, 0, new Float32Array([...ch, ...ma]));
    this.tool = { on: 0, pos: [0, 0, 0], axis: [0, 1, 0], hit: 0 }; this.ring = { on: 0, pos: [0, 0, 0], n: [0, 1, 0], r: .05, col: [2.2, 1.5, .8] };
  }
  async init() {
    const d = this.d, vis = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    this.lay = layout(d, ['tu', 'u'], vis);
    const module = d.createShaderModule({ code: common + scene + code }), pl = d.createPipelineLayout({ bindGroupLayouts: [this.r.lay0f, this.lay] });
    const over = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
    const mk = (v, f, buffers, topology, depth) => d.createRenderPipelineAsync({ layout: pl, vertex: { module, entryPoint: v, buffers }, fragment: { module, entryPoint: f, targets: [{ format: 'rgba16float', blend: over }] }, primitive: { topology }, depthStencil: { format: 'depth32float', depthWriteEnabled: depth, depthCompare: 'less' } });
    const f4 = (n, step, off = 0) => ({ arrayStride: n * 16, stepMode: step, attributes: Array.from({ length: n }, (_, i) => ({ shaderLocation: i, offset: i * 16, format: 'float32x4' })) });
    [this.pChip, this.pDust, this.pMote, this.pTool, this.pRing] = await Promise.all([
      mk('chipV', 'chipF', [f4(3, 'instance')], 'triangle-list', true), mk('dustV', 'dustF', [f4(2, 'instance')], 'triangle-strip', false), mk('moteV', 'moteF', [], 'triangle-strip', false),
      mk('toolV', 'toolF', [{ arrayStride: 28, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }, { shaderLocation: 2, offset: 24, format: 'float32' }] }], 'triangle-list', true),
      mk('ringV', 'ringF', [], 'triangle-strip', false)]);
  }
  burst(p, n, count, power, size, color = [.86, .84, .8]) {
    for (let i = 0; i < count; i++) {
      if (this.chips.length >= MAX) { const k = this.chips.findIndex((c) => c.rest); this.chips.splice(k < 0 ? 0 : k, 1); }
      const s = size * (.25 + Math.random() ** 3 * 1.3), v = [0, 1, 2].map((a) => (n[a] * (.5 + Math.random()) + (Math.random() - .5) * 1.3) * power); v[1] += power * .35;
      const j = .88 + Math.random() * .16;
      this.chips.push({ p: p.map((c) => c + (Math.random() - .5) * size * 2), v, w: [0, 0, 0].map(() => (Math.random() - .5) * 26), q: [0, 0, 0, 1], s, sd: (Math.random() * 9999) | 0, c: color.map((x) => x * j), rest: false });
    }
  }
  puff(p, n, k, size = .09) {
    for (let i = 0; i < k; i++) { if (this.puffs.length >= DUST) this.puffs.shift();
      this.puffs.push({ p: p.map((c) => c + (Math.random() - .5) * .03), v: n.map((c) => c * (.12 + Math.random() * .25) + (Math.random() - .5) * .12), t: 0, life: 1.6 + Math.random() * 2.2, s: size * (.5 + Math.random()), a: .10 + Math.random() * .12, sd: Math.random() }); }
  }
  clear() { this.chips = []; this.puffs = []; }
  get active() { return this.puffs.length > 0 || this.chips.some((c) => !c.rest); }
  update(dt) {
    for (const c of this.chips) {
      if (c.rest) continue;
      c.v[1] -= 6.2 * dt; for (let a = 0; a < 3; a++) c.p[a] += c.v[a] * dt;
      const [x, y, z, w] = c.q, [a, b, g] = c.w.map((k) => k * dt * .5); const q = [x + a * w + b * z - g * y, y + b * w + g * x - a * z, z + g * w + a * y - b * x, w - a * x - b * y - g * z], l = Math.hypot(...q); c.q = q.map((k) => k / l);
      const r = Math.hypot(c.p[0], c.p[2]), fl = r < PLINTH && c.p[1] > -.12 ? 0 : FLOOR, h = c.s * .45;
      if (c.p[1] < fl + h && c.v[1] < 0) { c.p[1] = fl + h; c.v[1] *= -.28; c.v[0] *= .55; c.v[2] *= .55; c.w = c.w.map((k) => k * .5); if (Math.hypot(...c.v) < .16) { c.rest = true; } }
      // 石料本体的粗略占位，避免碎石穿进去
      if (fl === 0 && Math.abs(c.p[0]) < .2 && Math.abs(c.p[2]) < .2 && c.p[1] < .1) { c.v[0] += Math.sign(c.p[0] || 1) * 2 * dt; c.v[2] += Math.sign(c.p[2] || 1) * 2 * dt; c.rest = false; }
    }
    this.puffs = this.puffs.filter((d) => { d.t += dt; for (let a = 0; a < 3; a++) { d.p[a] += d.v[a] * dt; d.v[a] *= 1 - 1.6 * dt; } d.v[1] -= .012 * dt; return d.t < d.life; });
    this.tool.hit = Math.max(0, this.tool.hit - dt * 5.5);
  }
  matrices() {
    const u = this.ud; u.fill(0); const T = this.tool;
    const basis = (y, hint) => { let x = cross(hint, y), l = Math.hypot(...x); if (l < .1) { x = cross([1, 0, 0], y); l = Math.hypot(...x); } x = x.map((k) => k / l); return [x, y, cross(x, y)]; };
    const put = (i, [x, y, z], p, s, col = [0, 0, 0, 0]) => u.set([...x.map((k) => k * s), 0, ...y.map((k) => k * s), 0, ...z.map((k) => k * s), 0, ...p, 1, ...col], i * 20);
    const y = T.axis, B = basis(y, [0, 0, 1]), e = Math.sin(Math.min(T.hit, 1) * Math.PI) ;
    const s = T.on ? T.scale ?? 1 : 0; const tip = T.pos.map((c, a) => c + y[a] * e * .006); put(0, B, tip, s);
    // 槌：绕手柄末端挥动，hit=1 为接触
    const sw = T.hit > 0 ? (T.hit > .8 ? (1 - T.hit) * 5 : 1) : .85, ang = sw * .75, X = B[0], c = Math.cos(ang), n = Math.sin(ang);
    const head = tip.map((k, a) => k + y[a] * (.306 + .052) * s), hd = X.map((k, a) => k * c + y[a] * n), up = y.map((k, a) => k * c - X[a] * n), piv = head.map((k, a) => k - X[a] * .26 * s);
    const hp = piv.map((k, a) => k + hd[a] * .20 * s); put(1, [up.map((k) => -k), hd, cross(up.map((k) => -k), hd)], hp, s);
    const R = this.ring, rb = basis(R.n, [0, 0, 1]); put(3, rb, R.pos.map((k, a) => k + R.n[a] * .004), R.on ? R.r : 0, [...R.col, R.on]);
    this.d.queue.writeBuffer(this.uni, 0, u);
  }
  draw(enc, target, depth, tN, g0) {
    this.matrices(); const cd = this.chipData, dd = this.dustData;
    this.chips.forEach((c, i) => cd.set([...c.p, c.s, ...c.q, c.sd, ...c.c], i * 12)); this.puffs.forEach((p, i) => { const k = p.t / p.life; dd.set([...p.p, p.s * (.5 + 2.2 * Math.sqrt(k)), p.a * Math.min(k * 8, 1) * (1 - k) ** 1.5, 0, 0, p.sd], i * 8); });
    if (this.chips.length) this.d.queue.writeBuffer(this.chipBuf, 0, cd, 0, this.chips.length * 12); if (this.puffs.length) this.d.queue.writeBuffer(this.dustBuf, 0, dd, 0, this.puffs.length * 8);
    if (this.gN !== tN) { this.gN = tN; this.g = this.d.createBindGroup({ layout: this.lay, entries: [{ binding: 0, resource: tN.createView() }, { binding: 1, resource: { buffer: this.uni } }] }); }
    const p = enc.beginRenderPass({ colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }], depthStencilAttachment: { view: depth, depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 1 } });
    p.setBindGroup(0, g0); p.setBindGroup(1, this.g);
    if (this.chips.length) { p.setPipeline(this.pChip); p.setVertexBuffer(0, this.chipBuf); p.draw(24, this.chips.length); }
    if (this.tool.on) { p.setPipeline(this.pTool); p.setVertexBuffer(0, this.toolBuf); p.draw(this.nCh, 1, 0, 0); if (this.tool.mallet) p.draw(this.nMa, 1, this.nCh, 1); }
    if (this.ring.on) { p.setPipeline(this.pRing); p.draw(4); }
    if (this.puffs.length) { p.setPipeline(this.pDust); p.setVertexBuffer(0, this.dustBuf); p.draw(4, this.puffs.length); }
    p.setPipeline(this.pMote); p.draw(4, MOTES); p.end();
  }
}
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
