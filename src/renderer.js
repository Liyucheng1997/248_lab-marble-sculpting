// 帧图：路径追踪 → 时域累积 → 边缘保持滤波 → 合成/TAA → 特效层 → 辉光与色调
// 镜头静止后转入「成片」模式：带景深与完整抗锯齿的无偏累积
import { layout, group, compute } from './gpu.js';
import common from './shaders/common.wgsl?raw';
import scene from './shaders/scene.wgsl?raw';
import trace from './shaders/trace.wgsl?raw';
import temporal from './shaders/temporal.wgsl?raw';
import atrous from './shaders/atrous.wgsl?raw';
import composite from './shaders/composite.wgsl?raw';
import post from './shaders/post.wgsl?raw';
import pick from './shaders/pick.wgsl?raw';
import { FX } from './fx.js';

const HALTON = Array.from({ length: 16 }, (_, i) => { const h = (n, b) => { let r = 0, f = 1; while (n) { f /= b; r += f * (n % b); n = (n / b) | 0; } return r; }; return [h(i + 1, 2) - .5, h(i + 1, 3) - .5]; });
const SETTLE = 22, BEAUTY_MAX = 2400;

export class Renderer {
  constructor(device, canvas, stone, hi) {
    this.d = device; this.canvas = canvas; this.stone = stone; this.hi = hi;
    this.ctx = canvas.getContext('webgpu'); this.fmt = navigator.gpu.getPreferredCanvasFormat(); this.ctx.configure({ device, format: this.fmt, alphaMode: 'opaque', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    this.ub = device.createBuffer({ size: 19 * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); this.u = new Float32Array(76);
    this.pb = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const both = GPUShaderStage.COMPUTE | GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    this.lay0 = layout(device, ['u', 't3', 's'], both); this.lay0f = this.lay0; this.g0 = group(device, this.lay0, [this.ub, stone.tex, stone.smp]);
    this.fx = new FX(device, this);
    this.maxPixels = hi ? 1.5e6 : .65e6; this.spf = 1; this.static = 0; this.frame = 0; this.jprev = [0, 0]; this.fade = 0;
    this.cam = null; this.prev = null; this.settings = { exposure: 1, bloom: .07, vignette: .55, grain: .018, xray: 0, aperture: .005 };
    this.env = {}; this.pickBusy = false; this.ema = 12;
  }
  async init() {
    const d = this.d, L0 = this.lay0;
    this.lT = layout(d, ['o', 'o', 'o', 'o', 'sw']); this.lH = layout(d, ['t', 't', 't', 't', 't', 't', 't', 'o', 'o']); this.lA = layout(d, ['t', 't', 't', 't', 't', 'o', 'o', 'u']); this.lC = layout(d, ['t', 't', 't', 't', 't', 'o', 'sr', 't3', 't3']); this.lK = layout(d, ['u', 'sw']);
    const FR = GPUShaderStage.FRAGMENT; this.lP = layout(d, ['u', 's', 't', 't', 't'], FR); this.lB = layout(d, [null, 's', null, null, null, 't'], FR);
    const base = common + scene, pm = d.createShaderModule({ code: post });
    const rp = (lay, entry, format, blend) => d.createRenderPipelineAsync({ layout: d.createPipelineLayout({ bindGroupLayouts: [lay] }), vertex: { module: pm, entryPoint: 'vs' }, fragment: { module: pm, entryPoint: entry, targets: [{ format, blend }] } });
    const mixb = { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } };
    [this.pTrace, this.pTemp, this.pAt, this.pComp, this.pMix, this.pPick, this.pPost, this.pDown, this.pUp] = await Promise.all([
      compute(d, base + trace, [L0, this.lT]), compute(d, common + temporal, [L0, this.lH]), compute(d, common + atrous, [L0, this.lA]), compute(d, base + composite, [L0, this.lC]), compute(d, base + composite, [L0, this.lC], 'beautyMix'), compute(d, base + pick, [L0, this.lK]),
      rp(this.lP, 'fs', this.fmt), rp(this.lB, 'down', 'rgba16float'), rp(this.lB, 'up', 'rgba16float', mixb), this.fx.init()]);
    this.steps = [1, 2, 4, 8, 16].map((s, i) => { const b = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true }); new Int32Array(b.getMappedRange()).set([s, i ? 0 : 1, 0, 0]); b.unmap(); return b; });
    this.kb = d.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); this.kh = d.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }); this.kr = d.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); this.gK = group(d, this.lK, [this.kb, this.kh]);
  }
  resize(force) {
    const c = this.canvas, dpr = Math.min(devicePixelRatio || 1, 2), W = Math.max(2, Math.round(c.clientWidth * dpr)), H = Math.max(2, Math.round(c.clientHeight * dpr));
    const s = Math.min(1, Math.sqrt(this.maxPixels / (W * H))), w = Math.max(16, Math.round(W * s)), h = Math.max(16, Math.round(H * s));
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    if (!force && this.w === w && this.h === h) return; this.w = w; this.h = h;
    for (const t of this.tex ?? []) t.destroy(); this.accum?.destroy(); this.tex = [];
    const U = GPUTextureUsage, mk = (x = w, y = h, format = 'rgba16float', usage = U.TEXTURE_BINDING | U.STORAGE_BINDING) => { const t = this.d.createTexture({ size: [x, y], format, usage }); this.tex.push(t); return t; };
    this.diff = mk(); this.spec = mk(); this.N = [mk(), mk()]; this.A = mk(); this.hD = [mk(), mk()]; this.hS = [mk(), mk()]; this.fD = [mk(), mk()]; this.fS = [mk(), mk()]; this.taa = [mk(), mk()]; this.out = mk();
    this.fxT = mk(w, h, 'rgba16float', U.TEXTURE_BINDING | U.RENDER_ATTACHMENT); this.fxD = mk(w, h, 'depth32float', U.RENDER_ATTACHMENT);
    this.mips = []; for (let i = 1; i <= 6; i++) this.mips.push(mk(Math.max(2, w >> i), Math.max(2, h >> i), 'rgba16float', U.TEXTURE_BINDING | U.RENDER_ATTACHMENT));
    this.accum = this.d.createBuffer({ size: w * h * 16, usage: GPUBufferUsage.STORAGE }); this.bg = new Map(); this.static = 0; this.frame = 0;
  }
  G(key, make) { let g = this.bg.get(key); if (!g) this.bg.set(key, (g = make())); return g; }
  traceGroup(c) { return group(this.d, this.lT, [this.diff, this.spec, this.N[c], this.A, this.accum]); }
  invalidate() { this.static = 0; }

  render(cam, dt, time) {
    this.resize(); const d = this.d, S = this.settings, E = this.env, u = this.u;
    const moved = !this.prev || cam.key !== this.prev.key; if (moved) this.static = 0; else this.static += this.static > SETTLE ? this.spf : 1;
    const beauty = this.static > SETTLE, bn = this.static - SETTLE; this.frame++;
    const run = !beauty || bn <= BEAUTY_MAX, j = HALTON[this.frame % 16], pv = this.prev ?? cam;
    const set = (i, a, w = 0) => { u[i * 4] = a[0]; u[i * 4 + 1] = a[1]; u[i * 4 + 2] = a[2]; u[i * 4 + 3] = w; };
    set(0, cam.pos, this.frame); set(1, cam.R, time); set(2, cam.U, beauty ? bn : 0); set(3, cam.F, S.aperture); set(4, pv.pos, cam.focus); set(5, pv.R); set(6, pv.U); set(7, pv.F);
    u.set([this.w, this.h, j[0] * .8, j[1] * .8], 32); set(9, E.sunDir, E.sunSize); set(10, E.sun, E.haze); set(11, E.sky, E.oculus); set(12, E.lampPos, E.lampR); set(13, E.lamp, E.ambient);
    u.set([E.kind, E.mfp, E.finish ?? 0, 0], 56); u.set([...this.stone.dim, 1 / this.stone.dim[1]], 60); u.set([this.jprev[0], this.jprev[1], moved || this.static < 3 ? 28 : 64, S.xray], 64); set(17, [0, 0, 0], 0);
    d.queue.writeBuffer(this.ub, 0, u); d.queue.writeBuffer(this.pb, 0, new Float32Array([S.exposure, S.bloom, S.vignette, S.grain, time % 100, this.fade, this.canvas.width, this.canvas.height]));
    // 成片模式：GPU 有余力时每帧多采几个样本，各自独立提交以更换随机种子
    if (beauty && run) for (let i = 1; i < this.spf; i++) {
      const e = d.createCommandEncoder(), p = e.beginComputePass(), c = this.cur;
      p.setPipeline(this.pTrace); p.setBindGroup(0, this.g0); p.setBindGroup(1, this.G('T' + c, () => this.traceGroup(c))); p.dispatchWorkgroups(Math.ceil(this.w / 8), Math.ceil(this.h / 8)); p.end(); d.queue.submit([e.finish()]);
      u[3] = this.frame + i * 100003; u[11] = bn + i; d.queue.writeBuffer(this.ub, 0, u);
    }
    const enc = d.createCommandEncoder(), gx = Math.ceil(this.w / 8), gy = Math.ceil(this.h / 8), T = (k) => this.taa[k];
    if (run) {
      const c = beauty ? this.cur : (this.cur = (this.cur ?? 0) ^ 1), o = c ^ 1;
      const p = enc.beginComputePass(); p.setBindGroup(0, this.g0);
      const go = (pl, key, make) => { p.setPipeline(pl); p.setBindGroup(1, this.G(key, make)); p.dispatchWorkgroups(gx, gy); };
      go(this.pTrace, 'T' + c, () => this.traceGroup(c));
      if (!beauty) {
        go(this.pTemp, 'H' + c, () => group(d, this.lH, [this.diff, this.spec, this.N[c], this.A, this.hD[o], this.hS[o], this.N[o], this.hD[c], this.hS[c]]));
        for (let i = 0; i < 5; i++) go(this.pAt, 'A' + c + i, () => group(d, this.lA, [i ? this.fD[(i - 1) & 1] : this.hD[c], i ? this.fS[(i - 1) & 1] : this.hS[c], this.N[c], this.A, this.spec, this.fD[i & 1], this.fS[i & 1], this.steps[i]]));
        go(this.pComp, 'C' + c, () => group(d, this.lC, [this.fD[0], this.fS[0], this.N[c], this.A, T(o), T(c), this.accum, this.stone.target, this.stone.targetLow]));
      } else go(this.pMix, 'M' + c, () => group(d, this.lC, [this.fD[0], this.fS[0], this.N[c], this.A, T(c), this.out, this.accum, this.stone.target, this.stone.targetLow]));
      p.end(); this.shown = beauty ? 2 : c; if (!beauty) this.jprev = [j[0] * .8, j[1] * .8];
    }
    const col = this.shown === 2 ? this.out : T(this.shown);
    this.fx.draw(enc, this.fxT.createView(), this.fxD.createView(), this.N[this.cur], this.g0);
    // 辉光
    const pass = (view, pl, g, load) => { const r = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: load ? 'load' : 'clear', storeOp: 'store' }] }); r.setPipeline(pl); r.setBindGroup(0, g); r.draw(3); r.end(); };
    const bl = (t, k) => this.G(k, () => group(d, this.lB, [null, this.stone.smp, null, null, null, t])), M = this.mips;
    pass(M[0].createView(), this.pDown, bl(col, 'b' + this.shown)); for (let i = 1; i < M.length; i++) pass(M[i].createView(), this.pDown, bl(M[i - 1], 'bd' + i));
    for (let i = M.length - 2; i >= 0; i--) pass(M[i].createView(), this.pUp, bl(M[i + 1], 'bu' + i), true);
    pass(this.ctx.getCurrentTexture().createView(), this.pPost, this.G('P' + this.shown, () => group(d, this.lP, [this.pb, this.stone.smp, col, this.fxT, M[0]])));
    d.queue.submit([enc.finish()]); this.prev = cam; this.spp = beauty ? bn : 0;
  }
  // 自适应内部分辨率：只在实时模式里按真实 GPU 耗时调整
  async tune() {
    if (this.tuning || document.hidden) return; this.tuning = true; const beauty = this.static > SETTLE, t = performance.now(); await this.d.queue.onSubmittedWorkDone(); const ms = performance.now() - t, now = performance.now(); this.tuning = false;
    if (beauty) { if (ms < 11 && this.spf < 6) this.spf++; else if (ms > 24 && this.spf > 1) this.spf--; return; }
    this.ema += (ms - this.ema) * .12; this.lastTune ??= now; if (now - this.lastTune < 2500) return;
    if (this.ema > 24 && this.maxPixels > 2.6e5) { this.maxPixels *= .72; this.lastTune = now; } else if (this.ema < 6 && this.maxPixels < (this.hi ? 2.4e6 : 1.2e6)) { this.maxPixels *= 1.25; this.lastTune = now; }
  }
  async pick(o, dir) {
    if (this.pickBusy) return undefined; this.pickBusy = true;
    try {
      const d = this.d; d.queue.writeBuffer(this.kb, 0, new Float32Array([...o, 0, ...dir, 0])); const enc = d.createCommandEncoder(), p = enc.beginComputePass(); p.setPipeline(this.pPick); p.setBindGroup(0, this.g0); p.setBindGroup(1, this.gK); p.dispatchWorkgroups(1); p.end();
      enc.copyBufferToBuffer(this.kh, 0, this.kr, 0, 32); d.queue.submit([enc.finish()]); await this.kr.mapAsync(GPUMapMode.READ); const r = new Float32Array(this.kr.getMappedRange()).slice(); this.kr.unmap();
      return r[3] < 0 ? null : { p: [r[0], r[1], r[2]], t: r[3], n: [r[4], r[5], r[6]], fin: r[7] };
    } finally { this.pickBusy = false; }
  }
}
