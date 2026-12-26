// 程序合成的凿石声：钢凿的模态泛音 + 石裂噪声，送入按穹顶尺寸生成的混响
export class Audio {
  constructor() { this.ctx = null; this.on = true; this.last = 0; }
  ensure() {
    if (this.ctx) { if (this.ctx.state === 'suspended') this.ctx.resume(); return; }
    const c = (this.ctx = new (window.AudioContext || window.webkitAudioContext)()), sr = c.sampleRate;
    this.out = c.createGain(); this.out.gain.value = this.on ? .8 : 0; const comp = c.createDynamicsCompressor(); this.out.connect(comp).connect(c.destination);
    const len = sr * 3.4 | 0, ir = c.createBuffer(2, len, sr);
    for (let k = 0; k < 2; k++) { const d = ir.getChannelData(k); let lp = 0; for (let i = 0; i < len; i++) { const t = i / sr, a = Math.min(.85, .25 + t * .3); lp += (Math.random() * 2 - 1 - lp) * (1 - a); d[i] = i < sr * .018 ? 0 : lp * Math.exp(-t * 2.1); } for (const t of [.021, .034, .047, .062]) d[(t + k * .004) * sr | 0] += .5; }
    this.rev = c.createConvolver(); this.rev.buffer = ir; const wet = c.createGain(); wet.gain.value = .5; this.rev.connect(wet).connect(this.out);
    this.bus = c.createGain(); this.bus.connect(this.out); this.bus.connect(this.rev);
    this.noise = c.createBuffer(1, sr * 2, sr); const n = this.noise.getChannelData(0); for (let i = 0; i < n.length; i++) n[i] = Math.random() * 2 - 1;
    const s = c.createBufferSource(); s.buffer = this.noise; s.loop = true; this.sf = c.createBiquadFilter(); this.sf.type = 'bandpass'; this.sf.Q.value = .7; this.sf.frequency.value = 2400; this.sg = c.createGain(); this.sg.gain.value = 0; s.connect(this.sf).connect(this.sg).connect(this.bus); s.start();
  }
  toggle() { this.on = !this.on; if (this.ctx) this.out.gain.setTargetAtTime(this.on ? .8 : 0, this.ctx.currentTime, .05); return this.on; }
  burst(t, f, q, dur, g, type = 'bandpass') { const c = this.ctx, s = c.createBufferSource(), b = c.createBiquadFilter(), a = c.createGain(); s.buffer = this.noise; b.type = type; b.frequency.value = f; b.Q.value = q; a.gain.setValueAtTime(g, t); a.gain.exponentialRampToValueAtTime(1e-4, t + dur); s.connect(b).connect(a).connect(this.bus); s.start(t, Math.random() * 1.5, dur + .02); }
  strike(size = 1, power = 1) {
    if (!this.ctx || !this.on) return; const c = this.ctx, t = c.currentTime; if (t - this.last < .045) return; this.last = t; const j = 1 + (Math.random() - .5) * .08, base = 2350 / Math.sqrt(size) * j;
    [[1, .10, .10], [2.76, .06, .07], [5.4, .035, .04]].forEach(([m, g, d]) => { const o = c.createOscillator(), a = c.createGain(); o.frequency.value = base * m; a.gain.setValueAtTime(g * power, t); a.gain.exponentialRampToValueAtTime(1e-4, t + d * (1 + size * .4)); o.connect(a).connect(this.bus); o.start(t); o.stop(t + .4); });
    this.burst(t, 3800 * j, .8, .035, .5 * power); this.burst(t + .004, 620 / size, 1.1, .09 + .05 * size, .55 * power * size); if (size > 1.4) this.burst(t, 130, .7, .22, 1.1 * power, 'lowpass');
    for (let i = 0; i < 3 * size; i++) this.burst(t + .08 + Math.random() * .4, 3000 + Math.random() * 4000, 6, .02, .05 * Math.random() * power);
  }
  scrape(level, f) { if (!this.ctx) return; const t = this.ctx.currentTime; this.sg.gain.setTargetAtTime(this.on ? level : 0, t, .05); if (f) this.sf.frequency.setTargetAtTime(f, t, .08); }
}
