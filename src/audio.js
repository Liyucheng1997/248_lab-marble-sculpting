// 程序合成的雕刻音效：凿击 = 噪声瞬态 + 石质高频泛音；打磨 = 随速度起伏的摩擦噪声。
export class SculptAudio {
  constructor() {
    this.ctx = null;
    this.scrapeGain = null;
    this.scrapeFilter = null;
  }

  ensure() {
    if (this.ctx) return;
    this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    // 摩擦声常驻链路，靠增益控制启停
    const bufLen = this.ctx.sampleRate * 2;
    const buf = this.ctx.createBuffer(1, bufLen, this.ctx.sampleRate);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < bufLen; i++) ch[i] = Math.random() * 2 - 1;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    this.scrapeFilter = this.ctx.createBiquadFilter();
    this.scrapeFilter.type = 'bandpass';
    this.scrapeFilter.frequency.value = 850;
    this.scrapeFilter.Q.value = 0.8;
    this.scrapeGain = this.ctx.createGain();
    this.scrapeGain.gain.value = 0;
    src.connect(this.scrapeFilter).connect(this.scrapeGain).connect(this.ctx.destination);
    src.start();
  }

  strike(intensity = 1, hard = true) {
    this.ensure();
    const t = this.ctx.currentTime;
    // 噪声瞬态（锤击）
    const dur = hard ? 0.09 : 0.14;
    const buf = this.ctx.createBuffer(1, this.ctx.sampleRate * dur, this.ctx.sampleRate);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < ch.length; i++) {
      ch[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / ch.length, 2.2);
    }
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    const bp = this.ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = (hard ? 2100 : 1100) + Math.random() * 700;
    bp.Q.value = 1.1;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.5 * intensity, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    src.connect(bp).connect(g).connect(this.ctx.destination);
    src.start(t);
    // 石质高频“叮”泛音
    if (hard) {
      const osc = this.ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = 3800 + Math.random() * 2200;
      const og = this.ctx.createGain();
      og.gain.setValueAtTime(0.1 * intensity, t);
      og.gain.exponentialRampToValueAtTime(0.001, t + 0.05);
      osc.connect(og).connect(this.ctx.destination);
      osc.start(t);
      osc.stop(t + 0.06);
    }
  }

  scrape(level) {
    this.ensure();
    const t = this.ctx.currentTime;
    this.scrapeGain.gain.cancelScheduledValues(t);
    this.scrapeGain.gain.setTargetAtTime(Math.min(0.22, level * 0.22), t, 0.05);
    this.scrapeFilter.frequency.setTargetAtTime(650 + level * 900, t, 0.08);
  }

  stopScrape() {
    if (!this.ctx) return;
    this.scrapeGain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.07);
  }
}
