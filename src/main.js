import { initGPU } from './gpu.js';
import { Stone } from './stone.js';
import { Renderer } from './renderer.js';
import { cross } from './fx.js';
import { Audio } from './audio.js';
import { exportSTL } from './export.js';

const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const Q = new URLSearchParams(location.search), calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const VOX = 1 / 512;                                             // 全分辨率体素的世界尺寸
const lerp = (a, b, t) => a + (b - a) * t, clamp = (x, a, b) => Math.min(b, Math.max(a, x));

const WORKS = { apollo: '阿波罗', veiled: '蒙纱贞女', nike: '胜利女神', free: '自由创作' };
const STONES = [['卡拉拉', '#e4e1da', 1.1], ['金脉白', '#d9c7a4', 1.3], ['黑金花', '#26262a', .4], ['玫瑰', '#cf9a8a', 1.9], ['青铜', '#8a5a2c', 0]];
const TOOLS = [
  { id: 'pitch', name: '劈凿', r: 52, depth: 44, gap: 330, tool: 0, key: 'M6 3h5v8l3 3v2H6zM6 19h8M17 8l3-2M18 12h3', size: 2.1, g: 7 },
  { id: 'point', name: '尖凿', r: 23, depth: 20, gap: 150, tool: 0, key: 'M10 3h4v12l-2 6-2-6zM10 7h4', size: 1, g: 2 },
  { id: 'claw', name: '齿凿', r: 21, depth: 9, gap: 115, tool: 1, key: 'M10 3h4v8l3 4H7l3-4zM7 15v5l2-2 1.7 2 1.3-2 1.3 2 1.7-2 2 2v-5', size: .7, g: .2 },
  { id: 'flat', name: '平凿', r: 21, depth: 6, gap: 110, tool: 2, key: 'M10 3h4v9l3 5H7l3-5zM7 17v3h10v-3', size: .7, g: 0 },
  { id: 'rasp', name: '锉刀', r: 24, depth: 0, gap: 42, tool: 3, key: 'M9 3h6v13l-3 5-3-5zM9 7l6 2M9 10l6 2M9 13l6 2', soft: true },
  { id: 'polish', name: '抛光', r: 28, depth: 0, gap: 42, tool: 4, key: 'M5 13c0-3 3-5 7-5s7 2 7 5-3 5-7 5-7-2-7-5zM17 3v3M15.5 4.500h3M21 7v2M20 8h2', soft: true },
];
// 成像时镜头停留的位置：正面方位角、距离、视线高度
const FRAME = { apollo: { th: .1, d: 2.0, y: .52 }, veiled: { th: -.05, d: 1.95, y: .54 }, nike: { th: .55, d: 2.5, y: .42 }, free: { th: .5, d: 2.7, y: .4 } };
const LIGHTS = {
  天光: { sun: [9, 7.5, 5.6], sky: [1.5, 1.9, 2.5], lamp: [.55, .8, 1.25], lampPos: [-2.2, 1.2, 1.6], lampR: .25, ambient: .04, haze: .013, ex: .43, el: 48 },
  黄昏: { sun: [11, 4.7, 1.6], sky: [1.9, 1.1, .8], lamp: [.30, .42, .95], lampPos: [-2.2, 1.4, 1.2], lampR: .4, ambient: .022, haze: .022, ex: .5, el: 38 },
  烛夜: { sun: [.55, .8, 1.45], sky: [.16, .24, .42], lamp: [1.5, .66, .2], lampPos: [-.95, .62, 1.05], lampR: .05, ambient: .006, haze: .02, ex: 1.0, el: 56 },
  展厅: { sun: [0, 0, 0], sky: [3.2, 3.4, 3.8], lamp: [9.5, 9, 8.3], lampPos: [-1.9, 1.9, 1.1], lampR: .35, ambient: .035, haze: 0, ex: .66, el: 70 },
};

const S = { tool: 1, size: 1, T: 0, playing: false, work: Q.get('s') ?? 'apollo', light: '天光', az: 78, el: 48, kind: 0, mfp: 1.1, ev: 0, xray: 0, xrayOn: false, mode: null, intro: true, dirty: true, xh: 0 };
const cam = { th: .55, ph: .08, d: 2.75, y: .44, x: 0 }, goal = { ...cam };
const canvas = $('#view'), audio = new Audio();
let stone, R, device, hover = null, ptr = null, strokeT = 0, lastP = null, needPick = false, focus = 2.4, env, envGoal, toastT, prog = { excess: 1, finish: 0 }, camObj, needsFocus = false;

// —— 相机 ——
function buildCam() {
  const as = canvas.clientWidth / Math.max(canvas.clientHeight, 1), f = Math.tan((as < 1 ? 44 : 30) * Math.PI / 360), ct = Math.cos(cam.th), st = Math.sin(cam.th), cp = Math.cos(cam.ph), sp = Math.sin(cam.ph);
  const F = [-st * cp, -sp, -ct * cp], Rt = [ct, 0, -st], U = cross(Rt, F), tg = [Rt[0] * cam.x, cam.y, Rt[2] * cam.x], pos = tg.map((c, i) => c - F[i] * cam.d);
  return { pos, F, R: Rt.map((c) => c * f * as), U: U.map((c) => c * f), focus, key: [cam.th, cam.ph, cam.d, cam.y, cam.x, as].map((v) => v.toFixed(5)).join() };
}
function rayAt(x, y) { const c = camObj ?? buildCam(), r = canvas.getBoundingClientRect(), a = ((x - r.left) / r.width) * 2 - 1, b = 1 - ((y - r.top) / r.height) * 2, d = c.F.map((f, i) => f + c.R[i] * a + c.U[i] * b), l = Math.hypot(...d); return [c.pos, d.map((k) => k / l)]; }
function moveCam(dt) {
  let live = false; const k = 1 - Math.exp(-dt * (S.fly ? 1.7 : 9));
  for (const a of ['th', 'ph', 'd', 'y', 'x']) { const e = goal[a] - cam[a]; if (Math.abs(e) > 2e-4) { cam[a] += e * k; live = true; } else cam[a] = goal[a]; }
  if (!live) { S.fly = false; } if (live) needsFocus = true; return live;
}

// —— 光 ——
const sunDir = (az, el) => { const a = az * Math.PI / 180, e = el * Math.PI / 180; return [Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)]; };
function makeEnv() { const L = LIGHTS[S.light]; return { sunDir: sunDir(S.az, S.el), sunSize: .011, oculus: 1.25, sun: L.sun, sky: L.sky, lamp: L.lamp, lampPos: L.lampPos, lampR: L.lampR, ambient: L.ambient, haze: L.haze, ex: L.ex * 2 ** S.ev, kind: S.kind, mfp: S.mfp * (S.work === 'nike' ? .6 : 1), finish: 0 }; }
function moveEnv(dt) {
  if (!env) { env = structuredClone(envGoal); return true; } const k = 1 - Math.exp(-dt * 6); let live = false;
  for (const n in envGoal) { const g = envGoal[n]; if (n === 'kind' || n === 'ex') { if (env[n] !== g) { live ||= n === 'kind'; env[n] = n === 'ex' ? lerp(env[n], g, k) : g; } continue; }
    if (Array.isArray(g)) g.forEach((v, i) => { const e = v - env[n][i]; if (Math.abs(e) > 2e-3) { env[n][i] += e * k; live = true; } else env[n][i] = v; }); else { const e = g - env[n]; if (Math.abs(e) > 1e-4) { env[n] += e * k; live = true; } else env[n] = g; } }
  const l = Math.hypot(...env.sunDir); env.sunDir = env.sunDir.map((c) => c / l); return live;
}
function setSun(az, el) { S.az = ((az + 540) % 360) - 180; S.el = clamp(el, 33, 86); envGoal = makeEnv(); const r = ((90 - S.el) / 57) * 50, a = S.az * Math.PI / 180, b = $('#dial b'); b.style.left = 50 + Math.sin(a) * r + '%'; b.style.top = 50 + Math.cos(a) * r + '%'; }

// —— 雕刻 ——
const world2vox = (p) => [p[0] / VOX + 192, p[1] / VOX, p[2] / VOX + 192], unit = (v) => { const l = Math.hypot(...v) || 1; return v.map((c) => c / l); };
const COLORS = [[.88, .86, .82], [.86, .8, .7], [.1, .1, .11], [.8, .58, .5], [.35, .22, .12]];
function strike(h) {
  const t = TOOLS[S.tool], q = world2vox(h.p), move = lastP ? h.p.map((c, i) => c - lastP[i]) : [0, 0, 0]; let tan = Math.hypot(...move) > .004 ? move : camObj.R; const dn = tan.reduce((s, c, i) => s + c * h.n[i], 0); tan = tan.map((c, i) => c - h.n[i] * dn); if (Math.hypot(...tan) < 1e-3) tan = cross(h.n, [0, 1, .01]);
  lastP = h.p; const r = t.r * S.size;
  stone.strike({ p: q, r, n: unit(h.n), t: unit(tan), depth: t.depth * S.size, tool: t.tool, g: t.g, power: t.soft ? .8 : 1 });
  if (!t.soft) { R.fx.burst(h.p, h.n, Math.round(5 + 9 * t.size), .75 + t.size * .35, r * VOX * .34, COLORS[S.kind]); R.fx.puff(h.p, h.n, 1 + Math.round(t.size * 2), r * VOX * 1.4); R.fx.tool.hit = 1; audio.strike(t.size * S.size, .8); }
  else { if (Math.random() < .25) R.fx.puff(h.p, h.n, 1, .05); audio.scrape(.10, t.id === 'polish' ? 5200 : 2300); }
  S.dirty = S.hand = true;
}
async function pickAt(e) { const h = await R.pick(...rayAt(e.x, e.y)); if (h !== undefined) hover = h; return h; }

// —— 时间轴 ——
const range = (el, v) => { if (v !== undefined) el.value = v; el.style.setProperty('--p', ((el.value - el.min) / (el.max - el.min)) * 100 + '%'); };
function showT() { range($('#time'), S.T); $('#pct').textContent = Math.round(S.T * 100) + '%'; }
function play(on) { S.playing = on; document.body.classList.toggle('playing', on); if (on) { audio.ensure(); if (S.T >= .995) { S.T = 0; S.hand = false; stone.setTime(0, false); } S.touchedCam = false; const f = FRAME[S.work].th; S.th0 = goal.th; S.th1 = f + Math.PI * 2 * Math.ceil((goal.th + 2.5 * (1 - S.T) - f) / (Math.PI * 2)); S.th0 = lerp(S.th1, S.th0, 1 / Math.max(1 - S.T, .05)); } }
function flyChips(cut) {                                          // 碎石从真正崩落的那几块石头处迸出
  let loud = 0; const pick = cut.length > 5 ? cut.filter(() => Math.random() < 5 / cut.length) : cut;
  for (const { c, size, D } of pick) { if (D < -size * .3 || c[0] < 0 || c[0] > 384 || c[2] < 0 || c[2] > 384 || c[1] > 520) continue; const p = [(c[0] - 192) * VOX, c[1] * VOX, (c[2] - 192) * VOX], N = unit([p[0], .12, p[2]]), z = size / 26;
    R.fx.burst(p, N, 3 + Math.round(z * 5), .55 + z * .35, size * VOX * .30, COLORS[S.kind]); if (size > 20 || Math.random() < .25) R.fx.puff(p, N, 1, Math.min(size * VOX * 1.5, .11)); loud = Math.max(loud, z); }
  if (loud) audio.strike(clamp(loud, .5, 2.1), .3 + .3 * Math.random()); audio.scrape(S.T > .84 && S.T < .995 ? .05 : 0, 2600 + 3000 * Math.max(0, S.T - .84) / .16);
}
async function measure() {
  if (!S.dirty || S.playing || S.mode === 'scrub' || S.mode === 'carve') return; S.dirty = false; const m = await stone.measure(); if (!m) { S.dirty = true; return; } prog = m;
  if (S.hand && S.work !== 'free') { S.T = clamp(m.excess > .012 ? .62 * (1 - m.excess) : .62 + .38 * clamp(m.finish / .8, 0, 1), 0, 1); showT(); if (m.excess < .012 && !S.told) { S.told = 1; toast('雕像已经露出来了，换平凿和抛光收尾'); } }
}

// —— 主循环 ——
let last = performance.now(), clock = 0, mt = 0;
function frame(now) {
  requestAnimationFrame(frame); step(clamp((now - last) / 1000, .001, .05)); last = now;
}
function step(dt) {
  clock += dt;
  if (S.intro && !calm) goal.th += dt * .09; else if (S.playing && !calm && !S.touchedCam) { const e = S.T, z = clamp((e - .8) / .2, 0, 1); goal.th = lerp(S.th0, S.th1, e); goal.d = lerp(2.7, FRAME[S.work].d, z * z * (3 - 2 * z)); goal.y = lerp(.4, FRAME[S.work].y, z * z * (3 - 2 * z)); }
  if (S.playing) { const T0 = S.T; S.T = Math.min(1, S.T + dt / (S.T < .6 ? 34 : 40)); flyChips(stone.advance(T0, S.T)); showT(); if (S.T === 1) { play(false); S.dirty = false; audio.scrape(0); if (!S.intro) toast('完成'); } }
  const mv = moveCam(dt), le = moveEnv(dt); camObj = buildCam();
  // 雕刻节拍
  if (S.mode === 'carve' && hover) { strokeT -= dt * 1000; const t = TOOLS[S.tool], far = !lastP || Math.hypot(...hover.p.map((c, i) => c - lastP[i])) > t.r * S.size * VOX * (t.soft ? .1 : .22); if (strokeT <= 0 && (far || strokeT < -t.gap * .8)) { strike(hover); strokeT = t.gap; } }
  const changed = stone.flush(); if (changed) needPick = true; if (changed || le) R.invalidate();
  if (ptr && (needPick || mv) && !R.pickBusy && S.mode !== 'orbit') { needPick = false; pickAt(ptr); }
  if (needsFocus && !mv && R.static > 2 && !R.pickBusy) { needsFocus = false; const c = camObj; R.pick(c.pos, unit(c.F)).then((h) => { if (h) focus = h.t; else focus = cam.d - .15; }); }
  // 工具与光圈
  const tl = TOOLS[S.tool], fx = R.fx, show = hover && ptr && !S.playing && !S.intro && ptr.type !== 'touch' && S.mode !== 'orbit' && S.mode !== 'sun';
  canvas.classList.toggle('carve', !!show); fx.ring.on = show || (S.mode === 'carve' && hover) ? 1 : 0;
  if (hover) { const c = camObj, n = unit(hover.n); fx.ring.pos = hover.p; fx.ring.n = n; fx.ring.r = tl.r * S.size * VOX; const rt = unit(c.R), ax = unit(n.map((v, i) => v * .9 + rt[i] * .42 + (i === 1 ? .45 : 0) - c.F[i] * .35)); const f = 1 - Math.exp(-dt * 26); fx.tool.pos = fx.tool.pos.map((v, i) => lerp(v, hover.p[i], fx.tool.was ? f : 1)); fx.tool.axis = unit(fx.tool.axis.map((v, i) => lerp(v, ax[i], fx.tool.was ? f * .5 : 1))); fx.tool.was = show; }
  fx.tool.on = show && !tl.soft ? 1 : 0; fx.tool.mallet = 1; fx.tool.scale = tl.id === 'pitch' ? 1.25 : .9; fx.update(dt);
  S.xray = lerp(S.xray, S.xrayOn || (S.intro && S.T < .3) ? (S.intro ? .55 + .35 * Math.sin(clock * .9) : 1) : 0, 1 - Math.exp(-dt * 4)); if (S.xray < .004) S.xray = 0; if (S.work === 'free') S.xray = 0;
  R.settings.xray = S.xray; R.settings.exposure = env.ex; R.env = env; R.fade = Math.min(1, R.fade + dt * .9);
  R.render(camObj, dt, clock); R.tune();
  if (S.shoot) { S.shoot = false; canvas.toBlob((b) => save(b, `${WORKS[S.work]}.png`), 'image/png'); }
  mt += dt; if (mt > .7) { mt = 0; measure(); }
}

// —— 界面 ——
function toast(t) { const e = $('#toast'); e.textContent = t; e.classList.add('on'); clearTimeout(toastT); toastT = setTimeout(() => e.classList.remove('on'), 2600); }
function save(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }
function popup(id) { $$('.pop').forEach((p) => p.classList.toggle('on', p.id === id && !p.classList.contains('on'))); $$('[data-pop]').forEach((b) => b.classList.toggle('on', $('#' + b.dataset.pop).classList.contains('on'))); }
function choose(box, i) { [...box.children].forEach((b, k) => b.classList.toggle('on', k === i)); }
function setTool(i) { S.tool = i; choose($('#tools'), i); }
function setSize(v) { S.size = clamp(v, .5, 1.8); range($('#size'), S.size); }
function xray(on) { S.xrayOn = on; $('#bXray').classList.toggle('on', on); }
async function openWork(id, first) {
  if (S.loading) return; S.loading = true; play(false); S.work = id; choose($('#works'), Object.keys(WORKS).indexOf(id)); const bar = $('.load i');
  try { await stone.load(id, (p) => { bar.style.width = p * 100 + '%'; if (!first) { $('#toast').textContent = `正在搬运石料 ${Math.round(p * 100)}%`; $('#toast').classList.add('on'); } }); } catch (e) { toast('作品没有加载成功，请检查网络后重试'); console.error(e); S.loading = false; return; }
  $('#toast').classList.remove('on'); envGoal = makeEnv(); S.T = first ? +(Q.get('t') ?? 0) : 0; S.hand = false; S.told = 0; stone.setTime(S.T, false); R.fx.clear(); showT(); S.dirty = true; S.loading = false; hover = null; $('#bXray').disabled = id === 'free'; document.querySelector('.time').style.display = id === 'free' ? 'none' : '';
}
function leaveIntro(watch) { S.intro = false; S.fly = true; document.body.classList.remove('intro'); audio.ensure(); Object.assign(goal, { x: 0, d: 2.7, y: .40, ph: .09, th: Math.round(cam.th / 6.283) * 6.283 + (watch ? -.35 : .5) }); if (watch) { play(true); } else toast('按住石头开始雕刻，右键拖动旋转'); }
function undo() { if (stone.undo()) { R.invalidate(); S.dirty = S.hand = true; needPick = true; } else toast('没有可以撤销的雕刻'); }

function bindUI() {
  $('#works').innerHTML = Object.values(WORKS).map((n) => `<button role="tab">${n}</button>`).join(''); [...$('#works').children].forEach((b, i) => (b.onclick = () => openWork(Object.keys(WORKS)[i])));
  $('#stones').innerHTML = STONES.map(([n, c]) => `<button><i style="background:${c}"></i>${n}</button>`).join(''); [...$('#stones').children].forEach((b, i) => (b.onclick = () => { S.kind = i; S.mfp = STONES[i][2]; range($('#mfp'), S.mfp); choose($('#stones'), i); envGoal = makeEnv(); })); choose($('#stones'), 0);
  $('#lights').innerHTML = Object.keys(LIGHTS).map((n) => `<button>${n}</button>`).join(''); [...$('#lights').children].forEach((b, i) => (b.onclick = () => { S.light = Object.keys(LIGHTS)[i]; choose($('#lights'), i); setSun(S.az, LIGHTS[S.light].el); })); choose($('#lights'), Object.keys(LIGHTS).indexOf(S.light));
  $('#tools').innerHTML = TOOLS.map((t, i) => `<button role="radio" title="${t.name}（${i + 1}）"><svg viewBox="0 0 24 24"><path d="${t.key}"/></svg>${t.name}</button>`).join(''); [...$('#tools').children].forEach((b, i) => (b.onclick = () => setTool(i))); setTool(S.tool);
  $$('input[type=range]').forEach((e) => { range(e); e.addEventListener('input', () => range(e)); });
  $('#size').oninput = (e) => (S.size = +e.target.value); $('#mfp').oninput = (e) => { S.mfp = +e.target.value; envGoal = makeEnv(); }; $('#exposure').oninput = (e) => { S.ev = +e.target.value; envGoal = makeEnv(); };
  const tm = $('#time'); tm.addEventListener('pointerdown', () => { play(false); S.mode = 'scrub'; }); tm.oninput = () => { play(false); S.T = +tm.value; S.hand = false; stone.clearUndo(); stone.setTime(S.T, false); showT(); }; addEventListener('pointerup', () => { if (S.mode === 'scrub') S.mode = null; });
  $$('[data-pop]').forEach((b) => (b.onclick = () => popup(b.dataset.pop))); $('#bXray').onclick = () => xray(!S.xrayOn); $('#bPlay').onclick = () => play(!S.playing); $('#bUndo').onclick = undo;
  $('#bPhoto').onclick = () => { popup(); S.shoot = true; }; $('#bHide').onclick = () => hideUI(true); $('#bNew').onclick = () => { popup(); openWork(S.work); };
  $('#bSound').onclick = () => { audio.ensure(); $('#bSound em').textContent = audio.toggle() ? '开' : '关'; }; $('#bGuard').onclick = () => { if (S.work === 'free') return toast('自由创作没有预设的雕像'); stone.guard = !stone.guard; $('#bGuard em').textContent = stone.guard ? '开' : '关'; toast(stone.guard ? '凿子会停在雕像表面' : '小心，现在会凿坏雕像'); };
  $('#bSTL').onclick = async () => { popup(); toast('正在生成模型…'); try { const { blob, tris } = await exportSTL(stone); save(blob, `${WORKS[S.work]}.stl`); toast(`已导出 ${(tris / 1e4).toFixed(0)} 万个三角面`); } catch (e) { console.error(e); toast('导出失败，显存可能不足'); } };
  $('#bWatch').onclick = () => leaveIntro(true); $('#bStart').onclick = () => leaveIntro(false);
  const dial = $('#dial'), mvd = (e) => { const r = dial.getBoundingClientRect(), x = (e.clientX - r.left) / r.width - .5, y = (e.clientY - r.top) / r.height - .5; setSun(Math.atan2(x, y) * 180 / Math.PI, 90 - Math.min(Math.hypot(x, y) / .5, 1) * 57); }; dial.onpointerdown = (e) => { dial.setPointerCapture(e.pointerId); mvd(e); dial.onpointermove = mvd; }; dial.onpointerup = dial.onpointercancel = () => (dial.onpointermove = null);
  dial.onkeydown = (e) => { const k = { ArrowLeft: [-6, 0], ArrowRight: [6, 0], ArrowUp: [0, 4], ArrowDown: [0, -4] }[e.key]; if (k) { e.preventDefault(); setSun(S.az + k[0], S.el + k[1]); } };
  addEventListener('keydown', (e) => { if (S.intro || e.target.type === 'range' && e.key.startsWith('Arrow')) return; const k = e.key.toLowerCase(); if (k === 'z') { e.preventDefault(); if (!e.repeat || 1) undo(); return; } if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (k >= '1' && k <= '6') setTool(+k - 1); else if (k === '[') setSize(S.size - .1); else if (k === ']') setSize(S.size + .1); else if (k === 'x' && !e.repeat) xray(!S.xrayOn); else if (k === ' ') { e.preventDefault(); if (!e.repeat && S.work !== 'free') play(!S.playing); } else if (k === 'h') hideUI(!document.body.classList.contains('hide')); else if (k === 'p') S.shoot = true; else if (k === 'l') S.keyL = true; else if (k === 'escape') { popup(); hideUI(false); } });
  addEventListener('keyup', (e) => { if (e.key.toLowerCase() === 'l') S.keyL = false; });
}
function hideUI(h) { popup(); document.body.classList.toggle('hide', h); if (h) toast('按 H 或 Esc 恢复界面'); }

// —— 指针 ——
const pts = new Map(); let pinch = 0;
function bindPointer() {
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', async (e) => {
    popup(); audio.ensure(); canvas.setPointerCapture(e.pointerId); const P = { x: e.clientX, y: e.clientY, type: e.pointerType }; pts.set(e.pointerId, P); ptr = P; document.activeElement?.blur?.();
    if (document.body.classList.contains('hide') && e.pointerType === 'touch') hideUI(false);
    if (pts.size === 2) { endStroke(); S.mode = 'orbit'; pinch = 0; return; } if (S.intro) { S.mode = 'orbit'; return; }
    if (S.keyL) { S.mode = 'sun'; return; } if (e.button !== 0 || e.shiftKey || S.playing) { S.mode = 'orbit'; canvas.classList.add('drag'); return; }
    S.mode = 'wait'; let h; for (let i = 0; i < 30 && (h = await pickAt(P)) === undefined; i++) await new Promise((r) => setTimeout(r, 6)); if (S.mode !== 'wait') return;
    if (!pts.has(e.pointerId)) { if (h) { stone.beginStroke(); lastP = null; strike(h); stone.flush(); stone.endStroke(); R.invalidate(); audio.scrape(0); } S.mode = null; return; }
    if (h) { S.mode = 'carve'; stone.beginStroke(); lastP = null; strokeT = 0; } else { S.mode = 'orbit'; canvas.classList.add('drag'); }
  });
  canvas.addEventListener('pointermove', (e) => {
    const o = pts.get(e.pointerId), dx = o ? e.clientX - o.x : 0, dy = o ? e.clientY - o.y : 0; if (o) { o.x = e.clientX; o.y = e.clientY; } else ptr = { x: e.clientX, y: e.clientY, type: e.pointerType }; needPick = true;
    if (pts.size === 2) { const [a, b] = [...pts.values()], l = Math.hypot(a.x - b.x, a.y - b.y); if (pinch) zoom(pinch / l); pinch = l; goal.th -= dx * .003; goal.ph = clamp(goal.ph + dy * .003, -.35, 1.3); return; }
    if (S.mode === 'orbit') { S.touchedCam = true; S.fly = false; goal.th -= dx * .0062; goal.ph = clamp(goal.ph + dy * .0052, -.35, 1.3); } else if (S.mode === 'sun') setSun(S.az + dx * .5, S.el - dy * .25);
  });
  const up = (e) => { pts.delete(e.pointerId); canvas.classList.remove('drag'); if (!pts.size) { endStroke(); if (S.mode !== 'wait') S.mode = null; if (e.pointerType === 'touch') { ptr = null; hover = null; } } }; canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up); canvas.addEventListener('pointerleave', () => { if (!pts.size) { ptr = null; hover = null; } });
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); if (S.intro) return; zoom(Math.exp(clamp(e.deltaY, -160, 160) * .0011)); }, { passive: false });
}
function zoom(f) { S.fly = false; const d = clamp(goal.d * f, .55, 4.6); // 靠近时把视线带向指针所指的部位
  if (f < 1 && hover) goal.y = lerp(goal.y, clamp(hover.p[1], .1, .92), (1 - f) * 1.6); else if (f > 1) goal.y = lerp(goal.y, .40, Math.min(1, (f - 1) * 1.2)); goal.d = d; }
function endStroke() { if (S.mode === 'carve') { stone.flush(); stone.endStroke(); S.mode = null; } audio.scrape(0); }

// —— 启动 ——
(async () => {
  try {
    const g = await initGPU(); device = g.device; stone = new Stone(device, g.hi); R = new Renderer(device, canvas, stone, g.hi);
    device.lost.then((i) => { if (i.reason !== 'destroyed') fail('显卡连接中断：' + i.message + '，请刷新页面'); });
    await Promise.all([stone.init(), R.init()]); bindUI(); bindPointer(); if (canvas.clientWidth > 900) cam.x = goal.x = -.42; if (Q.has('skip')) { S.intro = false; document.body.classList.remove('intro'); cam.x = goal.x = 0; }
    setSun(S.az, S.el); envGoal = makeEnv(); await openWork(S.work, true); document.body.classList.add('ready'); $('#bWatch').disabled = $('#bStart').disabled = false;
    if (import.meta.env.DEV || Q.has('debug')) window.__app = { S, R, stone, cam, goal, step, openWork, play, setSun, setTool, relight: () => (envGoal = makeEnv()), hover: () => hover, prog: () => prog };
    requestAnimationFrame(frame);
  } catch (e) { console.error(e); fail(String(e.message ?? e)); }
})();
function fail(m) { $('#fail').hidden = false; $('#fail code').textContent = m; }
