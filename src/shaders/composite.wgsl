@group(1) @binding(0) var tDiff: texture_2d<f32>;
@group(1) @binding(1) var tSpec: texture_2d<f32>;
@group(1) @binding(2) var tN: texture_2d<f32>;
@group(1) @binding(3) var tA: texture_2d<f32>;
@group(1) @binding(4) var tHist: texture_2d<f32>;
@group(1) @binding(5) var oCol: texture_storage_2d<rgba16float, write>;
@group(1) @binding(6) var<storage, read> accum: array<vec4f>;
@group(1) @binding(7) var targetT: texture_3d<f32>;
@group(1) @binding(8) var targetL: texture_3d<f32>;
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn tm(c: vec3f) -> vec3f { return c / (1.0 + lum(c)); }
fn itm(c: vec3f) -> vec3f { return c / max(1.0 - lum(c), 0.02); }
fn shade(px: vec2i) -> vec3f { return textureLoad(tDiff, px, 0).rgb * textureLoad(tA, px, 0).rgb + textureLoad(tSpec, px, 0).rgb; }

// 天眼光柱：射线与斜圆柱解析求交，辅以流动的尘
fn beam(ro: vec3f, rd: vec3f, tmax: f32) -> vec3f {
  if (P.sunCol.w <= 0.0 || P.sunCol.x <= 0.0) { return vec3f(0.0); }
  let L = P.sunDir.xyz; let o = ro - AIM; let a = rd - L * dot(rd, L); let b = o - L * dot(o, L);
  let A = dot(a, a); let B = dot(a, b); let C = dot(b, b) - P.skyCol.w * P.skyCol.w; let D = B * B - A * C;
  if (D <= 0.0) { return vec3f(0.0); }
  let q = sqrt(D); let t0 = max((-B - q) / A, 0.0); let t1 = min((-B + q) / A, tmax); if (t1 <= t0) { return vec3f(0.0); }
  var s = 0.0; let j = 0.5; for (var i = 0; i < 6; i++) { let t = mix(t0, t1, (f32(i) + j) / 6.0); let p = ro + rd * t; let r = axisDist(p) / P.skyCol.w;
    s += (1.0 + 0.55 * fbm(p * 0.75 + vec3f(P.camR.w * 0.02, -P.camR.w * 0.035, 0.0), 3)) * smoothstep(1.0, 0.80, r); }
  let g = 0.55; let mu = dot(rd, L); let ph = (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * mu, 1.5) * 0.25;
  return P.sunCol.rgb * P.sunCol.w * ph * (t1 - t0) * s / 6.0;
}
fn target_(p: vec3f) -> f32 { let u = toUVW(p); let b = textureSampleLevel(targetT, smp, u, 0.0).x; let v = (b * 255.0 - 128.0) / 127.0 * 3.0; if (abs(v) < 2.7) { return v / 512.0; } return textureSampleLevel(targetL, smp, u, 0.0).x * 127.0 / 512.0; }
// 「石中之像」：透视石料，显出未释放的雕像
fn xray(ro: vec3f, rd: vec3f, tz: f32) -> vec3f {
  let h = boxHit(ro, rd); if (h.x >= h.y) { return vec3f(0.0); }
  var t = h.x; for (var i = 0; i < 110; i++) { let d = target_(ro + rd * t); if (d < 0.0006) {
    if (t < tz + 0.004) { return vec3f(0.0); }
    let p = ro + rd * t; let e = 0.004; let n = normalize(vec3f(target_(p + vec3f(e,0.,0.)) - target_(p - vec3f(e,0.,0.)), target_(p + vec3f(0.,e,0.)) - target_(p - vec3f(0.,e,0.)), target_(p + vec3f(0.,0.,e)) - target_(p - vec3f(0.,0.,e))) + 1e-9);
    let f = 1.0 - abs(dot(n, rd)); let dep = exp(-max(t - tz, 0.0) * 1.6); let key = max(dot(n, normalize(vec3f(-0.4, 0.8, 0.5))), 0.0);
    return (vec3f(0.10, 0.42, 1.0) * (pow(f, 1.6) * 3.4 + 0.10 + 0.55 * key * key) + vec3f(0.5, 0.8, 1.0) * pow(f, 5.0) * 2.4) * (0.30 + 0.70 * dep); }
    t += max(d * 0.9, 0.001); if (t > h.y) { break; } }
  return vec3f(0.0);
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let res = vec2i(P.res.xy); let px = vec2i(id.xy); if (px.x >= res.x || px.y >= res.y) { return; }
  let g = textureLoad(tN, px, 0); let ndc = vec2f((f32(px.x) + 0.5) / P.res.x * 2.0 - 1.0, 1.0 - (f32(px.y) + 0.5) / P.res.y * 2.0);
  let rd = normalize(P.camF.xyz + P.camR.xyz * ndc.x + P.camU.xyz * ndc.y); let tz = select(g.w, 40.0, g.w <= 0.0);
  var add = beam(P.camPos.xyz, rd, tz); if (P.misc.w > 0.0) { add += xray(P.camPos.xyz, rd, tz) * P.misc.w; }
  // 悬停光圈
  if (P.hover.w > 0.0 && g.w > 0.0 && textureLoad(tA, px, 0).w == 1.0) {
    let p = P.camPos.xyz + rd * g.w; let d = length(p - P.hover.xyz); let w = P.hover.w; let aa = g.w / P.res.y * 1.6;
    add += vec3f(1.0, 0.72, 0.40) * (smoothstep(aa, 0.0, abs(d - w)) * 0.55 + smoothstep(w, 0.0, d) * 0.035);
  }
  var c = shade(px) + add;
  // TAA
  var mn = tm(c); var mx = mn;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = clamp(px + vec2i(x, y), vec2i(0), res - 1); let s = tm(shade(q) + add); mn = min(mn, s); mx = max(mx, s); } }
  let wp = P.camPos.xyz + rd * tz; let q = wp - P.pPos.xyz; let z = dot(q, P.pF.xyz);
  let n2 = vec2f(dot(q, P.pR.xyz) / dot(P.pR.xyz, P.pR.xyz), dot(q, P.pU.xyz) / dot(P.pU.xyz, P.pU.xyz)) / z; let uv = vec2f(n2.x * 0.5 + 0.5, 0.5 - n2.y * 0.5);
  var o = tm(c); if (z > 0.0 && all(uv > vec2f(0.0)) && all(uv < vec2f(1.0)) && P.camPos.w > 1.0) { let h = tm(textureSampleLevel(tHist, smp, uv, 0.0).rgb); o = mix(clamp(h, mn, mx), o, 0.12); }
  c = itm(o);
  textureStore(oCol, px, vec4f(c, 1.0));
}
@compute @workgroup_size(8, 8)
fn beautyMix(@builtin(global_invocation_id) id: vec3u) {
  let res = vec2i(P.res.xy); let px = vec2i(id.xy); if (px.x >= res.x || px.y >= res.y) { return; }
  let i = id.y * u32(res.x) + id.x; let a = accum[i]; let g = textureLoad(tN, px, 0); let ndc = vec2f((f32(px.x) + 0.5) / P.res.x * 2.0 - 1.0, 1.0 - (f32(px.y) + 0.5) / P.res.y * 2.0);
  let rd = normalize(P.camF.xyz + P.camR.xyz * ndc.x + P.camU.xyz * ndc.y);
  let tz = select(g.w, 40.0, g.w <= 0.0); var c = a.rgb / max(a.w, 1.0) + beam(P.camPos.xyz, rd, tz); if (P.misc.w > 0.0) { c += xray(P.camPos.xyz, rd, tz) * P.misc.w; }
  textureStore(oCol, px, vec4f(mix(textureLoad(tHist, px, 0).rgb, c, smoothstep(120.0, 700.0, a.w)), 1.0));
}
