// —— 路径追踪主体 ——
@group(1) @binding(0) var oDiff: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var oSpec: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var oN: texture_storage_2d<rgba16float, write>;
@group(1) @binding(3) var oA: texture_storage_2d<rgba16float, write>;
@group(1) @binding(4) var<storage, read_write> accum: array<vec4f>;

fn basis(n: vec3f) -> mat3x3f {
  let s = select(-1.0, 1.0, n.z >= 0.0); let a = -1.0 / (s + n.z); let b = n.x * n.y * a;
  return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}
fn cosDir(n: vec3f) -> vec3f { let u = rnd2(); let r = sqrt(u.x); let p = 2.0 * PI * u.y; return basis(n) * vec3f(r * cos(p), r * sin(p), sqrt(max(1.0 - u.x, 0.0))); }
fn sphDir() -> vec3f { let u = rnd2(); let z = 1.0 - 2.0 * u.x; let r = sqrt(max(1.0 - z * z, 0.0)); let p = 2.0 * PI * u.y; return vec3f(r * cos(p), r * sin(p), z); }

// —— 光源。返回 E/pi（余弦已乘、遮挡已测） ——
fn sunVis(p: vec3f, L: vec3f) -> bool { let o = oculus() - p; return length(p + L * dot(o, P.sunDir.xyz) - oculus()) < P.skyCol.w; }
fn lSun(p: vec3f, n: vec3f, L: ptr<function, vec3f>) -> vec3f {
  let u = rnd2(); let r = P.sunDir.w * sqrt(u.x); let a = 2.0 * PI * u.y;
  let l = normalize(P.sunDir.xyz + basis(P.sunDir.xyz) * vec3f(r * cos(a), r * sin(a), 0.0)); *L = l;
  let c = dot(n, l); if (c <= 0.0 || P.sunCol.x + P.sunCol.y <= 0.0 || !sunVis(p, l) || occluded(p, l, 30.0)) { return vec3f(0.0); }
  return P.sunCol.rgb * c;
}
fn lSky(p: vec3f, n: vec3f, L: ptr<function, vec3f>) -> vec3f {
  let u = rnd2(); let r = P.skyCol.w * sqrt(u.x); let a = 2.0 * PI * u.y;
  let d = oculus() + basis(P.sunDir.xyz) * vec3f(r * cos(a), r * sin(a), 0.0) - p; let d2 = dot(d, d); let l = d / sqrt(d2); *L = l;
  let c = dot(n, l); if (c <= 0.0 || occluded(p, l, sqrt(d2))) { return vec3f(0.0); }
  return P.skyCol.rgb * c * max(dot(l, P.sunDir.xyz), 0.0) * P.skyCol.w * P.skyCol.w / d2;
}
fn lLamp(p: vec3f, n: vec3f, L: ptr<function, vec3f>) -> vec3f {
  let q = P.lamp.xyz + sphDir() * P.lamp.w; let d = q - p; let d2 = dot(d, d); let l = d / sqrt(d2); *L = l;
  let c = dot(n, l); if (c <= 0.0 || P.lampCol.x + P.lampCol.z <= 0.0 || occluded(p, l, sqrt(d2))) { return vec3f(0.0); }
  return P.lampCol.rgb * c / max(d2, 0.02);
}
fn direct(p: vec3f, n: vec3f) -> vec3f { var l: vec3f; return lSun(p, n, &l) + lSky(p, n, &l) + lLamp(p, n, &l); }
fn direct1(p: vec3f, n: vec3f) -> vec3f {
  var l: vec3f; let u = rnd();
  if (u < 0.45) { return lSun(p, n, &l) / 0.45; }
  if (u < 0.75) { return lSky(p, n, &l) / 0.30; }
  return lLamp(p, n, &l) / 0.25;
}
fn ambient(p: vec3f, n: vec3f) -> vec3f { return P.lampCol.w * vec3f(1.0, 0.93, 0.85) * (0.75 + 0.35 * n.y); }

// —— 石料外观 ——
struct Stone { alb: vec3f, rough: f32, f0: vec3f, metal: f32, bump: f32, fin: f32, raw: f32, };
fn stoneTint(k: i32) -> vec3f {
  switch k { case 1: { return vec3f(0.86, 0.80, 0.70); } case 2: { return vec3f(0.035, 0.035, 0.040); } case 3: { return vec3f(0.80, 0.56, 0.49); } case 4: { return vec3f(0.62, 0.40, 0.20); } default: { return vec3f(0.875, 0.86, 0.83); } }
}
fn stoneLook(p: vec3f, a: vec2f) -> Stone {
  var s: Stone; let k = i32(P.stone.x + 0.5); let fin = max(a.x, P.stone.z); let skin = a.y; s.fin = fin; s.raw = 1.0 - sst(0.05, 0.4, fin);
  let w = vec3f(fbm(p * 2.3, 4), fbm(p * 2.3 + 31.0, 4), fbm(p * 2.3 + 67.0, 4));
  let q = p + w * 0.42;
  let v1 = 1.0 - sst(0.0, 0.10, abs(fbm(q * vec3f(1.9, 1.2, 1.9) + 4.0, 4)));
  let v2 = 1.0 - sst(0.0, 0.030, abs(fbm(q * 4.1 + 19.0, 3)));
  let cl = fbm(q * 1.6 + 11.0, 3);
  var c = stoneTint(k); s.f0 = vec3f(0.045); s.metal = 0.0;
  if (k == 0) { c = mix(c, vec3f(0.50, 0.525, 0.56), clamp(v1 * 0.34 + v2 * 0.18 + max(cl, 0.0) * 0.40, 0.0, 1.0)); }
  else if (k == 1) { c = mix(c, vec3f(0.55, 0.40, 0.22), clamp(v1 * 0.62 + v2 * 0.20, 0.0, 1.0)); c = mix(c, vec3f(0.62, 0.60, 0.57), max(cl, 0.0) * 0.35); }
  else if (k == 2) { let g = sst(0.35, 1.0, v1); c = mix(c, vec3f(0.80, 0.77, 0.70), g * 0.85); c = mix(c, vec3f(0.52, 0.36, 0.14), v2 * 0.5 * step(0.05, cl)); }
  else if (k == 3) { c = mix(c, vec3f(0.55, 0.30, 0.26), clamp(v1 * 0.4 + max(cl, 0.0) * 0.5, 0.0, 1.0)); c = mix(c, vec3f(0.88, 0.76, 0.70), v2 * 0.4); }
  else { // 青铜：低处铜绿
    s.metal = 1.0; let pat = sst(-0.05, 0.45, cl + 0.5 * fbm(p * 9.0, 3)) * (1.0 - fin * 0.65);
    s.f0 = mix(vec3f(0.72, 0.43, 0.20), vec3f(0.10, 0.16, 0.13), pat); c = vec3f(0.12, 0.27, 0.22) * pat * 0.8; s.metal = 1.0 - pat;
  }
  let gr = noise(p * 700.0);
  if (k != 4) {
    let fresh = select(vec3f(0.90, 0.885, 0.86), vec3f(0.16, 0.16, 0.17), k == 2);
    c = mix(c, mix(c, fresh, 0.6), s.raw); c *= 1.0 + gr * 0.05 * (1.0 - fin * 0.7);
    let dirt = fbm(p * 7.0, 4); let sk = mix(vec3f(0.36, 0.29, 0.20), vec3f(0.62, 0.55, 0.43), sst(-0.4, 0.5, dirt));
    c = mix(c, sk, sst(0.25, 0.75, skin + dirt * 0.25) * 0.85);
  }
  s.alb = c; s.bump = mix(mix(0.42, 0.10, sst(0.0, 0.45, fin)), 0.0, sst(0.45, 0.95, fin));
  s.rough = mix(0.85, 0.20, sst(0.25, 1.0, fin)) + 0.05 * gr * (1.0 - fin);
  if (k == 4) { s.rough = mix(0.62, 0.27, fin) + 0.25 * (1.0 - s.metal); }
  return s;
}
fn bumpN(p: vec3f, n: vec3f, b: f32) -> vec3f {
  if (b < 0.01) { return n; }
  let q = p * 190.0; let e = 0.35; let c = noise(q) + 0.5 * noise(q * 2.7);
  let g = vec3f(noise(q + vec3f(e, 0.0, 0.0)) + 0.5 * noise((q + vec3f(e, 0.0, 0.0)) * 2.7), noise(q + vec3f(0.0, e, 0.0)) + 0.5 * noise((q + vec3f(0.0, e, 0.0)) * 2.7), noise(q + vec3f(0.0, 0.0, e)) + 0.5 * noise((q + vec3f(0.0, 0.0, e)) * 2.7)) - c;
  let t = g - n * dot(g, n); return normalize(n - t * b * 1.1);
}
// 石内体积随机游走：返回出射点与通量
struct Walk { p: vec3f, n: vec3f, w: vec3f, };
fn walkStone(p0: vec3f, n0: vec3f) -> Walk {
  var r: Walk; r.p = p0; r.n = n0; r.w = vec3f(0.80, 0.77, 0.73);
  let mfp = P.stone.y / 512.0; if (mfp <= 0.0) { r.w = vec3f(1.0); return r; }
  let k = i32(P.stone.x + 0.5); var sig = vec3f(0.9975, 0.992, 0.983); if (k == 3) { sig = vec3f(0.998, 0.983, 0.975); } if (k == 1) { sig = vec3f(0.9975, 0.990, 0.974); }
  var p = p0 - n0 * P.grid.w * 0.35; var d = -cosDir(n0); var w = vec3f(1.0);
  for (var i = 0; i < 28; i++) {
    let s = -log(max(1.0 - rnd(), 1e-5)) * mfp; var q = p + d * s; let f = sdStone(q);
    if (f > 0.0) {
      var a = p; var b = q; for (var j = 0; j < 4; j++) { let m = (a + b) * 0.5; if (sdStone(m) > 0.0) { b = m; } else { a = m; } }
      r.p = b; r.n = nrmStone(b, P.grid.w); r.w = w; return r;
    }
    p = q; w *= sig; d = sphDir();
  }
  return r;
}

fn ggxD(a2: f32, nh: f32) -> f32 { let d = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * d * d); }
fn specBRDF(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: vec3f) -> vec3f {   // 返回 BRDF*pi（与 E/pi 约定相乘）
  let h = normalize(v + l); let a = max(rough * rough, 0.004); let nl = max(dot(n, l), 1e-3); let nv = max(dot(n, v), 1e-3); let k = a * 0.5;
  let g = 1.0 / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k)) * 0.25;
  let f = f0 + (1.0 - f0) * pow(1.0 - saturate(dot(h, v)), 5.0);
  return f * min(ggxD(a * a, max(dot(n, h), 0.0)) * g * PI, 400.0);
}
fn specLights(p: vec3f, n: vec3f, v: vec3f, rough: f32, f0: vec3f) -> vec3f {
  var l: vec3f; var c = vec3f(0.0);
  var e = lSun(p, n, &l); if (e.x > 0.0) { c += e * specBRDF(n, v, l, max(rough, 0.12), f0); }
  e = lLamp(p, n, &l); if (e.x > 0.0) { c += e * specBRDF(n, v, l, max(rough, 0.16), f0); }
  return c;
}
fn ggxH(n: vec3f, a: f32) -> vec3f { let u = rnd2(); let c = sqrt((1.0 - u.x) / (1.0 + (a * a - 1.0) * u.x)); let s = sqrt(max(1.0 - c * c, 0.0)); let p = 2.0 * PI * u.y; return basis(n) * vec3f(s * cos(p), s * sin(p), c); }

// 次级路径：沿 rd 收集辐射度
fn radiance(ro0: vec3f, rd0: vec3f, bounces: i32, mirror: bool) -> vec3f {
  var ro = ro0; var rd = rd0; var th = vec3f(1.0); var L = vec3f(0.0);
  for (var b = 0; b < bounces; b++) {
    let h = traceAll(ro, rd);
    if (h.m == 0u) { if (mirror && b == 0) { L += P.skyCol.rgb; } break; }   // 天眼已由直接采样计入
    let p = ro + rd * h.t; var n: vec3f; var alb: vec3f; var q = p;
    if (h.m == 1u) { n = nrmStone(p, P.grid.w); alb = stoneTint(i32(P.stone.x + 0.5)) * 0.94; q = p + n * P.grid.w * 0.7; }
    else { let s = roomSurf(p, h, false); n = h.n; alb = s.alb; q = p + n * 0.002; }
    th *= alb; L += th * direct1(q, n);
    if (b == bounces - 1) { L += th * ambient(q, n); break; }
    ro = q; rd = cosDir(n);
  }
  return L;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let res = vec2u(P.res.xy); if (id.x >= res.x || id.y >= res.y) { return; }
  let beauty = P.camU.w > 0.5;
  seed = pcg(id.x + pcg(id.y + pcg(u32(P.camPos.w))));
  var jit = P.res.zw; if (beauty) { jit = rnd2() - 0.5; let u = rnd2(); jit = (u + rnd2() - 1.0) * 0.6; }
  let ndc = vec2f((f32(id.x) + 0.5 + jit.x) / P.res.x * 2.0 - 1.0, 1.0 - (f32(id.y) + 0.5 + jit.y) / P.res.y * 2.0);
  var ro = P.camPos.xyz; var rd = normalize(P.camF.xyz + P.camR.xyz * ndc.x + P.camU.xyz * ndc.y);
  if (beauty && P.camF.w > 0.0) {
    let fp = ro + rd * (P.pPos.w / dot(rd, P.camF.xyz)); let u = rnd2(); let r = P.camF.w * sqrt(u.x); let a = 2.0 * PI * u.y;
    ro += normalize(P.camR.xyz) * r * cos(a) + normalize(P.camU.xyz) * r * sin(a); rd = normalize(fp - ro);
  }
  let h = traceAll(ro, rd); let v = -rd;
  var diff = vec3f(0.0); var spec = vec3f(0.0); var alb = vec3f(0.0); var N = h.n; var rough = 1.0;
  if (h.m == 0u) { spec = P.skyCol.rgb * 1.2; }
  else if (h.m == 1u) {
    let p = ro + rd * h.t; let vx = P.grid.w; let ng = nrmStone(p, vx);
    let S = stoneLook(p, attrStone(p)); let n = bumpN(p, ng, S.bump); N = n; rough = S.rough; alb = S.alb;
    let o = p + ng * vx * 0.9;
    if (S.metal < 0.99) {
      var W: Walk; if (i32(P.stone.x + 0.5) == 4) { W.p = p; W.n = n; W.w = vec3f(1.0); } else { W = walkStone(p, n); }
      // 部分能量走表面 Lambert，保住刀痕的清脆
      let keep = mix(0.30, 0.55, S.raw); var q = W.p + W.n * vx * 0.9; var qn = W.n; var w = W.w / (1.0 - 0.0);
      if (rnd() < keep) { q = o; qn = n; w = vec3f(1.0); }
      diff = w * (direct(q, qn) + min(radiance(q, cosDir(qn), 2, false), vec3f(4.0)) + ambient(q, qn) * 1.3);
      diff *= (1.0 - S.metal);
    }
    let fr = S.f0 + (1.0 - S.f0) * pow(1.0 - saturate(dot(n, v)), 5.0) * (1.0 - rough) ;
    spec = specLights(o, n, v, rough, S.f0);
    let hh = ggxH(n, rough * rough); let l = reflect(-v, hh);
    if (dot(l, ng) > 0.0) { spec += fr * radiance(o, l, 1, true); }
    // 新断面的方解石晶粒闪光
    if (S.metal < 0.5 && S.fin < 0.6) {
      let c = vec3i(floor(p * 900.0)); let hv = normalize(vec3f(hash3(c), hash3(c + 71), hash3(c + 137)) - 0.5);
      let g = sst(0.985, 0.999, abs(dot(hv, normalize(v + P.sunDir.xyz)))); if (g > 0.0) { spec += lit(diff) * g * 5.0 * (1.0 - S.fin * 1.6); }
    }
  } else {
    let p = ro + rd * h.t; let s = roomSurf(p, h, true); N = s.n; rough = s.rough; alb = s.alb * s.occ;
    let o = p + h.n * 0.003;
    diff = direct(o, s.n) + radiance(o, cosDir(h.n), 2, false) + ambient(o, s.n) * 2.2 * s.occ;
    if (rough < 0.3) {
      let l = reflect(rd, ggxH(h.n, rough * rough)); let f = 0.04 + 0.96 * pow(1.0 - saturate(dot(h.n, v)), 5.0);
      if (dot(l, h.n) > 0.0) { spec = f * radiance(o, l, 2, true); }
      spec += specLights(o, h.n, v, rough, vec3f(0.04));
    }
  }
  diff = clean(diff); spec = clean(spec);
  let mx = max(diff.x, max(diff.y, diff.z)); diff *= min(1.0, 14.0 / max(mx, 1e-4));
  let ms = max(spec.x, max(spec.y, spec.z)); spec *= min(1.0, 10.0 / max(ms, 1e-4));
  let pix = vec2i(id.xy);
  if (beauty) { let i = id.y * res.x + id.x; let c = vec4f(diff * alb + spec, 1.0); if (P.camU.w < 1.5) { accum[i] = c; } else { accum[i] += c; } return; }
  textureStore(oDiff, pix, vec4f(diff, 1.0)); textureStore(oSpec, pix, vec4f(spec, rough));
  textureStore(oN, pix, vec4f(N, select(h.t, 0.0, h.m == 0u))); textureStore(oA, pix, vec4f(alb, f32(h.m)));
}
fn clean(c: vec3f) -> vec3f { let ok = c.x + c.y + c.z; if (!(ok >= 0.0 && ok < 1e4)) { return vec3f(0.0); } return c; }
fn lit(c: vec3f) -> vec3f { return min(c, vec3f(4.0)); }
