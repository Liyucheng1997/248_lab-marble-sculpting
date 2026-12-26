struct Step { s: i32, first: i32, a: i32, b: i32, };
@group(1) @binding(0) var iDiff: texture_2d<f32>;
@group(1) @binding(1) var iSpec: texture_2d<f32>;
@group(1) @binding(2) var tN: texture_2d<f32>;
@group(1) @binding(3) var tA: texture_2d<f32>;
@group(1) @binding(4) var tS0: texture_2d<f32>;     // 原始 spec，w = 粗糙度
@group(1) @binding(5) var oDiff: texture_storage_2d<rgba16float, write>;
@group(1) @binding(6) var oSpec: texture_storage_2d<rgba16float, write>;
@group(1) @binding(7) var<uniform> S: Step;
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn dirOf(px: vec2i) -> vec3f { let n = vec2f((f32(px.x) + 0.5) / P.res.x * 2.0 - 1.0, 1.0 - (f32(px.y) + 0.5) / P.res.y * 2.0); return normalize(P.camF.xyz + P.camR.xyz * n.x + P.camU.xyz * n.y); }
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let res = vec2i(P.res.xy); let px = vec2i(id.xy); if (px.x >= res.x || px.y >= res.y) { return; }
  let d = textureLoad(iDiff, px, 0); let s = textureLoad(iSpec, px, 0); let g = textureLoad(tN, px, 0); let rough = textureLoad(tS0, px, 0).w;
  if (g.w <= 0.0) { textureStore(oDiff, px, d); textureStore(oSpec, px, s); return; }
  let mat = textureLoad(tA, px, 0).w; let l0 = lum(d.rgb); let ls0 = lum(s.rgb);
  // 首轮由矩估计方差，历史短时用邻域补
  var vr = d.w; var n = 1.0;
  if (S.first == 1) {
    n = d.w; vr = max(s.w - l0 * l0, 0.0);
    var m = 0.0; var m2 = 0.0; var c = 0.0;
    for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = clamp(px + vec2i(x, y) * 2, vec2i(0), res - 1); let l = lum(textureLoad(iDiff, q, 0).rgb); m += l; m2 += l * l; c += 1.0; } }
    let sv = max(m2 / c - (m / c) * (m / c), 0.0);
    vr = select(vr / n, max(vr, sv) , n < 6.0) + sv * 0.06 / sqrt(n);
  }
  let sig = 3.2 * sqrt(max(vr, 1e-7)) + 0.004; let p0 = dirOf(px) * g.w; let ps = g.w / P.res.y * f32(S.s) * 1.3;
  var sd = d.rgb; var wd = 1.0; var sv = vr; var ss = s.rgb; var ws = 1.0; let sk = sst2(rough);
  let K = array<f32, 3>(1.0, 0.6667, 0.1667);
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    if (x == 0 && y == 0) { continue; }
    let q = px + vec2i(x, y) * S.s; if (any(q < vec2i(0)) || any(q >= res)) { continue; }
    let gq = textureLoad(tN, q, 0); if (gq.w <= 0.0 || textureLoad(tA, q, 0).w != mat) { continue; }
    let nd = max(dot(g.xyz, gq.xyz), 0.0); let pl = abs(dot(g.xyz, dirOf(q) * gq.w - p0));
    let wg = pow(nd, 48.0) * exp(-pl / ps) * K[abs(x)] * K[abs(y)]; if (wg < 1e-4) { continue; }
    let dq = textureLoad(iDiff, q, 0); let sq = textureLoad(iSpec, q, 0);
    let wl = wg * exp(-abs(lum(dq.rgb) - l0) / sig); sd += dq.rgb * wl; wd += wl; sv += select(vr, dq.w, S.first == 0) * wl * wl;
    let w2 = wg * sk * exp(-abs(lum(sq.rgb) - ls0) / (0.10 + ls0 * 0.7)); ss += sq.rgb * w2; ws += w2;
  } }
  textureStore(oDiff, px, vec4f(sd / wd, sv / (wd * wd))); textureStore(oSpec, px, vec4f(ss / ws, s.w));
}
fn sst2(r: f32) -> f32 { return clamp((r - 0.08) * 3.2 / f32(S.s) * select(1.0, 2.0, r > 0.5), 0.0, 1.0); }
