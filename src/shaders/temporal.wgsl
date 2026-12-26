@group(1) @binding(0) var tDiff: texture_2d<f32>;
@group(1) @binding(1) var tSpec: texture_2d<f32>;
@group(1) @binding(2) var tN: texture_2d<f32>;
@group(1) @binding(3) var tA: texture_2d<f32>;
@group(1) @binding(4) var hDiff: texture_2d<f32>;
@group(1) @binding(5) var hSpec: texture_2d<f32>;
@group(1) @binding(6) var hN: texture_2d<f32>;
@group(1) @binding(7) var oDiff: texture_storage_2d<rgba16float, write>;
@group(1) @binding(8) var oSpec: texture_storage_2d<rgba16float, write>;
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let res = vec2i(P.res.xy); let px = vec2i(id.xy); if (px.x >= res.x || px.y >= res.y) { return; }
  let d = textureLoad(tDiff, px, 0).rgb; let s = textureLoad(tSpec, px, 0); let g = textureLoad(tN, px, 0);
  let ndc = vec2f((f32(px.x) + 0.5 + P.res.z) / P.res.x * 2.0 - 1.0, 1.0 - (f32(px.y) + 0.5 + P.res.w) / P.res.y * 2.0);
  let rd = normalize(P.camF.xyz + P.camR.xyz * ndc.x + P.camU.xyz * ndc.y);
  let l1 = lum(d); var hd = vec4f(0.0); var hs = vec4f(0.0); var w = 0.0;
  if (g.w > 0.0) {
    let wp = P.camPos.xyz + rd * g.w; let q = wp - P.pPos.xyz; let z = dot(q, P.pF.xyz); let ez = length(q);
    let n2 = vec2f(dot(q, P.pR.xyz) / dot(P.pR.xyz, P.pR.xyz), dot(q, P.pU.xyz) / dot(P.pU.xyz, P.pU.xyz)) / z;
    let f = vec2f(n2.x * 0.5 + 0.5, 0.5 - n2.y * 0.5) * P.res.xy - 0.5 - P.misc.xy; let b = floor(f); let r = f - b;
    if (z > 0.0) { for (var i = 0; i < 4; i++) {
      let o = vec2i(i & 1, i >> 1); let c = vec2i(b) + o; if (any(c < vec2i(0)) || any(c >= res)) { continue; }
      let hg = textureLoad(hN, c, 0); if (abs(hg.w - ez) > ez * 0.012 || dot(hg.xyz, g.xyz) < 0.75) { continue; }
      let k = select(1.0 - r.x, r.x, o.x == 1) * select(1.0 - r.y, r.y, o.y == 1);
      hd += textureLoad(hDiff, c, 0) * k; hs += textureLoad(hSpec, c, 0) * k; w += k;
    } }
  }
  var n = 1.0; var m2 = l1 * l1; var od = d; var os = s.rgb;
  if (w > 0.05) { hd /= w; hs /= w; n = min(hd.w + 1.0, P.misc.z); let a = 1.0 / n;
    od = mix(hd.rgb, d, a); m2 = mix(hs.w, m2, a);
    let as_ = max(a, select(0.0, 0.10, P.misc.z < 40.0 && s.w < 0.4)); os = mix(hs.rgb, s.rgb, as_); }
  textureStore(oDiff, px, vec4f(od, n)); textureStore(oSpec, px, vec4f(os, m2));
}
