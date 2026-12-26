// —— 栅格特效层：碎石、石尘、光尘、凿与锤、落点光圈（预乘 alpha，手动与 G-buffer 比深度） ——
@group(1) @binding(0) var tN: texture_2d<f32>;
struct M { m: mat4x4f, col: vec4f, };
@group(1) @binding(1) var<uniform> X: array<M, 4>;
struct V { @builtin(position) p: vec4f, @location(0) w: vec3f, @location(1) n: vec3f, @location(2) c: vec4f, @location(3) uv: vec2f, };
fn proj(w: vec3f) -> vec4f { let q = w - P.camPos.xyz; let z = dot(q, P.camF.xyz); return vec4f(dot(q, P.camR.xyz) / dot(P.camR.xyz, P.camR.xyz), dot(q, P.camU.xyz) / dot(P.camU.xyz, P.camU.xyz), z - 0.02, z); }
fn inBeam(p: vec3f) -> f32 { return smoothstep(P.skyCol.w, P.skyCol.w * 0.85, axisDist(p)); }
fn light(p: vec3f, n: vec3f, v: vec3f, alb: vec3f, rough: f32, f0: vec3f) -> vec3f {
  let l = P.lamp.xyz - p; let d2 = dot(l, l); let ln = l / sqrt(d2); let sk = normalize(oculus() - p);
  var c = alb * (P.sunCol.rgb * inBeam(p) * max(dot(n, P.sunDir.xyz), 0.0) + P.lampCol.rgb * max(dot(n, ln), 0.0) / max(d2, 0.05) + P.skyCol.rgb * 0.035 * max(dot(n, sk), 0.0) + vec3f(1.0, 0.85, 0.7) * (P.lampCol.w * 5.0 + 0.02) * (0.6 + 0.4 * n.y));
  let a = rough * rough; let hs = max(dot(n, normalize(v + P.sunDir.xyz)), 0.0); let hl = max(dot(n, normalize(v + ln)), 0.0);
  c += f0 * (P.sunCol.rgb * inBeam(p) * ggx(hs, a) * 0.8 + P.lampCol.rgb * ggx(hl, a) / max(d2, 0.05) * 0.8);
  let r = reflect(-v, n); c += f0 * (P.skyCol.rgb * smoothstep(0.80, 0.99, dot(r, sk)) * 0.5 + vec3f(0.30, 0.22, 0.15) * (0.25 + 0.5 * smoothstep(-0.6, 0.7, r.y)) * (0.15 + length(P.sunCol.rgb) * 0.05 + length(P.lampCol.rgb) * 0.03));
  return c;
}
fn ggx(nh: f32, a: f32) -> f32 { let a2 = a * a; let d = nh * nh * (a2 - 1.0) + 1.0; return min(a2 / (d * d), 60.0); }
fn vis(f: vec4f, w: vec3f, soft: f32) -> f32 { let g = textureLoad(tN, vec2i(f.xy), 0).w; if (g <= 0.0) { return 1.0; } let d = length(w - P.camPos.xyz); return clamp((g - d) / soft + 0.5, 0.0, 1.0); }
fn qrot(q: vec4f, v: vec3f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

// 碎石：每片为 8 面体的随机拉伸
const OV = array<vec3f, 6>(vec3f(1.,0.,0.), vec3f(-1.,0.,0.), vec3f(0.,1.,0.), vec3f(0.,-1.,0.), vec3f(0.,0.,1.), vec3f(0.,0.,-1.));
const OI = array<u32, 24>(0u,2u,4u, 2u,1u,4u, 1u,3u,4u, 3u,0u,4u, 2u,0u,5u, 1u,2u,5u, 3u,1u,5u, 0u,3u,5u);
fn jv(i: u32, s: f32) -> vec3f { let h = vec3f(hash3(vec3i(i32(s), i32(i), 1)), hash3(vec3i(i32(s), i32(i), 2)), hash3(vec3i(i32(s), i32(i), 3))); return OV[i] * (0.55 + 0.75 * h.x) + (h - 0.5) * 0.9; }
@vertex fn chipV(@builtin(vertex_index) i: u32, @location(0) ps: vec4f, @location(1) q: vec4f, @location(2) sd: vec4f) -> V {
  let f = i / 3u; let a = jv(OI[f * 3u], sd.x); let b = jv(OI[f * 3u + 1u], sd.x); let c = jv(OI[f * 3u + 2u], sd.x);
  let sq = vec3f(1.0, 0.62, 0.85); let v = jv(OI[i], sd.x) * sq; var n = normalize(cross((b - a) * sq, (c - a) * sq)); if (dot(n, (a + b + c) * sq) < 0.0) { n = -n; }
  var o: V; o.w = ps.xyz + qrot(q, v) * ps.w; o.n = qrot(q, n); o.p = proj(o.w); o.c = vec4f(sd.yzw, 1.0); return o;
}
@fragment fn chipF(i: V) -> @location(0) vec4f {
  let k = vis(i.p, i.w, 0.006); if (k < 0.5) { discard; }
  let v = normalize(P.camPos.xyz - i.w); return vec4f(light(i.w, normalize(i.n), v, i.c.rgb, 0.6, vec3f(0.04)), 1.0);
}
// 石尘与光尘
@vertex fn dustV(@builtin(vertex_index) i: u32, @location(0) ps: vec4f, @location(1) c: vec4f) -> V {
  let u = vec2f(f32(i & 1u), f32((i >> 1u) & 1u)) * 2.0 - 1.0; var o: V; o.w = ps.xyz + (normalize(P.camR.xyz) * u.x + normalize(P.camU.xyz) * u.y) * ps.w; o.uv = u; o.c = c; o.p = proj(o.w); return o;
}
@fragment fn dustF(i: V) -> @location(0) vec4f {
  let r = length(i.uv); let n = fbm(vec3f(i.uv * 1.3, i.c.w * 37.0), 3); let a = smoothstep(1.0, 0.1, r + n * 0.6) * smoothstep(1.0, 0.65, r) * i.c.x * vis(i.p, i.w, 0.12);
  let lit = P.sunCol.rgb * inBeam(i.w) * 0.42 + P.lampCol.rgb * 0.22 / max(dot(P.lamp.xyz - i.w, P.lamp.xyz - i.w), 0.2) + vec3f(1.0, 0.86, 0.7) * (0.02 + P.lampCol.w * 3.0);
  return vec4f(lit * a, a * 0.8);
}
@vertex fn moteV(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
  let h = vec3f(hash3(vec3i(i32(k), 1, 0)), hash3(vec3i(i32(k), 2, 0)), hash3(vec3i(i32(k), 3, 0))); let t = P.camR.w; let s = 0.5 + h.x;
  var p = (h - 0.5) * vec3f(3.4, 3.0, 3.4) + vec3f(0.0, 0.6, 0.0); p += vec3f(sin(t * 0.13 * s + h.y * 40.0), sin(t * 0.09 * s + h.z * 50.0), cos(t * 0.11 * s + h.x * 30.0)) * 0.22;
  p.y = fract((p.y + 0.9 - t * 0.008 * s) / 3.0) * 3.0 - 0.9;
  let u = vec2f(f32(i & 1u), f32((i >> 1u) & 1u)) * 2.0 - 1.0; let d = length(p - P.camPos.xyz); let blur = abs(d - P.pPos.w) * 0.0022 + 0.0011;
  var o: V; o.w = p + (normalize(P.camR.xyz) * u.x + normalize(P.camU.xyz) * u.y) * blur; o.uv = u; o.p = proj(o.w);
  let tw = 0.55 + 0.45 * sin(t * (0.6 + h.z) + h.y * 60.0); o.c = vec4f((P.sunCol.rgb * inBeam(p) * 0.10 + P.lampCol.rgb * 0.02) * tw * min(0.0016 * 0.0016 / (blur * blur) * 2.2, 1.6), 1.0); return o;
}
@fragment fn moteF(i: V) -> @location(0) vec4f { let r = length(i.uv); return vec4f(i.c.rgb * smoothstep(1.0, 0.3, r) * vis(i.p, i.w, 0.01), 0.0); }
// 工具：凿 / 锤
@vertex fn toolV(@builtin(instance_index) k: u32, @location(0) p: vec3f, @location(1) n: vec3f, @location(2) m: f32) -> V {
  var o: V; let w = X[k].m * vec4f(p, 1.0); o.w = w.xyz; o.n = normalize((X[k].m * vec4f(n, 0.0)).xyz); o.p = proj(o.w); o.c = vec4f(p, m); return o;
}
@fragment fn toolF(i: V) -> @location(0) vec4f {
  if (vis(i.p, i.w, 0.004) < 0.5) { discard; } let v = normalize(P.camPos.xyz - i.w); let n = normalize(i.n);
  if (i.c.w < 0.5) { let r = 0.30 + 0.12 * noise(i.c.xyz * 60.0) + 0.10 * noise(i.c.xyz * vec3f(400.0, 20.0, 400.0)); return vec4f(light(i.w, n, v, vec3f(0.03), r, vec3f(0.52, 0.50, 0.47)), 1.0); }
  let g = noise(i.c.xyz * vec3f(90.0, 9.0, 90.0)) * 0.5 + noise(i.c.xyz * vec3f(260.0, 22.0, 260.0)) * 0.25; let a = mix(vec3f(0.16, 0.075, 0.032), vec3f(0.34, 0.18, 0.08), 0.5 + g);
  return vec4f(light(i.w, n, v, a, 0.42, vec3f(0.045)), 1.0);
}
// 落点光圈
@vertex fn ringV(@builtin(vertex_index) i: u32) -> V { let u = vec2f(f32(i & 1u), f32((i >> 1u) & 1u)) * 2.0 - 1.0; var o: V; o.uv = u * 1.25; o.w = (X[3].m * vec4f(u.x * 1.25, 0.0, u.y * 1.25, 1.0)).xyz; o.p = proj(o.w); o.c = X[3].col; return o; }
@fragment fn ringF(i: V) -> @location(0) vec4f { let r = length(i.uv); let w = fwidth(r); let a = smoothstep(w * 1.6, 0.0, abs(r - 1.0)) * 0.9 + smoothstep(1.0, 0.0, r) * 0.05; return vec4f(i.c.rgb * a * i.c.a, a * i.c.a * 0.35); }
