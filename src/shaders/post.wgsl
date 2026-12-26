struct Post { a: vec4f, b: vec4f, };   // a: 曝光, 辉光, 暗角, 颗粒  b: 时间, 暗场(转场), 宽高
@group(0) @binding(0) var<uniform> Q: Post;
@group(0) @binding(1) var s: sampler;
@group(0) @binding(2) var tCol: texture_2d<f32>;
@group(0) @binding(3) var tFx: texture_2d<f32>;
@group(0) @binding(4) var tBloom: texture_2d<f32>;
struct VO { @builtin(position) p: vec4f, @location(0) uv: vec2f, };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO { var o: VO; let u = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); o.uv = u; o.p = vec4f(u.x * 2.0 - 1.0, 1.0 - u.y * 2.0, 0.0, 1.0); return o; }
fn hdr(uv: vec2f) -> vec3f { let f = textureSampleLevel(tFx, s, uv, 0.0); return textureSampleLevel(tCol, s, uv, 0.0).rgb * (1.0 - f.a) + f.rgb; }
// AgX（近似多项式）
fn agx(c0: vec3f) -> vec3f {
  let m = mat3x3f(vec3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051), vec3f(0.0784335999999992, 0.878468636469772, 0.0784336), vec3f(0.0792237451477643, 0.0791661274605434, 0.879142973793104));
  var c = m * c0; c = clamp((log2(max(c, vec3f(1e-10))) + 12.47393) / 16.5, vec3f(0.0), vec3f(1.0));
  let x2 = c * c; let x4 = x2 * x2; c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
  // 观感：压深暗部、提高光
  c = pow(max(c, vec3f(0.0)), vec3f(1.38)); c = mix(vec3f(dot(c, vec3f(0.2126, 0.7152, 0.0722))), c, 1.32);
  let mi = mat3x3f(vec3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438), vec3f(-0.0980208811401368, 1.15190312990417, -0.0980434501171241), vec3f(-0.0990297440797205, -0.0989611768448433, 1.15107367264116));
  return clamp(mi * c, vec3f(0.0), vec3f(1.0));
}
fn h(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(12.9898, 78.233)) + Q.b.x * 7.13) * 43758.5453); }
@fragment fn fs(i: VO) -> @location(0) vec4f {
  var c = hdr(i.uv); let b = textureSampleLevel(tBloom, s, i.uv, 0.0).rgb; c = mix(c, b, Q.a.y);
  let q = (i.uv - 0.5) * vec2f(Q.b.z / Q.b.w, 1.0); c *= 1.0 - Q.a.z * smoothstep(0.25, 1.15, length(q));
  // 轻锐化
  let e = 1.0 / vec2f(textureDimensions(tCol)); let nb = (textureSampleLevel(tCol, s, i.uv + vec2f(e.x, 0.0), 0.0).rgb + textureSampleLevel(tCol, s, i.uv - vec2f(e.x, 0.0), 0.0).rgb + textureSampleLevel(tCol, s, i.uv + vec2f(0.0, e.y), 0.0).rgb + textureSampleLevel(tCol, s, i.uv - vec2f(0.0, e.y), 0.0).rgb) * 0.25;
  let base = textureSampleLevel(tCol, s, i.uv, 0.0).rgb; c += clamp((base - nb) * 0.55, -base * 0.25, base * 0.25);
  c = agx(c * Q.a.x) * 1.10; c *= Q.b.y;
  c += (h(i.p.xy) - 0.5) * Q.a.w;
  return vec4f(c, 1.0);
}
// 辉光降采样 / 升采样
@group(0) @binding(5) var tSrc: texture_2d<f32>;
@fragment fn down(i: VO) -> @location(0) vec4f {
  let e = 1.0 / vec2f(textureDimensions(tSrc)); var c = textureSampleLevel(tSrc, s, i.uv, 0.0).rgb * 4.0;
  for (var k = 0; k < 4; k++) { let o = vec2f(f32(k & 1) * 2.0 - 1.0, f32(k >> 1u) * 2.0 - 1.0) * e; c += textureSampleLevel(tSrc, s, i.uv + o, 0.0).rgb; }
  return vec4f(min(c / 8.0, vec3f(40.0)), 1.0);
}
@fragment fn up(i: VO) -> @location(0) vec4f {
  let e = 1.0 / vec2f(textureDimensions(tSrc)); var c = vec3f(0.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { c += textureSampleLevel(tSrc, s, i.uv + vec2f(f32(x), f32(y)) * e, 0.0).rgb * f32((2 - abs(x)) * (2 - abs(y))); } }
  return vec4f(c / 16.0, 0.62);
}
