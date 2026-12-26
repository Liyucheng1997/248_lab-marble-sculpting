// —— 石料体积：毛坯生成 / 时间轴崩解 / 凿击 / 进度统计 ——
// 主存 u32：低 16 位 = 距离（大端存进 rg，便于硬件三线性），B = 光洁度，A = 风化皮
struct Op {
  lo: vec4u,        // 区域起点；w: 模式
  hi: vec4u,        // 区域终点（不含）；w: 种子
  pos: vec4f,       // 全分辨率体素坐标；w: 半径
  nrm: vec4f,       // 外法线；w: 深度
  tan: vec4f,       // 运笔切向；w: 护形余量（<-50 = 不护形）
  par: vec4f,       // 时间轴 t, 合并当前, 工具, 力度
  dim: vec4f,       // NX NY NZ, 每格的全分辨率体素数
};
@group(0) @binding(0) var<uniform> O: Op;
@group(0) @binding(1) var<storage, read_write> V: array<u32>;
@group(0) @binding(2) var stoneT: texture_3d<f32>;
@group(0) @binding(3) var targetT: texture_3d<f32>;
@group(0) @binding(4) var targetL: texture_3d<f32>;
@group(0) @binding(5) var smp: sampler;
@group(0) @binding(6) var<storage, read_write> C: array<atomic<u32>, 8>;
@group(0) @binding(7) var<storage, read> BR: array<u32>;

fn hash(p: vec3i, s: i32) -> f32 {
  var h = u32(p.x) * 374761393u + u32(p.y) * 668265263u + u32(p.z) * 1440662683u + u32(s) * 2246822519u;
  h = (h ^ (h >> 13u)) * 1274126177u; h = (h ^ (h >> 16u)) * 2654435761u; h ^= h >> 15u;
  return f32(h & 0xffffffu) / 16777215.0;
}
fn noise(p: vec3f) -> f32 {
  let i = vec3i(floor(p)); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash(i, 0), hash(i + vec3i(1,0,0), 0), u.x), mix(hash(i + vec3i(0,1,0), 0), hash(i + vec3i(1,1,0), 0), u.x), u.y),
             mix(mix(hash(i + vec3i(0,0,1), 0), hash(i + vec3i(1,0,1), 0), u.x), mix(hash(i + vec3i(0,1,1), 0), hash(i + vec3i(1,1,1), 0), u.x), u.y), u.z) * 2.0 - 1.0;
}
const G = vec3f(384.0, 512.0, 384.0);
fn far(q: vec3f) -> f32 { return textureSampleLevel(targetL, smp, q / G, 0.0).x * 127.0; }
fn goal(q: vec3f) -> f32 {
  let b = (textureSampleLevel(targetT, smp, q / G, 0.0).x * 255.0 - 128.0) / 127.0 * 3.0;
  if (abs(b) < 2.7) { return b; }
  let l = far(q); return select(min(l, -2.7), max(l, 2.7), b > 0.0);
}
fn smx(a: f32, b: f32, k: f32) -> f32 { let h = max(k - abs(a - b), 0.0) / k; return max(a, b) + h * h * k * 0.25; }

fn block(q: vec3f) -> f32 {                    // 采石场毛坯：两侧留楔孔槽，其余为劈裂面
  let c = abs(q - vec3f(192.0, 255.0, 192.0)) - vec3f(177.0, 252.0, 177.0);
  let far0 = max(max(c.x, c.y), c.z); if (far0 < -46.0) { return far0 + 12.0; }
  let big = noise(q * 0.012 + 3.0) * 5.0 + noise(q * 0.031) * 3.0; let fine = noise(q * 0.10) * 1.6 + noise(q * 0.27) * 0.7;
  let r = 5.0 + big + fine;
  let dx = c.x + 2.0 + fine * 0.4; let dz = c.z + r; let dy = c.y + 4.0 + big * 0.7 + fine * step(20.0, q.y);
  var d = smx(smx(dx, dz, 7.0), dy, 7.0);
  let u = (fract(q.z / 32.0) - 0.5) * 32.0; let gr = 8.5 - length(vec2f(u, max(-c.x, 0.0) - 0.0));   // 半圆楔孔
  let deep = step(0.42, hash(vec3i(i32(floor(q.z / 32.0)), i32(q.x > 192.0), 5), 1));
  d = smx(d, gr - 40.0 * step(q.y, 512.0 - 330.0 * (0.5 + 0.5 * deep)), 1.5);
  return d;
}

// 沃罗诺伊碎块层：中心在雕像外 lim 以内、且尚未到崩落时刻的碎块之并
fn cells(q: vec3f, size: f32, lim: f32, t0: f32, t1: f32, T: f32, sd: i32) -> f32 {
  // 前沿之外整片已知：未到时刻的全在，已过时刻的全落
  let yn = 1.0 - q.y / 512.0; let m = 1.7 * size / 512.0; let u = (T - t0) / (t1 - t0);
  if (u > 0.74 * min(yn + m, 1.0) + 0.26) { return size * 0.9; } if (lim > 1e8 && u < 0.74 * (yn - m)) { return -size * 0.5; }
  let p = q / size; let ic = vec3i(floor(p)); var a = 1e9; var b = 1e9; var ca = vec3f(0.0); var cb = vec3f(0.0);
  for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let i = ic + vec3i(x, y, z); let c = vec3f(i) + 0.12 + 0.76 * vec3f(hash(i, sd), hash(i, sd + 1), hash(i, sd + 2)); let e = c - p; let d = dot(e, e);
    let w = c * size; let tc = mix(t0, t1, 0.74 * (1.0 - clamp(w.y / 512.0, 0.0, 1.0)) + 0.26 * hash(i, sd + 3));
    if (T < tc && far(w) < lim) { if (d < a) { a = d; ca = c; } } else if (d < b) { b = d; cb = c; }
  } } }
  if (a > 1e8) { return size * 0.9; } if (b > 1e8) { return -size * 0.5; }
  return (a - b) / (2.0 * max(length(ca - cb), 0.05)) * size;
}
// 时间轴上的石料状态：返回 (距离, 光洁, 风化)
fn state(q: vec3f, T: f32) -> vec3f {
  let D = goal(q); if (D < -6.0) { return vec3f(D, 0.0, 0.0); }
  let B = block(q); if (B > 7.0) { return vec3f(B, 0.0, 1.0); }
  // 末段：齿凿 → 平凿 → 打磨，自上而下推进
  let f = clamp((T - 0.80) / 0.20 * 1.7 - 0.7 * (1.0 - q.y / 512.0), 0.0, 1.0);
  let claw = abs(fract((q.y + 0.35 * q.x + 5.0 * noise(q * 0.02)) / 4.6) - 0.5) * 2.0;
  let g = (1.0 - smoothstep(0.0, 0.75, f)) * (1.7 + 1.5 * claw + 0.7 * noise(q * 0.22));
  var S = D - g; var fin = mix(0.16, 0.80, smoothstep(0.35, 1.0, f));
  if (T < 0.86 && D < 24.0) { let c = cells(q, 11.0, 5.5, 0.52, 0.84, T, 40) + noise(q * 0.30) * 0.7; if (c < S) { S = c; fin = 0.0; } }
  if (T < 0.62 && D < 64.0) { let c = cells(q, 26.0, 17.0, 0.26, 0.60, T, 20) + noise(q * 0.19) * 1.1 + noise(q * 0.6) * 0.35; if (c < S) { S = c; fin = 0.0; } }
  if (T < 0.36) { let c = cells(q, 58.0, 1e9, 0.02, 0.34, T, 0) + noise(q * 0.09) * 2.2 + noise(q * 0.33) * 0.8; if (c < S) { S = c; fin = 0.0; } }
  if (B > S) { return vec3f(B, 0.0, 1.0); }
  return vec3f(S, fin, clamp(1.0 + (B - S) * 0.55, 0.0, 1.0));
}
fn pack(s: vec3f) -> u32 {
  let d = u32(clamp(s.x / O.dim.w / 128.0 + 0.5, 0.0, 1.0) * 65535.0 + 0.5);
  return (d >> 8u) | ((d & 255u) << 8u) | (u32(clamp(s.y, 0.0, 1.0) * 255.0 + 0.5) << 16u) | (u32(clamp(s.z, 0.0, 1.0) * 255.0 + 0.5) << 24u);
}
fn unpack_(u: u32) -> vec3f {
  let d = f32(((u & 255u) << 8u) | ((u >> 8u) & 255u)) / 65535.0;
  return vec3f((d - 0.5) * 128.0 * O.dim.w, f32((u >> 16u) & 255u) / 255.0, f32(u >> 24u) / 255.0);
}
fn at(v: vec3u) -> u32 { return v.x + u32(O.dim.x) * (v.y + u32(O.dim.y) * v.z); }

@compute @workgroup_size(4, 4, 4)
fn timeline(@builtin(global_invocation_id) id: vec3u) { let v = id + O.lo.xyz; if (any(v >= O.hi.xyz)) { return; } evolve(v); }
@compute @workgroup_size(4, 4, 4)
fn bricks(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let b = BR[O.lo.x + w.x]; let o = vec3u(b % 48u, (b / 48u) % 64u, b / 3072u) * u32(8.0 / O.dim.w);
  evolve(o + l + 4u * vec3u(w.y, w.z & 1u, w.z >> 1u));
}
fn evolve(v: vec3u) {
  let q = (vec3f(v) + 0.5) * O.dim.w; var s = state(q, O.par.x); let i = at(v);
  if (O.par.y > 0.5) { let c = unpack_(V[i]); if (c.x >= s.x - 0.02) { s = vec3f(c.x, select(c.y, max(c.y, s.y), c.x - s.x < 1.5), min(c.z, s.z)); } }
  V[i] = pack(s);
}

// 随机凸多面体碎口
fn shard(v: vec3f, r: f32, sd: i32) -> f32 {
  var d = -1e9; for (var i = 0; i < 11; i++) {
    let z = 1.0 - 2.0 * (f32(i) + 0.5) / 11.0; let a = f32(i) * 2.399963 + hash(vec3i(sd, 0, 0), 3) * 6.28; let s = sqrt(1.0 - z * z);
    let n = normalize(vec3f(s * cos(a), z, s * sin(a)) + 0.5 * (vec3f(hash(vec3i(sd, i, 0), 5), hash(vec3i(sd, i, 1), 5), hash(vec3i(sd, i, 2), 5)) - 0.5));
    d = max(d, dot(v, n) - r * (0.72 + 0.38 * hash(vec3i(sd, i, 3), 5)));
  } return d;
}
@compute @workgroup_size(4, 4, 4)
fn carve(@builtin(global_invocation_id) id: vec3u) {
  let v = id + O.lo.xyz; if (any(v >= O.hi.xyz)) { return; }
  let q = (vec3f(v) + 0.5) * O.dim.w; let i = at(v); var s = unpack_(V[i]); if (s.x > 14.0) { return; }
  let e = q - O.pos.xyz; let n = O.nrm.xyz; let t = O.tan.xyz; let b = cross(n, t); let R = O.pos.w; let dep = O.nrm.w; let sd = i32(O.hi.w);
  let l = vec3f(dot(e, t), dot(e, b), dot(e, n)); let tool = i32(O.par.z + 0.5); let guarded = O.tan.w > -50.0;
  var k = 1e9; var fin = 0.0; var g = O.tan.w;
  if (tool == 0) {          // 尖凿：崩下一块多面碎石
    k = shard(vec3f(l.x, l.y, (l.z - R * 0.62 + dep * 0.55) * 1.05), R, sd) + noise(q * 0.33) * 0.8 + noise(q * 0.8) * 0.3; g += 2.0 + 1.4 * noise(q * 0.16);
  } else if (tool == 1) {   // 齿凿：平行齿槽
    let c = abs(fract(l.y / (R * 0.30)) - 0.5) * 2.0; let w = length(vec2f(l.x / 1.5, l.y)) / R; k = max((w - 1.0) * R * 0.6, -(l.z + dep * (1.0 - w * w * 0.8) - c * 1.9)); fin = 0.16; g += 0.55 + c * 1.1;
  } else if (tool == 2) {   // 平凿：削面
    let w = length(vec2f(l.x / 1.35, l.y)) / R; k = max((w - 1.0) * R * 0.6, -(l.z + dep * (1.0 - w * w))); fin = 0.38; g += 0.20 + 0.15 * noise(q * 0.25);
  } else {                  // 锉刀 / 抛光：贴面渐进
    let w = length(e) / R; if (w > 1.0 || abs(s.x) > 6.0) { return; }
    let f = (1.0 - w * w) * O.par.w; let x = 1.0 / G * 2.2; let u = q / G;
    var m = 0.0; for (var a = 0; a < 3; a++) { var o = vec3f(0.0); o[a] = x[a]; let c1 = textureSampleLevel(stoneT, smp, u + o, 0.0).xy; let c2 = textureSampleLevel(stoneT, smp, u - o, 0.0).xy; m += dot(c1 + c2, vec2f(65280.0, 255.0)) / 65535.0; }
    m = (m / 6.0 - 0.5) * 128.0 * O.dim.w; let D = goal(q);
    var x2 = s.x + (m - s.x) * f * select(0.55, 0.35, tool == 4);
    if (guarded) { x2 = max(s.x, min(x2 + f * select(0.55, 0.30, tool == 4), D)); if (s.x < D) { x2 = max(x2, min(s.x + f * 0.5, D)); } }
    let goalFin = select(0.62, 1.0, tool == 4);
    let y = select(s.y, min(s.y + f * 0.16, goalFin), s.y < goalFin);
    V[i] = pack(vec3f(x2, y, s.z * (1.0 - f * 0.5))); return;
  }
  var c = -k; if (guarded) { c = min(c, goal(q) - g); }
  if (c > s.x) { s.x = c; }
  if (abs(c - s.x) < 1.2 && c > -4.0) { s.y = fin; s.z = 0.0; }
  V[i] = pack(s);
}

@compute @workgroup_size(4, 4, 4)
fn count(@builtin(global_invocation_id) id: vec3u) {
  let v = id * 4u + 1u; if (any(v >= vec3u(O.dim.xyz))) { return; }
  let q = (vec3f(v) + 0.5) * O.dim.w; let s = unpack_(V[at(v)]); let D = far(q);
  if (s.x < 0.0) { atomicAdd(&C[0], 1u); if (D > 3.0) { atomicAdd(&C[1], 1u); } }
  if (D < 0.0) { atomicAdd(&C[2], 1u); if (s.x >= 0.0) { atomicAdd(&C[3], 1u); } }
  if (block(q) < 0.0 && D > 3.0) { atomicAdd(&C[4], 1u); }
  if (abs(s.x) < 2.0) { atomicAdd(&C[5], 1u); atomicAdd(&C[6], u32(s.y * 100.0)); }
}
