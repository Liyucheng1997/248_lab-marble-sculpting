// —— 场景求交：石料（球面步进）+ 解析几何的圆厅与台座 ——
fn sdStone(p: vec3f) -> f32 { return decode(textureSampleLevel(stoneT, smp, toUVW(p), 0.0).xy); }
fn attrStone(p: vec3f) -> vec2f { return textureSampleLevel(stoneT, smp, toUVW(p), 0.0).zw; }
fn nrmStone(p: vec3f, e: f32) -> vec3f {
  let k = vec2f(1.0, -1.0);
  return normalize(k.xyy * sdStone(p + k.xyy * e) + k.yyx * sdStone(p + k.yyx * e) + k.yxy * sdStone(p + k.yxy * e) + k.xxx * sdStone(p + k.xxx * e) + vec3f(1e-9));
}
fn boxHit(ro: vec3f, rd: vec3f) -> vec2f {
  let b = boxHalf() * 0.998; let inv = 1.0 / select(rd, vec3f(1e-7), abs(rd) < vec3f(1e-7));
  let a = (vec3f(-b.x, 0.001, -b.z) - ro) * inv; let c = (vec3f(b.x, 2.0 * b.y, b.z) - ro) * inv;
  let mn = min(a, c); let mx = max(a, c);
  return vec2f(max(max(mn.x, mn.y), max(mn.z, 0.0)), min(mx.x, min(mx.y, mx.z)));
}
fn traceStone(ro: vec3f, rd: vec3f, tmax: f32) -> f32 {
  let h = boxHit(ro, rd); let v = P.grid.w;
  if (h.x >= h.y || h.x > tmax) { return -1.0; }
  var t = h.x; let end = min(h.y, tmax);
  for (var i = 0; i < 160; i++) {
    let d = sdStone(ro + rd * t);
    if (d < v * 0.12) { return t + d * 0.6; }
    t += max(d * 0.92, v * 0.22);
    if (t > end) { return -1.0; }
  }
  return -1.0;
}
fn occStone(ro: vec3f, rd: vec3f, tmax: f32) -> bool {
  let h = boxHit(ro, rd); let v = P.grid.w;
  if (h.x >= h.y || h.x > tmax) { return false; }
  var t = h.x + v * 0.3; let end = min(h.y, tmax);
  for (var i = 0; i < 90; i++) {
    let d = sdStone(ro + rd * t);
    if (d < v * 0.05) { return true; }
    t += max(d, v * 0.35);
    if (t > end) { return false; }
  }
  return false;
}
// 带盖圆柱 (y0,y1,r)
fn cyl(ro: vec3f, rd: vec3f, y0: f32, y1: f32, r: f32, best: ptr<function, f32>, n: ptr<function, vec3f>) {
  let a = dot(rd.xz, rd.xz); let b = dot(ro.xz, rd.xz); let c = dot(ro.xz, ro.xz) - r * r;
  let D = b * b - a * c;
  if (D > 0.0 && a > 1e-8) {
    let t = (-b - sqrt(D)) / a; let y = ro.y + rd.y * t;
    if (t > 1e-4 && t < *best && y > y0 && y < y1) { *best = t; *n = vec3f((ro.xz + rd.xz * t) / r, 0.0).xzy; }
  }
  let yc = select(y1, y0, rd.y > 0.0); let t = (yc - ro.y) / rd.y; let q = ro.xz + rd.xz * t;
  if (t > 1e-4 && t < *best && dot(q, q) < r * r) { *best = t; *n = vec3f(0.0, -sign(rd.y), 0.0); }
}
const PL = array<vec3f, 7>(vec3f(-1.7, -1.56, 0.74), vec3f(-1.56, -1.50, 0.66), vec3f(-1.50, -1.45, 0.60), vec3f(-1.45, -0.20, 0.52), vec3f(-0.20, -0.16, 0.56), vec3f(-0.16, -0.11, 0.60), vec3f(-0.11, 0.0, 0.66));
fn tracePlinth(ro: vec3f, rd: vec3f, tmax: f32, n: ptr<function, vec3f>) -> f32 {
  // 先测外包圆柱
  let a = dot(rd.xz, rd.xz); let b = dot(ro.xz, rd.xz); let c = dot(ro.xz, ro.xz) - 0.56;
  if (b * b - a * c < 0.0) { return -1.0; }
  var best = tmax; var nn = vec3f(0.0);
  for (var i = 0; i < 7; i++) { cyl(ro, rd, PL[i].x, PL[i].y, PL[i].z, &best, &nn); }
  *n = nn; return select(-1.0, best, best < tmax);
}
fn occluded(ro: vec3f, rd: vec3f, tmax: f32) -> bool {
  var n: vec3f;
  if (tracePlinth(ro, rd, tmax, &n) > 0.0) { return true; }
  return occStone(ro, rd, tmax);
}

struct Hit { t: f32, n: vec3f, m: u32, };   // m: 0 天空 1 石料 2 台座 3 地面 4 墙 5 穹顶
// 天眼：光轴（过雕像胸口、沿日光方向）与穹顶的交点处开圆窗，光束因此总落在石料上
const AIM = vec3f(0.0, 0.45, 0.0);
fn axisDist(p: vec3f) -> f32 { let q = p - AIM; return length(q - P.sunDir.xyz * dot(q, P.sunDir.xyz)); }
fn oculus() -> vec3f { let o = AIM - vec3f(0.0, SPRING, 0.0); let b = dot(o, P.sunDir.xyz); return AIM + P.sunDir.xyz * (-b + sqrt(b * b - dot(o, o) + ROOM * ROOM)); }
fn traceRoom(ro: vec3f, rd: vec3f) -> Hit {
  var h: Hit; h.m = 0u; h.t = 1e6;
  if (rd.y < -1e-5) { let t = (FLOOR - ro.y) / rd.y; let q = ro.xz + rd.xz * t; if (dot(q, q) < ROOM * ROOM) { h.t = t; h.n = vec3f(0.0, 1.0, 0.0); h.m = 3u; return h; } }
  let a = dot(rd.xz, rd.xz); let b = dot(ro.xz, rd.xz); let c = dot(ro.xz, ro.xz) - ROOM * ROOM;
  let t = (-b + sqrt(max(b * b - a * c, 0.0))) / max(a, 1e-8); let y = ro.y + rd.y * t;
  if (y < SPRING) { h.t = t; let q = (ro + rd * t).xz / ROOM; h.n = vec3f(-q.x, 0.0, -q.y); h.m = 4u; return h; }
  let o = ro - vec3f(0.0, SPRING, 0.0); let bb = dot(o, rd); let tt = -bb + sqrt(max(bb * bb - dot(o, o) + ROOM * ROOM, 0.0));
  let q = ro + rd * tt;
  if (axisDist(q) < P.skyCol.w && dot(q, P.sunDir.xyz) > 0.0) { return h; }
  h.t = tt; h.n = -(q - vec3f(0.0, SPRING, 0.0)) / ROOM; h.m = 5u; return h;
}
fn traceAll(ro: vec3f, rd: vec3f) -> Hit {
  var h = traceRoom(ro, rd); var n: vec3f;
  let tp = tracePlinth(ro, rd, h.t, &n); if (tp > 0.0) { h.t = tp; h.n = n; h.m = 2u; }
  let ts = traceStone(ro, rd, h.t); if (ts > 0.0) { h.t = ts; h.m = 1u; }
  return h;
}

// —— 建筑表面：反照率 + 浮雕法线 ——
struct Surf { alb: vec3f, n: vec3f, rough: f32, occ: f32, };
fn sst(a: f32, b: f32, x: f32) -> f32 { return smoothstep(a, b, x); }
fn bevel(x: f32, w: f32, s: f32) -> f32 { return sst(w + s, w, abs(x)); }

fn wallH(th: f32, y: f32) -> vec2f {      // x: 凸起高度, y: 遮蔽
  let bay = 12.0; let u = fract(th / (2.0 * PI) * bay) - 0.5; let w = u * 2.0 * PI * ROOM / bay;   // 弧长
  var h = 0.0; var o = 1.0;
  let Y = y - FLOOR;
  // 壁柱（成对，带凹槽）
  let c1 = abs(abs(w) - 1.72);
  if (Y > 0.35 && Y < 4.6) {
    let p = sst(0.24, 0.21, c1); h += p * (0.22 - 0.02 * sst(0.3, 1.0, abs(cos(c1 * 52.0))) );
    // 壁龛：拱顶
    let ny = max(Y - 2.75, 0.0); let nr = length(vec2f(w, ny * 1.0));
    let ni = sst(0.98, 0.92, nr) * sst(0.55, 0.62, Y); h -= ni * 0.5; o *= 1.0 - ni * (0.55 + 0.25 * sst(0.1, 0.9, nr));
    let fr = sst(0.12, 0.09, abs(nr - 1.08)) * sst(0.55, 0.62, Y); h += fr * 0.08;
  }
  h += 0.16 * sst(0.38, 0.33, Y);                                        // 踢脚
  h += 0.20 * bevel(Y - 4.78, 0.10, 0.03) + 0.30 * bevel(Y - 5.35, 0.10, 0.03) + 0.36 * bevel(Y - 5.52, 0.05, 0.02);  // 檐部
  h += 0.03 * step(0.5, fract(w * 3.6)) * bevel(Y - 5.18, 0.05, 0.01);   // 齿饰
  h += 0.26 * bevel(Y - 6.75, 0.10, 0.04);
  let pn = max(abs(w) - 1.2, abs(Y - 6.1) - 0.32); h += 0.04 * sst(0.03, 0.0, abs(pn));
  return vec2f(h, o);
}
fn domeH(th: f32, el: f32) -> vec2f {     // 五圈 24 列内凹方格
  let N = 24.0; let u = fract(th / (2.0 * PI) * N) - 0.5; let e = el / (0.5 * PI);   // 0..1
  let k = clamp((e - 0.05) / 0.68, 0.0, 0.9999) * 5.0; let v = fract(k) - 0.5;
  let inb = step(0.05, e) * step(e, 0.73);
  let q = max(abs(u), abs(v)) ;
  var h = 0.0; for (var i = 0; i < 3; i++) { let a = 0.41 - 0.07 * f32(i); h -= 0.11 * sst(a + 0.012, a - 0.012, q); }
  return vec2f(h * inb, 1.0 - 0.35 * inb * sst(0.42, 0.25, q));
}
fn floorAlb(p: vec2f) -> vec3f {
  let s = 1.5; let g = p / s; let c = floor(g); let f = fract(g) - 0.5; let k = i32(c.x + c.y) & 1;
  let white = vec3f(0.56, 0.53, 0.48); let por = vec3f(0.20, 0.075, 0.07); let gial = vec3f(0.50, 0.33, 0.14); let gran = vec3f(0.23, 0.23, 0.235);
  var a = white; let e = max(abs(f.x), abs(f.y));
  if (e < 0.44) { a = select(gial, white, k == 0); if (k == 0) { if (length(f) < 0.36) { a = select(por, gran, (i32(c.x) & 1) == 0); } } else { if (e < 0.30) { a = select(gran, por, (i32(c.x) & 1) == 0); } } }
  let r = length(p); if (r < 1.9) { a = select(por, white, r > 1.55 || (r > 1.02 && r < 1.12)); }
  let n = fbm(vec3f(p * 1.7, f32(k) * 9.0 + c.x), 3); let v = 1.0 - sst(0.0, 0.06, abs(fbm(vec3f(p * 0.9 + n, 3.0), 3)));
  return a * (0.92 + 0.35 * n) * (1.0 + 0.25 * v);
}
fn roomSurf(p: vec3f, h: Hit, detail: bool) -> Surf {
  var s: Surf; s.n = h.n; s.occ = 1.0; s.rough = 0.8;
  if (h.m == 3u) { s.alb = floorAlb(p.xz); s.rough = 0.16; return s; }
  if (h.m == 2u) {
    let v = 1.0 - sst(0.0, 0.10, abs(fbm(p * 2.6 + fbm(p * 1.4, 3) * 1.6, 4)));
    s.alb = mix(vec3f(0.055, 0.058, 0.062), vec3f(0.42, 0.40, 0.36), v * 0.35); s.rough = 0.22; return s;
  }
  let th = atan2(p.x, p.z);
  if (h.m == 4u) {
    if (!detail) { s.alb = vec3f(0.42, 0.34, 0.26); return s; }
    let e = 0.012; let y = p.y; let c = wallH(th, y); let hu = wallH(th + e / ROOM, y).x; let hv = wallH(th, y + e).x;
    let tu = vec3f(cos(th), 0.0, -sin(th)); let gu = (hu - c.x) / e; let gv = (hv - c.x) / e;
    s.n = normalize(h.n - tu * clamp(gu, -2.0, 2.0) - vec3f(0.0, 1.0, 0.0) * clamp(gv, -2.0, 2.0)); s.occ = c.y;
    let Y = y - FLOOR; let m = fbm(vec3f(th * ROOM, y, 0.0) * 1.1, 4);
    var a = mix(vec3f(0.50, 0.40, 0.30), vec3f(0.36, 0.17, 0.12), sst(0.3, 0.7, abs(m) * 2.2) * 0.5);
    if (Y > 4.6 && Y < 5.6) { a = vec3f(0.56, 0.52, 0.45); }
    if (Y > 5.6) { a = vec3f(0.46, 0.40, 0.33); }
    if (c.x > 0.12) { a = vec3f(0.60, 0.55, 0.47); }
    s.alb = a * (0.9 + 0.3 * m); s.rough = 0.5; return s;
  }
  let el = asin(clamp((p.y - SPRING) / ROOM, 0.0, 1.0));
  if (!detail) { s.alb = vec3f(0.44, 0.40, 0.34); return s; }
  let e = 0.0016; let c = domeH(th, el); let gu = (domeH(th + e, el).x - c.x) / (e * ROOM * max(cos(el), 0.1)); let gv = (domeH(th, el + e).x - c.x) / (e * ROOM);
  let tu = vec3f(cos(th), 0.0, -sin(th)); let tv = cross(h.n, tu) * -1.0;
  s.n = normalize(h.n - tu * clamp(gu, -2.0, 2.0) - tv * clamp(gv, -2.0, 2.0)); s.occ = c.y;
  s.alb = vec3f(0.50, 0.46, 0.40) * (0.85 + 0.5 * fbm(p * 0.9, 4));
  let ad = axisDist(p) - P.skyCol.w; if (dot(p, P.sunDir.xyz) > 0.0 && ad < 0.34) {      // 天眼石圈
    let rad = normalize((p - oculus()) - P.sunDir.xyz * dot(p - oculus(), P.sunDir.xyz)); let k = ad / 0.34; s.n = normalize(h.n + rad * (sst(0.75, 1.0, k) * 0.9 - sst(0.35, 0.0, k) * 0.9 + 0.5 * sin(k * 18.0) * step(0.35, k) * step(k, 0.75))); s.occ = 1.0; s.alb = vec3f(0.60, 0.55, 0.47); }
  return s;
}
