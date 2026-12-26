// —— 公共：参数、随机数、噪声、石料体积采样 ——
struct Params {
  camPos: vec4f,    // w: 帧号
  camR: vec4f,      // 已乘 tan(fov/2)*aspect；w: 时间
  camU: vec4f,      // 已乘 tan(fov/2)；w: 静止累计 spp
  camF: vec4f,      // w: 光圈半径
  pPos: vec4f,      // w: 对焦距离
  pR: vec4f,
  pU: vec4f,
  pF: vec4f,
  res: vec4f,       // xy 分辨率, zw 抖动
  sunDir: vec4f,    // w: 太阳角半径
  sunCol: vec4f,    // w: 空气散射强度
  skyCol: vec4f,    // w: 天眼半径
  lamp: vec4f,      // xyz 位置, w 半径
  lampCol: vec4f,   // w: 环境补光
  stone: vec4f,     // 石种, 平均自由程(体素), 光洁覆盖, 时间轴进度
  grid: vec4f,      // NX NY NZ, 体素世界尺寸
  misc: vec4f,      // 上一帧抖动 xy, 历史上限, 透视强度
  hover: vec4f,     // 悬停点, w: 半径(世界)；0 = 无
  hoverN: vec4f,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var stoneT: texture_3d<f32>;
@group(0) @binding(2) var smp: sampler;

const PI = 3.14159265;
const FLOOR = -1.7;
const ROOM = 9.0;
const SPRING = 5.2;

var<private> seed: u32;
fn pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn rnd() -> f32 { seed = pcg(seed); return f32(seed >> 8u) / 16777216.0; }
fn rnd2() -> vec2f { let a = rnd(); return vec2f(a, rnd()); }

fn hash3(p: vec3i) -> f32 {
  var h = u32(p.x) * 374761393u + u32(p.y) * 668265263u + u32(p.z) * 1440662683u;
  h = (h ^ (h >> 13u)) * 1274126177u; h ^= h >> 16u;
  return f32(h & 0xffffffu) / 16777215.0;
}
fn noise(p: vec3f) -> f32 {
  let i = vec3i(floor(p)); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3i(1,0,0)), u.x), mix(hash3(i + vec3i(0,1,0)), hash3(i + vec3i(1,1,0)), u.x), u.y),
             mix(mix(hash3(i + vec3i(0,0,1)), hash3(i + vec3i(1,0,1)), u.x), mix(hash3(i + vec3i(0,1,1)), hash3(i + vec3i(1,1,1)), u.x), u.y), u.z) * 2.0 - 1.0;
}
fn fbm(p0: vec3f, oct: i32) -> f32 {
  var p = p0; var s = 0.0; var a = 0.5;
  for (var i = 0; i < oct; i++) { s += a * noise(p); p = p * 2.03 + vec3f(17.1, 9.2, 5.7); a *= 0.5; }
  return s;
}

fn boxHalf() -> vec3f { return vec3f(P.grid.x, P.grid.y, P.grid.z) * P.grid.w * 0.5; }
fn toUVW(p: vec3f) -> vec3f { let b = boxHalf(); return (p + vec3f(b.x, 0.0, b.z)) / (2.0 * b); }
fn decode(c: vec2f) -> f32 { return ((c.x * 65280.0 + c.y * 255.0) / 65535.0 - 0.5) * 128.0 * P.grid.w; }
