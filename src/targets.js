// 参考造型：往目标体素场里填充经典练习形体（半身像 / 石壶）。
// 约定 f > 0 为目标实体内部。

function smax(a, b, k) {
  // smooth union（针对“内部为正”的场取平滑最大值）
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.max(a, b) + h * h * k * 0.25;
}

function ellipsoid(px, py, pz, cx, cy, cz, rx, ry, rz) {
  const dx = (px - cx) / rx, dy = (py - cy) / ry, dz = (pz - cz) / rz;
  return (1 - Math.sqrt(dx * dx + dy * dy + dz * dz)) * Math.min(rx, ry, rz);
}

function box(px, py, pz, cx, cy, cz, hx, hy, hz) {
  return Math.min(hx - Math.abs(px - cx), hy - Math.abs(py - cy), hz - Math.abs(pz - cz));
}

function bustSDF(x, y, z, W, H, D) {
  const cx = (W - 1) / 2, cz = (D - 1) / 2;
  let v = box(x, y, z, cx, 16, cz, 21, 7, 17);                    // 底座
  v = smax(v, ellipsoid(x, y, z, cx, 36, cz, 27, 13, 16), 6);     // 双肩
  v = smax(v, ellipsoid(x, y, z, cx, 48, cz + 1, 11, 15, 10), 7); // 颈
  v = smax(v, ellipsoid(x, y, z, cx, 72, cz - 1, 15, 19, 16.5), 6); // 头
  v = smax(v, ellipsoid(x, y, z, cx, 66, cz + 9, 9, 9, 8), 5);    // 下颌/面部体量
  return v;
}

const VASE_PROFILE = [
  [12, 12], [20, 17], [34, 24], [48, 26], [64, 19], [78, 10], [88, 9.5], [96, 14], [100, 15],
];

function vaseRadius(y) {
  const P = VASE_PROFILE;
  if (y <= P[0][0]) return P[0][1];
  if (y >= P[P.length - 1][0]) return P[P.length - 1][1];
  for (let i = 0; i < P.length - 1; i++) {
    if (y >= P[i][0] && y <= P[i + 1][0]) {
      let t = (y - P[i][0]) / (P[i + 1][0] - P[i][0]);
      t = t * t * (3 - 2 * t);
      return P[i][1] + (P[i + 1][1] - P[i][1]) * t;
    }
  }
  return P[0][1];
}

function vaseSDF(x, y, z, W, H, D) {
  const cx = (W - 1) / 2, cz = (D - 1) / 2;
  const radial = Math.hypot(x - cx, z - cz);
  return Math.min(vaseRadius(y) - radial, y - 12, 100 - y);
}

export function fillTarget(field, name) {
  const { W, H, D, f } = field;
  const sdf = name === 'bust' ? bustSDF : name === 'vase' ? vaseSDF : null;
  if (!sdf) { f.fill(-10); return; }
  for (let z = 0; z < D; z++)
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++)
        f[field.idx(x, y, z)] = sdf(x, y, z, W, H, D);
}
