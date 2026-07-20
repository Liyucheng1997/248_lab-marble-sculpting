// 体素密度场：f > 0 为石料实心，f <= 0 为已凿空。
// fresh: 0 = 原始风化外皮, 1 = 新凿出的石面; polish: 打磨光洁度 0..1

function hash3(x, y, z) {
  let h = (x * 374761393 + y * 668265263 + z * 2147483647) | 0;
  h = (h ^ (h >> 13)) * 1274126177;
  h = h ^ (h >> 16);
  return (h & 0x7fffffff) / 0x7fffffff;
}

function lerp(a, b, t) { return a + (b - a) * t; }

// 简单三维值噪声（用于石料表面起伏与断口凹凸）
export function noise3(x, y, z) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  const xf = x - xi, yf = y - yi, zf = z - zi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf), w = zf * zf * (3 - 2 * zf);
  const n000 = hash3(xi, yi, zi),     n100 = hash3(xi + 1, yi, zi);
  const n010 = hash3(xi, yi + 1, zi), n110 = hash3(xi + 1, yi + 1, zi);
  const n001 = hash3(xi, yi, zi + 1),     n101 = hash3(xi + 1, yi, zi + 1);
  const n011 = hash3(xi, yi + 1, zi + 1), n111 = hash3(xi + 1, yi + 1, zi + 1);
  return lerp(
    lerp(lerp(n000, n100, u), lerp(n010, n110, u), v),
    lerp(lerp(n001, n101, u), lerp(n011, n111, u), v),
    w
  );
}

export function fbm3(x, y, z, oct = 3) {
  let sum = 0, amp = 0.5, f = 1;
  for (let i = 0; i < oct; i++) {
    sum += amp * noise3(x * f, y * f, z * f);
    amp *= 0.5; f *= 2.1;
  }
  return sum;
}

export class VoxelField {
  constructor(W, H, D) {
    this.W = W; this.H = H; this.D = D;
    this.f = new Float32Array(W * H * D);
    this.fresh = new Float32Array(W * H * D);
    this.polish = new Float32Array(W * H * D);
  }

  idx(x, y, z) { return x + this.W * (y + this.H * z); }

  // 初始化为一块采出的毛料：带噪声起伏的粗糙方料
  initBlock(seed = 0) {
    const { W, H, D, f } = this;
    const mx = 12, my = 8, mz = 12;
    this.fresh.fill(0);
    this.polish.fill(0);
    for (let z = 0; z < D; z++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const d = Math.min(x - mx, W - 1 - mx - x, y - my, H - 1 - my - y, z - mz, D - 1 - mz - z);
          const n = (fbm3(x * 0.09 + seed, y * 0.09, z * 0.09) - 0.5) * 5.0;
          f[this.idx(x, y, z)] = d - 1.5 + n;
        }
      }
    }
  }

  // 三线性采样密度
  sample(x, y, z) {
    const { W, H, D, f } = this;
    x = Math.max(0, Math.min(W - 1.001, x));
    y = Math.max(0, Math.min(H - 1.001, y));
    z = Math.max(0, Math.min(D - 1.001, z));
    const xi = x | 0, yi = y | 0, zi = z | 0;
    const xf = x - xi, yf = y - yi, zf = z - zi;
    const i = this.idx(xi, yi, zi);
    const sx = 1, sy = W, sz = W * H;
    const c00 = lerp(f[i], f[i + sx], xf);
    const c10 = lerp(f[i + sy], f[i + sy + sx], xf);
    const c01 = lerp(f[i + sz], f[i + sz + sx], xf);
    const c11 = lerp(f[i + sy + sz], f[i + sy + sz + sx], xf);
    return lerp(lerp(c00, c10, yf), lerp(c01, c11, yf), zf);
  }

  sampleAttr(arr, x, y, z) {
    const { W, H } = this;
    x = Math.max(0, Math.min(this.W - 1.001, x));
    y = Math.max(0, Math.min(this.H - 1.001, y));
    z = Math.max(0, Math.min(this.D - 1.001, z));
    const xi = x | 0, yi = y | 0, zi = z | 0;
    const xf = x - xi, yf = y - yi, zf = z - zi;
    const i = this.idx(xi, yi, zi);
    const sx = 1, sy = W, sz = W * H;
    const c00 = lerp(arr[i], arr[i + sx], xf);
    const c10 = lerp(arr[i + sy], arr[i + sy + sx], xf);
    const c01 = lerp(arr[i + sz], arr[i + sz + sx], xf);
    const c11 = lerp(arr[i + sy + sz], arr[i + sy + sz + sx], xf);
    return lerp(lerp(c00, c10, yf), lerp(c01, c11, yf), zf);
  }

  // 记录旧值到 journal（一次笔画内每个体素只记一次）
  _record(journal, i) {
    if (journal && !journal.touched.has(i)) {
      journal.touched.add(i);
      journal.indices.push(i);
      journal.f.push(this.f[i]);
      journal.fresh.push(this.fresh[i]);
      journal.polish.push(this.polish[i]);
    }
  }

  // 球形凿除，noiseAmp 让断口带崩裂的粗糙感
  carveSphere(cx, cy, cz, r, noiseAmp, journal) {
    const { W, H, D, f } = this;
    const R = r * (1 + noiseAmp) + 2;
    const x0 = Math.max(1, Math.floor(cx - R)), x1 = Math.min(W - 2, Math.ceil(cx + R));
    const y0 = Math.max(1, Math.floor(cy - R)), y1 = Math.min(H - 2, Math.ceil(cy + R));
    const z0 = Math.max(1, Math.floor(cz - R)), z1 = Math.min(D - 2, Math.ceil(cz + R));
    let removed = 0;
    for (let z = z0; z <= z1; z++) {
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const dx = x - cx, dy = y - cy, dz = z - cz;
          const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          const rr = r * (1 + (noise3(x * 0.55, y * 0.55, z * 0.55) - 0.5) * 2 * noiseAmp);
          const v = dist - rr;
          const i = this.idx(x, y, z);
          if (v < f[i]) {
            this._record(journal, i);
            if (f[i] > 0 && v <= 0) removed++;
            f[i] = v;
          }
          if (dist < rr + 2.2) {
            this._record(journal, i);
            this.fresh[i] = 1;
            this.polish[i] = 0;
          }
        }
      }
    }
    return { removed, aabb: [x0, y0, z0, x1, y1, z1] };
  }

  // 定向椭球凿除（平凿/齿凿用），n 为凿入方向，t/b 为切面基向量
  carveEllipsoid(cx, cy, cz, rt, rb, rn, n, t, b, noiseAmp, journal) {
    const { W, H, D, f } = this;
    const R = Math.max(rt, rb, rn) * (1 + noiseAmp) + 2;
    const x0 = Math.max(1, Math.floor(cx - R)), x1 = Math.min(W - 2, Math.ceil(cx + R));
    const y0 = Math.max(1, Math.floor(cy - R)), y1 = Math.min(H - 2, Math.ceil(cy + R));
    const z0 = Math.max(1, Math.floor(cz - R)), z1 = Math.min(D - 2, Math.ceil(cz + R));
    const rmin = Math.min(rt, rb, rn);
    let removed = 0;
    for (let z = z0; z <= z1; z++) {
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const dx = x - cx, dy = y - cy, dz = z - cz;
          const u = dx * t[0] + dy * t[1] + dz * t[2];
          const v2 = dx * b[0] + dy * b[1] + dz * b[2];
          const w = dx * n[0] + dy * n[1] + dz * n[2];
          const q = Math.sqrt((u / rt) ** 2 + (v2 / rb) ** 2 + (w / rn) ** 2);
          const nz = 1 + (noise3(x * 0.5, y * 0.5, z * 0.5) - 0.5) * 2 * noiseAmp;
          const val = (q - nz) * rmin;
          const i = this.idx(x, y, z);
          if (val < f[i]) {
            this._record(journal, i);
            if (f[i] > 0 && val <= 0) removed++;
            f[i] = val;
          }
          if (q < 1.35) {
            this._record(journal, i);
            this.fresh[i] = 1;
            this.polish[i] = 0;
          }
        }
      }
    }
    return { removed, aabb: [x0, y0, z0, x1, y1, z1] };
  }

  // 平滑（锉刀/抛光）：局部密度做小半径模糊，polishGain 提升光洁度
  smoothRegion(cx, cy, cz, r, blend, polishGain, journal) {
    const { W, H, D, f } = this;
    const x0 = Math.max(2, Math.floor(cx - r)), x1 = Math.min(W - 3, Math.ceil(cx + r));
    const y0 = Math.max(2, Math.floor(cy - r)), y1 = Math.min(H - 3, Math.ceil(cy + r));
    const z0 = Math.max(2, Math.floor(cz - r)), z1 = Math.min(D - 3, Math.ceil(cz + r));
    const sx = 1, sy = W, sz = W * H;
    const nx = x1 - x0 + 1, ny = y1 - y0 + 1, nz2 = z1 - z0 + 1;
    const tmp = new Float32Array(nx * ny * nz2);
    for (let z = z0; z <= z1; z++)
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
          const i = this.idx(x, y, z);
          tmp[(x - x0) + nx * ((y - y0) + ny * (z - z0))] =
            (f[i] * 2 + f[i + sx] + f[i - sx] + f[i + sy] + f[i - sy] + f[i + sz] + f[i - sz]) / 8;
        }
    const r2 = r * r;
    for (let z = z0; z <= z1; z++)
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
          const dx = x - cx, dy = y - cy, dz = z - cz;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 > r2) continue;
          const fall = 1 - Math.sqrt(d2 / r2);
          const i = this.idx(x, y, z);
          const target = tmp[(x - x0) + nx * ((y - y0) + ny * (z - z0))];
          this._record(journal, i);
          f[i] = lerp(f[i], target, blend * fall);
          if (Math.abs(f[i]) < 3) {
            this.fresh[i] = Math.min(1, this.fresh[i] + 0.4 * fall);
            this.polish[i] = Math.min(1, this.polish[i] + polishGain * fall);
          }
        }
    return { removed: 0, aabb: [x0, y0, z0, x1, y1, z1] };
  }
}
