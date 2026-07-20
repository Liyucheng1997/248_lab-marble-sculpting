// 分块 Surface Nets 网格提取：只重建被凿动的区块，保证雕刻实时流畅。
// 法线由密度场梯度求出（平滑、与断口噪声一致），因此三角形绕序不敏感，材质用 DoubleSide。
import * as THREE from 'three';

const EDGES = [];
for (let a = 0; a < 8; a++) {
  for (const axis of [1, 2, 4]) {
    if (!(a & axis)) EDGES.push([a, a | axis]);
  }
}
const CORNER = [];
for (let c = 0; c < 8; c++) CORNER.push([c & 1, (c >> 1) & 1, (c >> 2) & 1]);

export class ChunkedMesher {
  constructor(field, material, chunkSize = 16) {
    this.field = field;
    this.material = material;
    this.cs = chunkSize;
    this.nx = Math.ceil((field.W - 1) / chunkSize);
    this.ny = Math.ceil((field.H - 1) / chunkSize);
    this.nz = Math.ceil((field.D - 1) / chunkSize);
    this.meshes = new Array(this.nx * this.ny * this.nz).fill(null);
    this.dirty = new Set();
    this.group = new THREE.Group();
  }

  cidx(i, j, k) { return i + this.nx * (j + this.ny * k); }

  markAll() {
    for (let k = 0; k < this.nz; k++)
      for (let j = 0; j < this.ny; j++)
        for (let i = 0; i < this.nx; i++) this.dirty.add(this.cidx(i, j, k));
  }

  // 体素 AABB 变动 → 标记依赖它的区块（含 1 格重叠区）
  markDirty([x0, y0, z0, x1, y1, z1]) {
    const cs = this.cs;
    const i0 = Math.max(0, Math.floor((x0 - 2) / cs)), i1 = Math.min(this.nx - 1, Math.floor((x1 + 2) / cs));
    const j0 = Math.max(0, Math.floor((y0 - 2) / cs)), j1 = Math.min(this.ny - 1, Math.floor((y1 + 2) / cs));
    const k0 = Math.max(0, Math.floor((z0 - 2) / cs)), k1 = Math.min(this.nz - 1, Math.floor((z1 + 2) / cs));
    for (let k = k0; k <= k1; k++)
      for (let j = j0; j <= j1; j++)
        for (let i = i0; i <= i1; i++) this.dirty.add(this.cidx(i, j, k));
  }

  // 每帧调用，按预算重建脏区块
  update(budget = Infinity) {
    let n = 0;
    for (const c of this.dirty) {
      if (n++ >= budget) break;
      this.dirty.delete(c);
      this.remeshChunk(c);
    }
  }

  remeshChunk(c) {
    const k = Math.floor(c / (this.nx * this.ny));
    const j = Math.floor((c - k * this.nx * this.ny) / this.nx);
    const i = c - this.nx * (j + this.ny * k);
    const geo = this.buildChunkGeometry(i, j, k);
    let mesh = this.meshes[c];
    if (geo) {
      if (mesh) {
        mesh.geometry.dispose();
        mesh.geometry = geo;
      } else {
        mesh = new THREE.Mesh(geo, this.material);
        mesh.castShadow = mesh.receiveShadow = true;
        this.meshes[c] = mesh;
        this.group.add(mesh);
      }
    } else if (mesh) {
      mesh.geometry.dispose();
      this.group.remove(mesh);
      this.meshes[c] = null;
    }
  }

  buildChunkGeometry(ci, cj, ck) {
    const F = this.field, cs = this.cs;
    const { W, H, D, f } = F;
    // 本区块拥有的格点范围
    const gx0 = ci * cs, gx1 = Math.min(gx0 + cs, W - 1);
    const gy0 = cj * cs, gy1 = Math.min(gy0 + cs, H - 1);
    const gz0 = ck * cs, gz1 = Math.min(gz0 + cs, D - 1);
    // 顶点生成覆盖到负方向 1 格“幽灵”单元（与相邻块的顶点位置逐位一致，无接缝）
    const vx0 = Math.max(0, gx0 - 1), vy0 = Math.max(0, gy0 - 1), vz0 = Math.max(0, gz0 - 1);
    const vnx = gx1 - vx0, vny = gy1 - vy0, vnz = gz1 - vz0; // 单元数（单元 c 用格点 c..c+1）
    if (vnx <= 0 || vny <= 0 || vnz <= 0) return null;

    const vmap = new Int32Array(vnx * vny * vnz).fill(-1);
    const positions = [], normals = [], surf = [];
    const indices = [];
    const cf = new Float32Array(8);

    const vmidx = (x, y, z) => (x - vx0) + vnx * ((y - vy0) + vny * (z - vz0));
    const sy = W, sz = W * H;

    for (let z = vz0; z < gz1; z++) {
      for (let y = vy0; y < gy1; y++) {
        for (let x = vx0; x < gx1; x++) {
          const base = x + W * (y + H * z);
          let mask = 0;
          for (let c = 0; c < 8; c++) {
            const o = CORNER[c];
            const v = f[base + o[0] + o[1] * sy + o[2] * sz];
            cf[c] = v;
            if (v > 0) mask |= 1 << c;
          }
          if (mask === 0 || mask === 255) continue;
          // 顶点 = 所有符号变化棱上交点的平均
          let px = 0, py = 0, pz = 0, cnt = 0;
          for (const [a, b] of EDGES) {
            const fa = cf[a], fb = cf[b];
            if ((fa > 0) === (fb > 0)) continue;
            const t = fa / (fa - fb);
            const oa = CORNER[a], ob = CORNER[b];
            px += oa[0] + (ob[0] - oa[0]) * t;
            py += oa[1] + (ob[1] - oa[1]) * t;
            pz += oa[2] + (ob[2] - oa[2]) * t;
            cnt++;
          }
          if (!cnt) continue;
          const wx = x + px / cnt, wy = y + py / cnt, wz = z + pz / cnt;
          // 梯度法线（f>0 在内，故取负梯度朝外）
          const e = 1.0;
          let nX = F.sample(wx - e, wy, wz) - F.sample(wx + e, wy, wz);
          let nY = F.sample(wx, wy - e, wz) - F.sample(wx, wy + e, wz);
          let nZ = F.sample(wx, wy, wz - e) - F.sample(wx, wy, wz + e);
          const len = Math.hypot(nX, nY, nZ) || 1;
          vmap[vmidx(x, y, z)] = positions.length / 3;
          positions.push(wx, wy, wz);
          normals.push(nX / len, nY / len, nZ / len);
          surf.push(F.sampleAttr(F.fresh, wx, wy, wz), F.sampleAttr(F.polish, wx, wy, wz));
        }
      }
    }
    if (!positions.length) return null;

    // 面生成：遍历本块拥有的格点，对每条符号变化的棱连接周围 4 个单元的顶点
    const AX = [
      [1, 0, 0], [0, 1, 0], [0, 0, 1],
    ];
    const getVert = (x, y, z) => {
      if (x < vx0 || y < vy0 || z < vz0 || x >= gx1 || y >= gy1 || z >= gz1) return -1;
      return vmap[vmidx(x, y, z)];
    };
    for (let z = gz0; z < gz1; z++) {
      for (let y = gy0; y < gy1; y++) {
        for (let x = gx0; x < gx1; x++) {
          const i0 = x + W * (y + H * z);
          const s0 = f[i0] > 0;
          for (let d = 0; d < 3; d++) {
            const [dx, dy, dz] = AX[d];
            if (x + dx > W - 1 || y + dy > H - 1 || z + dz > D - 1) continue;
            const s1 = f[i0 + dx + dy * sy + dz * sz] > 0;
            if (s0 === s1) continue;
            // 该棱周围 4 个单元（在与棱垂直的两个轴上各取 0/-1）
            const [ax, ay, az] = AX[(d + 1) % 3];
            const [bx, by, bz] = AX[(d + 2) % 3];
            const v00 = getVert(x - ax - bx, y - ay - by, z - az - bz);
            const v10 = getVert(x - bx, y - by, z - bz);
            const v11 = getVert(x, y, z);
            const v01 = getVert(x - ax, y - ay, z - az);
            if (v00 < 0 || v10 < 0 || v11 < 0 || v01 < 0) continue;
            if (s0) {
              indices.push(v00, v10, v11, v00, v11, v01);
            } else {
              indices.push(v00, v11, v10, v00, v01, v11);
            }
          }
        }
      }
    }
    if (!indices.length) return null;

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
    geo.setAttribute('aSurf', new THREE.Float32BufferAttribute(surf, 2));
    geo.setIndex(indices);
    geo.computeBoundingSphere();
    return geo;
  }
}
