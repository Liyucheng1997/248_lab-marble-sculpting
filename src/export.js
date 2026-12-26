// 把当前石料用 Surface Nets 转为三角网格，写成二进制 STL（毫米，高约 200mm，可直接 3D 打印）
export async function exportSTL(stone) {
  const d = stone.d, [X, Y, Z] = stone.dim, step = stone.k === 1 ? 2 : 1, nx = X / step, ny = Y / step, nz = Z / step, f = new Float32Array(nx * ny * nz), slab = 32;
  const rb = d.createBuffer({ size: X * Y * slab * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  for (let z0 = 0; z0 < Z; z0 += slab) {
    const e = d.createCommandEncoder(); e.copyBufferToBuffer(stone.buf, z0 * X * Y * 4, rb, 0, rb.size); d.queue.submit([e.finish()]); await rb.mapAsync(GPUMapMode.READ); const u = new Uint8Array(rb.getMappedRange());
    for (let z = 0; z < slab; z += step) for (let y = 0; y < Y; y += step) for (let x = 0; x < X; x += step) { const i = ((z * Y + y) * X + x) * 4; f[(((z0 + z) / step) * ny + y / step) * nx + x / step] = ((u[i] << 8) | u[i + 1]) / 65535 - .5; }
    rb.unmap();
  }
  rb.destroy();
  // 底面与边界封口
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) if (!i || !j || !k || i === nx - 1 || j === ny - 1 || k === nz - 1) { const q = (k * ny + j) * nx + i; if (f[q] < .002) f[q] = .002; }
  const id = new Int32Array(nx * ny * nz).fill(-1), P = [], s = 200 / ny, sx = 1, sy = nx, sz = nx * ny, off = [0, sx, sy, sx + sy, sz, sx + sz, sy + sz, sx + sy + sz], E = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  for (let k = 0; k < nz - 1; k++) { for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const q = (k * ny + j) * nx + i; let m = 0; for (let c = 0; c < 8; c++) if (f[q + off[c]] < 0) m |= 1 << c; if (!m || m === 255) continue; let a = 0, b = 0, g = 0, n = 0;
    for (const [u, v] of E) { if (((m >> u) & 1) === ((m >> v) & 1)) continue; const fu = f[q + off[u]], t = fu / (fu - f[q + off[v]]); a += (u & 1) + t * ((v & 1) - (u & 1)); b += ((u >> 1) & 1) + t * (((v >> 1) & 1) - ((u >> 1) & 1)); g += (u >> 2) + t * ((v >> 2) - (u >> 2)); n++; }
    id[q] = P.length / 3; P.push((i + a / n - nx / 2) * s, (j + b / n) * s, (k + g / n - nz / 2) * s);
  } if (k % 24 === 0) await new Promise((r) => setTimeout(r)); }
  const T = [], quad = (a, b, c, d, flip) => { if (a < 0 || b < 0 || c < 0 || d < 0) return; flip ? T.push(a, c, b, a, d, c) : T.push(a, b, c, a, c, d); };
  for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) for (let i = 1; i < nx - 1; i++) {
    const q = (k * ny + j) * nx + i, s0 = f[q] < 0;
    if (s0 !== f[q + sx] < 0) quad(id[q - sy - sz], id[q - sz], id[q], id[q - sy], !s0); if (s0 !== f[q + sy] < 0) quad(id[q - sx - sz], id[q - sx], id[q], id[q - sz], !s0); if (s0 !== f[q + sz] < 0) quad(id[q - sx - sy], id[q - sy], id[q], id[q - sx], !s0);
  }
  const n = T.length / 3, buf = new ArrayBuffer(84 + n * 50), dv = new DataView(buf); dv.setUint32(80, n, true);
  for (let t = 0, o = 84; t < n; t++, o += 50) { const p = [0, 1, 2].map((c) => T[t * 3 + c] * 3); // STL 约定 z 向上
    const v = p.map((q) => [P[q], -P[q + 2], P[q + 1]]), a = v[1].map((c, i) => c - v[0][i]), b = v[2].map((c, i) => c - v[0][i]); let N = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; const l = Math.hypot(...N) || 1; [...N.map((c) => c / l), ...v[0], ...v[1], ...v[2]].forEach((c, i) => dv.setFloat32(o + i * 4, c, true)); }
  return { blob: new Blob([buf], { type: 'model/stl' }), tris: n };
}
