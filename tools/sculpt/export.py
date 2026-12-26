"""把雕像体积导出为网页用的稀疏砖块格式（gzip）。

用法: python export.py apollo|veiled|nike
石料网格 384x512x384 体素；距离以体素为单位，负值在内。
文件: 'MRBL' | u32 版本,NX,NY,NZ,砖块数 | 低分辨率距离场 int8 (96x128x96, 单位 4 体素/8) | 砖块索引 u32[] | 每砖 512 体素的窄带距离 u8 平面(按体素位差分)
"""
import sys, gzip, struct, time, importlib
import numpy as np
from numba import njit, prange
from sdf import samp, sheet, blur

NX, NY, NZ = 384, 512, 384
BAND = 3.0      # 体素

@njit(parallel=True, fastmath=True, cache=True)
def resample(vol, org, h, out, scale, off):
    nz, ny, nx = out.shape
    lo = org; hx = org[0] + h*(vol.shape[2]-1); hy = org[1] + h*(vol.shape[1]-1); hz = org[2] + h*(vol.shape[0]-1)
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x = (i + .5 - nx/2) * scale + off[0]; y = (j + .5) * scale + off[1]; z = (k + .5 - nz/2) * scale + off[2]
                ex = max(lo[0]-x, x-hx, 0.); ey = max(lo[1]-y, y-hy, 0.); ez = max(lo[2]-z, z-hz, 0.)
                out[k, j, i] = (samp(vol, org, h, x, y, z) + (ex*ex+ey*ey+ez*ez)**.5) / scale

@njit(fastmath=True, cache=True)
def sweep(d, it):
    """低分辨率网格上做快速扫描，得到真正的距离（保持已知窄带不动）。单位=格。"""
    nz, ny, nx = d.shape; known = np.abs(d) < .9; u = np.where(known, np.abs(d), 1e3)
    for q in range(it * 8):
        zr = range(nz) if q & 1 else range(nz-1, -1, -1); yr = range(ny) if q & 2 else range(ny-1, -1, -1); xr = range(nx) if q & 4 else range(nx-1, -1, -1)
        for k in zr:
            for j in yr:
                for i in xr:
                    if known[k, j, i]: continue
                    a = min(u[k, j, max(i-1, 0)], u[k, j, min(i+1, nx-1)]); b = min(u[k, max(j-1, 0), i], u[k, min(j+1, ny-1), i]); c = min(u[max(k-1, 0), j, i], u[min(k+1, nz-1), j, i])
                    if a > b: a, b = b, a
                    if b > c: b, c = c, b
                    if a > b: a, b = b, a
                    t = a + 1
                    if t > b:
                        t = .5*(a + b + (2 - (a-b)**2)**.5)
                        if t > c:
                            s = a + b + c; t = (s + max(s*s - 3*(a*a+b*b+c*c-1), 0.)**.5)/3
                    if t < u[k, j, i]: u[k, j, i] = t
    return np.where(d < 0, -u, u)

def main(name):
    mod = importlib.import_module(name); t = time.time()
    H = .1
    vol, org = mod.build(H)
    if name == 'veiled': vol = blur(vol, .45)
    # 贴合石料：底部落在 y=6 体素处，整体放大到留 14 体素余量
    solid = np.argwhere(vol[::2, ::2, ::2] < 0) * 2
    lo = solid.min(0) * H + org[::-1]; hi = solid.max(0) * H + org[::-1]
    ext = hi - lo; scale = max(ext[2]/(NX-62), ext[1]/(NY-30), ext[0]/(NZ-62))
    off = np.array([(lo[2]+hi[2])/2, lo[1] - 7*scale, (lo[0]+hi[0])/2])
    out = np.zeros((NZ, NY, NX), np.float32); resample(vol, org, H, out, scale, off)
    out[:, :7, :] = np.maximum(out[:, :7, :], (6.5 - np.arange(7))[None, :, None])
    print('scale cm/voxel', scale, 'extent', ext)
    np.save(f'tools/sculpt/.cache_{name}_vox.npy', out.astype(np.float16))
    low = out.reshape(NZ//4, 4, NY//4, 4, NX//4, 4).mean((1, 3, 5)) / 4
    low = sweep(low.astype(np.float64), 2)
    low8 = np.clip(np.round(low * 4), -127, 127).astype(np.int8)
    q = np.clip(np.round(out / BAND * 127) + 128, 1, 255).astype(np.uint8)
    B = 8
    b = q.reshape(NZ//B, B, NY//B, B, NX//B, B).transpose(0, 2, 4, 1, 3, 5).reshape(-1, B**3)
    mn = b.min(1); mx = b.max(1); idx = np.where((mn < 250) & (mx > 6))[0].astype(np.uint32)
    br = b[idx].reshape(-1, 8, 8, 8).copy()
    # 三维差分预测（Lorenzo），便于 gzip
    r = br.astype(np.int16)
    for ax in (1, 2, 3): r = np.diff(r, axis=ax, prepend=0)
    r = (r & 255).astype(np.uint8).reshape(-1, 512).T          # 同位素成平面
    raw = b'MRBL' + struct.pack('<5I', 1, NX, NY, NZ, len(idx)) + low8.tobytes() + idx.tobytes() + r.tobytes()
    z = gzip.compress(raw, 9); open(f'public/statues/{name}.bin', 'wb').write(z)
    print(name, 'bricks', len(idx), 'raw %.1fMB gz %.2fMB' % (len(raw)/1e6, len(z)/1e6), time.time() - t)
    sheet(out, np.array([-NX/2, 0., -NZ/2]), 1., sys.argv[2] if len(sys.argv) > 2 else f'tools/sculpt/.cache_{name}.png', (0, NY/2, 0), 1230, angles=(-20, 30, 85), fov=25)

if __name__ == '__main__': main(sys.argv[1])
