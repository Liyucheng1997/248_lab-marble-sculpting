"""SDF 建模基础库（numba 并行）。单位：厘米；x 右、y 上、z 朝前。负值在内部。"""
import numpy as np, math
from numba import njit, prange

J = dict(fastmath=True, cache=True)

@njit(inline='always', fastmath=True)
def clamp(x, a, b): return a if x < a else (b if x > b else x)

@njit(inline='always', fastmath=True)
def sstep(a, b, x):
    t = clamp((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)

@njit(inline='always', fastmath=True)
def smin(a, b, k):
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * h * k * (1 / 6.0)

@njit(inline='always', fastmath=True)
def smax(a, b, k): return -smin(-a, -b, k)

@njit(inline='always', fastmath=True)
def ell(px, py, pz, cx, cy, cz, rx, ry, rz):
    x = px - cx; y = py - cy; z = pz - cz
    k0 = math.sqrt((x / rx) ** 2 + (y / ry) ** 2 + (z / rz) ** 2)
    k1 = math.sqrt((x / (rx * rx)) ** 2 + (y / (ry * ry)) ** 2 + (z / (rz * rz)) ** 2)
    if k1 < 1e-9: return -min(rx, ry, rz)
    return k0 * (k0 - 1.0) / k1

@njit(inline='always', fastmath=True)
def cap(px, py, pz, ax, ay, az, bx, by, bz, r1, r2):
    vx = bx - ax; vy = by - ay; vz = bz - az
    wx = px - ax; wy = py - ay; wz = pz - az
    t = clamp((wx * vx + wy * vy + wz * vz) / (vx * vx + vy * vy + vz * vz + 1e-12), 0.0, 1.0)
    dx = wx - t * vx; dy = wy - t * vy; dz = wz - t * vz
    return math.sqrt(dx * dx + dy * dy + dz * dz) - (r1 + (r2 - r1) * t)

@njit(inline='always', fastmath=True)
def h3(x, y, z):
    h = (x * 374761393 + y * 668265263 + z * 1440662683) & 0xffffffff
    h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff
    h ^= h >> 16
    return (h & 0xffffff) / 16777215.0

@njit(fastmath=True, cache=True)
def noise(x, y, z):
    xi = math.floor(x); yi = math.floor(y); zi = math.floor(z)
    fx = x - xi; fy = y - yi; fz = z - zi
    xi = int(xi); yi = int(yi); zi = int(zi)
    u = fx * fx * (3 - 2 * fx); v = fy * fy * (3 - 2 * fy); w = fz * fz * (3 - 2 * fz)
    s = 0.0
    for c in range(8):
        a = c & 1; b = (c >> 1) & 1; d = c >> 2
        s += (u if a else 1 - u) * (v if b else 1 - v) * (w if d else 1 - w) * h3(xi + a, yi + b, zi + d)
    return s * 2 - 1

@njit(parallel=True, **J)
def render(vol, org, h, W, H, eye, tgt, fov, light, out):
    """球面步进预览：主光软阴影 + AO。"""
    nz, ny, nx = vol.shape
    f = tgt - eye; f /= np.sqrt((f * f).sum())
    up = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up); r /= np.sqrt((r * r).sum()); u = np.cross(r, f)
    L = light / np.sqrt((light * light).sum())
    tf = math.tan(fov * 0.5)
    lo = org; hi = org + h * np.array([nx - 1.0, ny - 1.0, nz - 1.0])
    for j in prange(H):
        for i in range(W):
            sx = (2 * (i + .5) / W - 1) * tf * W / H; sy = (1 - 2 * (j + .5) / H) * tf
            dx = f[0] + r[0] * sx + u[0] * sy; dy = f[1] + r[1] * sx + u[1] * sy; dz = f[2] + r[2] * sx + u[2] * sy
            l = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= l; dy /= l; dz /= l
            t0 = 0.0; t1 = 1e9
            for o, d, a, b in ((eye[0], dx, lo[0], hi[0]), (eye[1], dy, lo[1], hi[1]), (eye[2], dz, lo[2], hi[2])):
                if abs(d) < 1e-9: d = 1e-9
                ta = (a - o) / d; tb = (b - o) / d
                t0 = max(t0, min(ta, tb)); t1 = min(t1, max(ta, tb))
            c = 0.13
            if t0 < t1:
                t = t0 + 1e-3; hit = False
                for _ in range(300):
                    d = samp(vol, org, h, eye[0] + dx * t, eye[1] + dy * t, eye[2] + dz * t)
                    if d < 0.004: hit = True; break
                    t += max(d * 0.8, 0.01)
                    if t > t1: break
                if hit:
                    x = eye[0] + dx * t; y = eye[1] + dy * t; z = eye[2] + dz * t; e = h
                    gx = samp(vol, org, h, x + e, y, z) - samp(vol, org, h, x - e, y, z)
                    gy = samp(vol, org, h, x, y + e, z) - samp(vol, org, h, x, y - e, z)
                    gz = samp(vol, org, h, x, y, z + e) - samp(vol, org, h, x, y, z - e)
                    g = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9; gx /= g; gy /= g; gz /= g
                    nl = max(0.0, gx * L[0] + gy * L[1] + gz * L[2])
                    sh = 1.0
                    if nl > 0:
                        s = 2.5 * h
                        for _ in range(90):
                            d = samp(vol, org, h, x + gx * h + L[0] * s, y + gy * h + L[1] * s, z + gz * h + L[2] * s)
                            sh = min(sh, 9 * d / s)
                            if sh < 0.01: sh = 0.0; break
                            s += max(d * .8, 0.05)
                            if s > 40: break
                    ao = 0.0; w = 1.0; tot = 0.0
                    for q in range(1, 7):
                        s = 0.25 * q * q * .55
                        d = samp(vol, org, h, x + gx * s, y + gy * s, z + gz * s)
                        ao += w * clamp(d / s, 0.0, 1.0); tot += w; w *= .85
                    ao /= tot
                    fl = 0.5 + 0.5 * (gy * .7 - gx * L[0] * .7)
                    c = 0.86 * (nl * max(sh, 0.0) * 1.05 + ao * ao * (0.10 + 0.26 * fl))
            out[j, i] = c

@njit(inline='always', fastmath=True)
def samp(vol, org, h, x, y, z):
    nz, ny, nx = vol.shape
    fx = clamp((x - org[0]) / h, 0.0, nx - 1.001); fy = clamp((y - org[1]) / h, 0.0, ny - 1.001); fz = clamp((z - org[2]) / h, 0.0, nz - 1.001)
    i = int(fx); j = int(fy); k = int(fz); fx -= i; fy -= j; fz -= k
    a = vol[k, j, i] * (1 - fx) + vol[k, j, i + 1] * fx
    b = vol[k, j + 1, i] * (1 - fx) + vol[k, j + 1, i + 1] * fx
    c = vol[k + 1, j, i] * (1 - fx) + vol[k + 1, j, i + 1] * fx
    d = vol[k + 1, j + 1, i] * (1 - fx) + vol[k + 1, j + 1, i + 1] * fx
    return (a * (1 - fy) + b * fy) * (1 - fz) + (c * (1 - fy) + d * fy) * fz

@njit(parallel=True, **J)
def blur(vol, sig):
    """可分离高斯。"""
    nz, ny, nx = vol.shape; r = int(math.ceil(sig * 2.6)); w = np.exp(-.5 * (np.arange(-r, r + 1) / sig) ** 2); w /= w.sum()
    a = np.empty_like(vol); b = np.empty_like(vol)
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                s = 0.
                for q in range(-r, r + 1): s += w[q + r] * vol[k, j, min(max(i + q, 0), nx - 1)]
                a[k, j, i] = s
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                s = 0.
                for q in range(-r, r + 1): s += w[q + r] * a[k, min(max(j + q, 0), ny - 1), i]
                b[k, j, i] = s
    for j in prange(ny):
        for k in range(nz):
            for i in range(nx):
                s = 0.
                for q in range(-r, r + 1): s += w[q + r] * b[min(max(k + q, 0), nz - 1), j, i]
                a[k, j, i] = s
    return a

def sheet(vol, org, h, path, center, dist, angles=(0, 38, 90), W=620, H=820, fov=26, light=None, pitch=0):
    """多角度联排预览图。"""
    from PIL import Image
    ims = []
    for a in angles:
        if isinstance(a, tuple): a, p = a
        else: p = pitch
        a = math.radians(a); p = math.radians(p); c = np.array(center, float)
        eye = c + dist * np.array([math.sin(a) * math.cos(p), math.sin(p), math.cos(a) * math.cos(p)])
        L = np.array(light if light is not None else [math.sin(a - .75), 0.85, math.cos(a - .75)], float)
        out = np.zeros((H, W), np.float32)
        render(vol, np.array(org, float), float(h), W, H, eye, c, math.radians(fov), L, out)
        ims.append(out)
    im = np.clip(np.hstack(ims), 0, 1) ** (1 / 2.2)
    Image.fromarray((im * 255).astype(np.uint8)).save(path)
