"""逐缕雕刻的卷发：每一缕是贴着颅骨生长、逐渐卷紧的带沟槽锥形发束。"""
import numpy as np, math
from numba import njit, prange
from sdf import *

M = 22   # 每缕中心线采样数

def project(pt, dfn, off=0.):
    for _ in range(40):
        d = dfn(*pt) - off
        g = grad(dfn, pt); pt = pt - g * d
        if abs(d) < 1e-3: break
    return pt

def grad(dfn, p, e=.05):
    g = np.array([dfn(p[0]+e, p[1], p[2]) - dfn(p[0]-e, p[1], p[2]), dfn(p[0], p[1]+e, p[2]) - dfn(p[0], p[1]-e, p[2]), dfn(p[0], p[1], p[2]+e) - dfn(p[0], p[1], p[2]-e)])
    return g / (np.linalg.norm(g) + 1e-9)

def make_lock(p0, dir0, dfn, L, w, t, curl, lift, base, rng, twist=1.6):
    """返回 (M, 11)：中心 3 + 侧向 3 + 法向 3 + 半宽 + 厚。curl 为总转角（弧度，带符号）。"""
    out = np.zeros((M, 11)); p = p0.copy(); n = grad(dfn, p)
    d = dir0 - n * dir0.dot(n); d /= np.linalg.norm(d) + 1e-9
    ds = L / (M - 1)
    for i in range(M):
        s = i / (M - 1)
        n = grad(dfn, p); d = d - n * d.dot(n); d /= np.linalg.norm(d) + 1e-9
        b = np.cross(n, d)
        h = base + lift * math.sin(min(s * 1.25, 1.) * math.pi * .5) * (1 - .35 * s)
        prof = (.42 + 1.0 * math.sin(math.pi * min(s * 1.15 + .12, 1.) ** .8)) * (1 - .55 * s ** 2.2)
        W = w * max(prof, .16) * (1 - .55 * sst(.82, 1., s)); T = t * (.75 + .45 * math.sin(math.pi * min(1, s + .1))) * (1 - .45 * sst(.8, 1., s))
        out[i] = np.r_[p + n * h, b, n, W, T]
        a = curl * (twist + 1) * s ** twist * ds / L          # 越到发梢卷得越紧
        d = d * math.cos(a) + b * math.sin(a)
        p = project(p + d * ds, dfn)
    return out

def sst(a, b, x):
    t = min(max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t)

@njit(parallel=True, fastmath=True, cache=True)
def splat(vol, org, h, L, strands, depth, k):
    """把发束平滑并入 vol。L: (N, M, 11)。"""
    nz, ny, nx = vol.shape; N = L.shape[0]; m = L.shape[1]
    bb = np.zeros((N, 6))
    for a in range(N):
        for c in range(3):
            lo = 1e9; hi = -1e9
            for i in range(m):
                r = L[a, i, 9] + L[a, i, 10] + .6
                lo = min(lo, L[a, i, c] - r); hi = max(hi, L[a, i, c] + r)
            bb[a, c] = (lo - org[c]) / h; bb[a, c + 3] = (hi - org[c]) / h
    for kz in prange(nz):
        z = org[2] + kz * h
        for a in range(N):
            if kz < bb[a, 2] or kz > bb[a, 5]: continue
            for j in range(max(0, int(bb[a, 1])), min(ny, int(bb[a, 4]) + 1)):
                y = org[1] + j * h
                for i in range(max(0, int(bb[a, 0])), min(nx, int(bb[a, 3]) + 1)):
                    x = org[0] + i * h
                    best = 1e9; bi = 0; bt = 0.
                    for q in range(m - 1):
                        ax = L[a, q, 0]; ay = L[a, q, 1]; az = L[a, q, 2]
                        vx = L[a, q+1, 0] - ax; vy = L[a, q+1, 1] - ay; vz = L[a, q+1, 2] - az
                        t = clamp(((x-ax)*vx + (y-ay)*vy + (z-az)*vz) / (vx*vx + vy*vy + vz*vz + 1e-12), 0., 1.)
                        dx = x - ax - t*vx; dy = y - ay - t*vy; dz = z - az - t*vz
                        # 以半宽归一，避免卷曲处被别的圈抢走
                        D = dx*dx + dy*dy + dz*dz
                        if D < best: best = D; bi = q; bt = t
                    if best > 9: continue
                    u = 1 - bt; q = bi
                    cx = x - (L[a,q,0]*u + L[a,q+1,0]*bt); cy = y - (L[a,q,1]*u + L[a,q+1,1]*bt); cz = z - (L[a,q,2]*u + L[a,q+1,2]*bt)
                    v = cx*(L[a,q,3]*u + L[a,q+1,3]*bt) + cy*(L[a,q,4]*u + L[a,q+1,4]*bt) + cz*(L[a,q,5]*u + L[a,q+1,5]*bt)
                    n = cx*(L[a,q,6]*u + L[a,q+1,6]*bt) + cy*(L[a,q,7]*u + L[a,q+1,7]*bt) + cz*(L[a,q,8]*u + L[a,q+1,8]*bt)
                    W = L[a,q,9]*u + L[a,q+1,9]*bt; T = L[a,q,10]*u + L[a,q+1,10]*bt
                    l2 = max(best - v*v - n*n, 0.)
                    r = math.sqrt((v/W)**2 + (n/T)**2 + l2/(W*W))
                    d = (r - 1) * min(W, T) if r < 1 else math.sqrt(best) * (1 - 1 / r)
                    s = (q + bt) / (m - 1)
                    ph = v / W * strands[a] * math.pi * .5
                    gv = math.cos(ph + .7 * math.sin(s * 5 + a))
                    amp = depth * min(1., W / .5) * (1 - .5 * s)
                    d += amp * (1 - math.sqrt(abs(gv) + .02)) * (1 if n > -T * .3 else 0)
                    if d < vol[kz, j, i] + k: vol[kz, j, i] = smin(vol[kz, j, i], d, k)
