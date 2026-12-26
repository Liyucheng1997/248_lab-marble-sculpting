"""《阿波罗》胸像：微侧转的头、短卷发、月桂冠、裸胸与圆座。"""
import numpy as np, math, sys, time
from numba import njit, prange
from sdf import *
import head, hair

@njit(fastmath=True, cache=True)
def scalp(x, y, z):
    d = skull(x, y, z)
    n = cap(x, y, z, 0, -4, -2.8, 0, -14, -3.2, 5.0, 5.2)
    return smin(d, n, 2.5)

@njit(fastmath=True, cache=True)
def skull(x, y, z): return head.skull_d(x, y, z)

def hairline(p):
    """>0 在发区内。"""
    x, y, z = abs(p[0]), p[1], p[2]
    if z > 2.2: return y - (6.3 - .012 * x ** 3)
    if z > -.6: return y - (-1.6 + 1.25 * max(0, z - .2))
    if z > -3.2: return y - (1.9 + .2 * z) if y > -5 and x > 4 and z > -2.6 else y + 6.2
    return y + 8.4

def locks(rng):
    out = []; st = []
    whorl = np.array([0.6, 11.2, -4.2])
    N = 330; g = math.pi * (3 - math.sqrt(5))
    seeds = []
    for i in range(N):
        yy = 1 - 2 * (i + .5) / N; r = math.sqrt(1 - yy * yy); a = i * g
        v = np.array([r * math.cos(a), yy, r * math.sin(a)]) + rng.normal(0, .035, 3)
        p = hair.project(np.array([0, 2.6, -.8]) + v * 10, skull if v[1] > -.35 else scalp)
        if hairline(p) > 0: seeds.append(p)
    # 额前与鬓角加一排整齐的主卷
    for sx in (-1, 1):
        for x, y, z in ((.75, 7.0, 8.0), (2.3, 6.9, 7.6), (3.9, 6.3, 6.6), (5.3, 5.2, 5.2), (6.2, 3.7, 3.6), (6.8, 1.9, 2.4), (6.9, .2, 1.6)):
            seeds.append(hair.project(np.array([sx * x, y + .5, z]), skull))
    seeds.sort(key=lambda p: p[1] - .0 * p[2])
    for p in seeds:
        d = p - whorl; n = hair.grad(scalp, p); d -= n * d.dot(n); d /= np.linalg.norm(d) + 1e-6
        front = max(0, p[2] - 2) / 7
        side = 1 if p[0] > 0 else -1
        b = np.cross(n, d)
        d = d + b * rng.normal(0, .45) + np.array([side * .55 * front, -.25 * front, 0])
        sgn = side if (front > .35 and rng.random() < .85) else (1 if rng.random() < .5 else -1)
        hi = max(0., (p[1] - 0) / 11)
        L = rng.uniform(4.2, 6.2) * (1 - .25 * (p[1] < -3)); curl = -sgn * rng.uniform(2.6, 4.6)
        w = rng.uniform(.78, 1.15); t = rng.uniform(.5, .75)
        out.append(hair.make_lock(p, d, scalp, L, w, t, curl, rng.uniform(.35, .95), .15 + .35 * hi, rng))
        st.append(rng.integers(3, 6))
    return np.array(out), np.array(st, float)

@njit(fastmath=True, cache=True)
def pose(x, y, z, turn, nod, tilt):
    """世界 → 头部局部：沿颈部渐变的扭转、俯仰与侧倾。"""
    k = sstep(-19., -7., y)
    X = x; Y = y + 11.; Z = z + 2.5
    a = tilt * k; X, Y = X * math.cos(a) - Y * math.sin(a), X * math.sin(a) + Y * math.cos(a)
    a = nod * k; Y, Z = Y * math.cos(a) - Z * math.sin(a), Y * math.sin(a) + Z * math.cos(a)
    a = turn * k; X, Z = X * math.cos(a) - Z * math.sin(a), X * math.sin(a) + Z * math.cos(a)
    return X, Y - 11., Z - 2.5

@njit(fastmath=True, cache=True)
def chest(x, y, z):
    ax = abs(x)
    d = cap(x, y, z, 0, -13, -3.2, 0, -21, -3.6, 5.7, 6.6)
    d = smin(d, ell(x, y, z, 0, -27.5, -2.0, 15.5, 9.8, 8.2), 3.2)
    d = smin(d, ell(x, y, z, 0, -22.6, -1.4, 14.5, 5.6, 6.9), 2.6)
    d = smin(d, cap(ax, y, z, 2.5, -13.5, -5.0, 13.5, -20.5, -4.0, 2.6, 3.4), 3.0)     # 斜方肌
    d = smin(d, ell(ax, y, z, 16.2, -24.5, -2.6, 5.2, 6.0, 5.6), 2.2)                  # 三角肌
    d = smin(d, ell(ax, y, z, 6.6, -26.2, 3.0, 6.6, 4.9, 4.6), 1.5)                    # 胸大肌
    d = smax(d, -cap(x, y, z, 0, -22.0, 7.4, 0, -33, 9.0, .3, .9), 2.2)               # 胸骨沟
    cl = cap(ax, y, z, 1.7, -19.5, 3.9, 5.0, -19.35, 4.15, .55, .42)                     # 锁骨：S 形
    cl = min(cl, cap(ax, y, z, 5.0, -19.35, 4.15, 9.0, -18.9, 2.7, .42, .42))
    cl = min(cl, cap(ax, y, z, 9.0, -18.9, 2.7, 14.0, -19.0, -.9, .42, .6))
    d = smin(d, cl, 1.7)
    d = smax(d, -ell(ax, y, z, 6.0, -17.3, 2.6, 3.0, 1.3, 2.0), 1.6)                   # 锁骨上窝
    d = smax(d, -ell(x, y, z, 0, -18.3, 4.6, .8, .9, .9), 1.1)                        # 颈窝
    return d

@njit(fastmath=True, cache=True)
def socle(x, y, z, top):
    """车削圆座：混线脚。"""
    r = math.sqrt(x*x + (z + 1.8)**2); Y = y - top
    P = ((0., 3.6), (-1.0, 3.3), (-1.9, 2.8), (-3.4, 2.9), (-4.6, 4.0), (-5.2, 5.6), (-5.7, 6.5), (-6.6, 6.75), (-7.5, 6.4), (-7.8, 6.9), (-9.8, 7.1))
    R = P[0][1]
    for i in range(len(P) - 1):
        a = P[i]; b = P[i + 1]
        if Y <= a[0] and Y >= b[0]:
            t = (a[0] - Y) / (a[0] - b[0]); R = a[1] + (b[1] - a[1]) * (t * t * (3 - 2 * t))
    if Y < P[-1][0]: R = P[-1][1]
    return max((r - R) * .72, Y, P[-1][0] - Y)

BOT = -31.5
@njit(fastmath=True, cache=True)
def body(x, y, z):
    c = chest(x, y, z)
    # 胸像切口：前低后高的椭圆弧，背面掏空
    c = smax(c, ell(x, y, z, 0, -15.5, -2.0, 15.4, 17.6, 15.5), .6)
    c = smax(c, -ell(x, y, z, 0, -34, -13.5, 11.0, 15.0, 9.5), .8)
    c = smin(c, cap(x, y, z, 0, -24, -4.0, 0, BOT, -1.8, 4.2, 3.2), 1.5)
    return smin(c, socle(x, y, z, BOT), .25)

@njit(parallel=True, fastmath=True, cache=True)
def fill_head(vol, org, h, T):
    nz, ny, nx = vol.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x = org[0] + i*h; y = org[1] + j*h; z = org[2] + k*h
                d = head.face(T, x, y, z, 0.)
                vol[k, j, i] = smin(d, head.ear(x, y, z), .35)

@njit(parallel=True, fastmath=True, cache=True)
def haircap(vol, org, h, cut):
    nz, ny, nx = vol.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x = org[0] + i*h; y = org[1] + j*h; z = org[2] + k*h
                ax = abs(x)
                e = 7.0 - .012 * ax**3 if z > 2.2 else (-1.2 if z > -.6 else -7.2)
                d = scalp(x, y, z) - .35 - .15 * noise(x*.8, y*.8, z*.8)
                d = smax(d, (e - y) * .7, .8)
                if ax > 6 and z < 1.2 and z > -2.6 and y < 1.6: continue
                vol[k, j, i] = smin(vol[k, j, i], d, .5)

@njit(parallel=True, fastmath=True, cache=True)
def compose(vol, org, h, hv, ho, hh, turn, nod, tilt):
    nz, ny, nx = vol.shape; mz, my, mx = hv.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x = org[0] + i*h; y = org[1] + j*h; z = org[2] + k*h
                X, Y, Z = pose(x, y, z, turn, nod, tilt)
                b = body(x, y, z) if y < -9 else 9.
                nk = head.neck(X, Y, Z, 0.) if y < -1 else 9.
                nk = smax(nk, -17.5 - y, 2.0)
                # 头部体积外的点以到盒子的距离为界
                q = 0.
                for c, lo, n in ((X, ho[0], mx), (Y, ho[1], my), (Z, ho[2], mz)):
                    hi = lo + (n - 2) * hh; e = max(lo + hh - c, c - hi, 0.); q += e*e
                hd = samp(hv, ho, hh, X, Y, Z) + math.sqrt(q)
                d = smin(hd, nk, .9)
                vol[k, j, i] = smin(d, b, 2.0)

@njit(parallel=True, fastmath=True, cache=True)
def compose_generic(vol, org, h, hv, ho, hh, turn, nod, tilt, fem):
    """只含 头 + 颈 的姿态合成。"""
    nz, ny, nx = vol.shape; mz, my, mx = hv.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x = org[0] + i*h; y = org[1] + j*h; z = org[2] + k*h
                X, Y, Z = pose(x, y, z, turn, nod, tilt)
                nk = smax(head.neck(X, Y, Z, fem) if y < 2 else 9., -17.5 - y, 2.0)
                q = 0.
                for c, lo, n in ((X, ho[0], mx), (Y, ho[1], my), (Z, ho[2], mz)):
                    hi = lo + (n - 2) * hh; e = max(lo + hh - c, c - hi, 0.); q += e*e
                vol[k, j, i] = smin(samp(hv, ho, hh, X, Y, Z) + math.sqrt(q), nk, .9)

def laurel(rng):
    """月桂冠：一根细枝绕头，对生叶片向额前会聚，叶间露出发卷。"""
    L = []; S = []
    s = np.linspace(0, 1, hair.M)
    for side in (-1, 1):
        n = 12
        for i in range(n):
            t = i / (n - 1)                                # 0 = 脑后, 1 = 额前
            a = side * (math.pi * (1 - t) * .95 + .10 * t)
            y = 3.6 + 3.9 * t
            p = np.array([math.sin(a) * 9, y, math.cos(a) * 10 - .5]); p = hair.project(p, skull)
            fwd = np.array([-side * math.cos(a), .16, side * math.sin(a)])
            stem = hair.make_lock(p, fwd, skull, 3.0, .2, .2, 0, .0, 1.35, rng); stem[:, 9:] = .2
            L.append(stem); S.append(.01)
            for r in (-1, 1):
                if i == n - 1 and r < 0: continue
                d = fwd + np.array([0, .72 * r, 0]) + rng.normal(0, .09, 3)
                l = hair.make_lock(p, d, skull, rng.uniform(2.9, 3.5), .8, .17, -r * side * .45, rng.uniform(.35, .8), 1.25, rng)
                l[:, 9] = .74 * np.sin(np.pi * np.clip(s * .95 + .03, 0, 1)) ** .85 + .05
                l[:, 10] = .16
                L.append(l); S.append(1.)
    return np.array(L), np.array(S)

def build(h, verbose=True):
    t = time.time()
    hh = h
    ho = np.array([-11.5, -13., -13.5]); n = (np.array([23., 29.5, 27.]) / hh).astype(int)
    hv = np.zeros((n[2], n[1], n[0]), np.float32)
    fill_head(hv, ho, hh, head.face_table(0.)); haircap(hv, ho, hh, 0.)
    rng = np.random.default_rng(7)
    L, S = locks(rng)
    hair.splat(hv, ho, hh, L, S, .30, .10)
    W, S2 = laurel(rng); hair.splat(hv, ho, hh, W, S2, .12, .08)
    org = np.array([-19., -41.6, -19.4]); n = (np.array([38., 57.2, 38.4]) / h).astype(int)
    vol = np.zeros((n[2], n[1], n[0]), np.float32)
    compose(vol, org, h, hv, ho, hh, -.36, .06, .07)
    if verbose: print('apollo', vol.shape, len(L), time.time() - t)
    return vol, org

if __name__ == '__main__':
    vol, org = build(.15)
    sheet(vol, org, .15, sys.argv[1], (0, -13, 0), 125, angles=(0, 40, 200), fov=26)
    sheet(vol, org, .15, sys.argv[1].replace('.png', '2.png'), (0, 0, 0), 62, angles=(-20, 30, 85), fov=26)
