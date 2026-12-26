"""《胜利女神》：无首、振翼、迎风立于船首。衣褶由布料在强风中模拟，羽毛逐根建模。"""
import numpy as np, math, sys, time, os
from numba import njit, prange
from sdf import *
import hair, cloth

@njit(fastmath=True, cache=True)
def body(x, y, z):
    # 躯干微扭、胸向前挺
    a = .16 * sstep(20., 36., y); X = x * math.cos(a) - z * math.sin(a); Z = x * math.sin(a) + z * math.cos(a) - .9 * sstep(26., 36., y); ax = abs(X)
    d = ell(X, y, Z, 0, 22.3, -.2, 4.5, 3.9, 3.3)
    d = smin(d, ell(ax, y, Z, 1.9, 21.6, -2.0, 2.3, 2.7, 2.2), 1.2)
    d = smin(d, ell(X, y, Z, 0, 26.8, .1, 3.35, 4.2, 2.45), 2.0)
    d = smin(d, ell(X, y, Z, 0, 32.4, -.1, 4.1, 5.0, 2.85), 2.0)
    d = smin(d, ell(ax, y, Z, 1.95, 32.9, 2.35, 1.75, 1.8, 1.65), .8)
    d = smin(d, cap(ax, y, Z, 1.2, 37.4, -.5, 4.5, 36.7, -.4, 1.35, 1.45), 1.2)
    d = smin(d, cap(X, y, Z, 0, 36.8, -.5, .35, 40.6, .2, 1.7, 1.5), 1.2)
    # 断臂
    d = smin(d, cap(X, y, Z, 4.9, 36.4, -.4, 7.4, 34.0, .6, 1.42, 1.25), .8); d = smin(d, cap(X, y, Z, -4.9, 36.4, -.4, -6.3, 32.8, -1.2, 1.42, 1.25), .8)
    # 腿：右腿前跨，左腿拖后
    l = cap(x, y, z, -2.2, 21.3, .2, -2.7, 12.6, 3.5, 2.75, 1.75); l = smin(l, cap(x, y, z, -2.7, 12.4, 3.4, -2.5, 3.0, 1.9, 1.72, .9), .8); l = smin(l, ell(x, y, z, -2.6, 9.3, 2.0, 1.45, 3.0, 1.5), .8)
    l = smin(l, cap(x, y, z, -2.5, 1.9, 1.6, -2.8, .8, 5.0, .95, .62), .8)
    r = cap(x, y, z, 2.2, 21.3, -.3, 2.9, 12.2, -1.0, 2.7, 1.7); r = smin(r, cap(x, y, z, 2.9, 12.0, -1.1, 3.5, 3.0, -6.2, 1.68, .88), .8); r = smin(r, ell(x, y, z, 3.1, 9.0, -3.2, 1.4, 2.9, 1.5), .8)
    r = smin(r, cap(x, y, z, 3.5, 2.0, -6.0, 3.9, .7, -3.0, .9, .6), .8)
    d = smin(d, min(l, r), 1.3)
    # 残断面
    n = .35 * noise(x * 1.3, y * 1.3, z * 1.3) + .15 * noise(x * 3.1, y * 3.1, z * 3.1)
    d = smax(d, (y - 39.9 + .25 * X) + n, .12); d = smax(d, (X * .72 - y * .69 + 18.6) * 1. + n if X > 5 else -9., .12); d = smax(d, (-X * .45 - y * .89 + 26.6) + n if X < -5 else -9., .12)
    return d

@njit(fastmath=True, cache=True)
def web(x, y, z):
    """两腿之间衣料下的隐形支撑，使裙幅成形而不裹成裤腿。"""
    t = clamp((20. - y) / 19., 0., 1.); zc = 1.1 + 1.4 * t - 5.2 * t * t; hw = 2.6 + 1.0 * t
    return smax(math.sqrt((x / hw) ** 2 + ((z - zc) / 2.1) ** 2) * 1.9 - 1.9, max(y - 20.5, -1.4 - y), 1.) - .1 * noise(x, y * .3, z)

@njit(fastmath=True, cache=True)
def prow(x, y, z):
    """船首台座：两段圆弧合成尖艏，侧板三道护舷，前出撞角。"""
    ax = abs(x); fl = .10 * (y + 8.)
    s = math.hypot(ax + 22.6, z + 9.5) - 29.2 if z > -9.5 else ax - 6.6
    s -= fl; q = s
    for yy, r in ((-1.7, .50), (-3.9, .40), (-6.0, .40)):
        q = smin(q, math.hypot(s, y - yy) - r, .22)
    d = smax(q, -15.0 - z, .4); d = smax(d, y + .06 * noise(x * .8, 0., z * .8), .3)
    d = smin(d, cap(x, y, z, 0, -3.9, 6.8, 0, -4.6, 10.4, 1.15, .7), .8); d = smin(d, cap(x, y, z, 0, -7.6, 7.2, 0, .4, 9.4, .55, .5), .5)
    b = max(max(ax - 8.2, abs(z + 2.4) - 13.4) - .3, max(y + 7.7, -9.2 - y)); return smin(smax(d, -9.2 - y, .1), b, .15)

@njit(parallel=True, fastmath=True, cache=True)
def fill(vol, org, h, what):
    nz, ny, nx = vol.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x = org[0] + i*h; y = org[1] + j*h; z = org[2] + k*h
                d = body(x, y, z)
                w = web(x, y, z)
                if what: d = smin(min(d, prow(x, y, z)), w + .38, .3)
                else: d = min(smin(d, w, 1.2), y + .15)
                vol[k, j, i] = d

nrm = lambda v: np.asarray(v, float) / np.linalg.norm(v)
def wings(rng):
    L = []; S = []
    for sd in (-1, 1):
        m = np.array([sd, 1, 1.]); lift = 0 if sd > 0 else 1.2
        B = np.array([[1.6, 34.6, -2.4], [3.6, 39.6, -5.2], [6.0, 44.4 + lift, -7.2], [8.8, 47.2 + lift, -10.0], [11.2, 48.4 + lift, -13.0]])
        def bone(s):
            t = s * 4; i = min(int(t), 3); f = t - i; P = lambda q: B[min(max(q, 0), 4)]
            return .5 * (2*P(i) + (P(i+1)-P(i-1))*f + (2*P(i-1)-5*P(i)+4*P(i+1)-P(i+2))*f*f + (3*P(i)-P(i-1)-3*P(i+1)+P(i+2))*f**3)
        dn = nrm([.34, -.80, -.62]); tp = nrm([.46, .34, -.82])
        N0 = nrm(np.cross(nrm([.42, .52, -.75]), dn)); N0 = N0 if N0[0] > 0 else -N0
        def feather(s, ln, w, off, droop, tilt=0., rootback=0.):
            f = s ** 1.35; d = nrm(dn * (1 - f) + tp * f); n = nrm(N0 - d * N0.dot(d)); p = bone(s) - d * rootback + n * off; out = np.zeros((hair.M, 11)); q = p.copy(); dd = d.copy(); jit = rng.normal(0, .02, 3)
            for i in range(hair.M):
                u = i / (hair.M - 1); b = np.cross(n, dd); W = w * (.55 + .45 * min(1, u * 4)) * (1 - max(0, (u - .72) / .28) ** 2.2 * .86)
                b2 = nrm(b + n * tilt); out[i] = np.r_[q * m, b2 * m, np.cross(dd, b2) * m, W, .24 + .10 * (1 - u)]
                dd = nrm(dd + n * droop / hair.M + jit / hair.M + tp * .10 / hair.M); n = nrm(n - dd * n.dot(dd)); q = q + dd * ln / (hair.M - 1)
            L.append(out); S.append(1.)
        for i in range(25):                                      # 飞羽
            s = i / 24; feather(.06 + .94 * s, 9.0 + 5.2 * s ** .8 - 1.5 * max(0, s - .85) / .15, .82 + .1 * s, -.25 + .012 * i, -.30, .20)
        for r, (n, ln, w, off) in enumerate(((24, .60, .80, .30), (25, .40, .74, .62), (26, .25, .66, .92))):   # 三层覆羽
            for i in range(n): s = (i + .5 * (r % 2)) / (n - .5); feather(.03 + .95 * s, (9.0 + 4.6 * s ** .8) * ln * rng.uniform(.95, 1.05), w, off, -.22, .22, .3)
        for i in range(60):                                      # 小覆羽
            s = rng.uniform(0, .97); feather(s, rng.uniform(1.6, 2.4), .55, rng.uniform(.95, 1.25), -.2, .15, rng.uniform(-.8, .9))
        for a, b, r1, r2 in ((0, .25, 1.35, 1.25), (.25, .5, 1.25, 1.0), (.5, .75, 1.0, .7), (.75, 1., .7, .35)):
            p, q = bone(a), bone(b); out = np.zeros((hair.M, 11)); d = nrm(q - p); n = nrm(N0 - d * N0.dot(d))
            for i in range(hair.M): u = i / (hair.M - 1); out[i] = np.r_[(p * (1-u) + q * u) * m, np.cross(n, d) * m, n * m, r1 + (r2-r1) * u, (r1 + (r2-r1) * u) * .9]
            L.append(out); S.append(.01)
    return np.array(L), np.array(S)

def simulate(cache):
    if os.path.exists(cache): return [np.load(cache.replace('.npy', f'_{i}.npy')) if i else np.load(cache) for i in range(2)]
    h = .2; org = np.array([-20., -3., -27.]); n = (np.array([40., 46., 42.]) / h).astype(int); vol = np.zeros((n[2], n[1], n[0]), np.float32); fill(vol, org, h, 0)
    G = lambda p: np.array([samp(vol, org, h, *p)]); outs = []; t0 = time.time(); rng = np.random.default_rng(5)
    def surf(y, a, off):                                          # 身体在高度 y、方位 a 处的外表面
        r = 12.
        while r > .3 and samp(vol, org, h, math.sin(a) * r, y, math.cos(a) * r + .3) > off: r -= .04
        return np.array([math.sin(a) * r, y, math.cos(a) * r + .3])
    # 长衣：腰下，围身 310°，密褶
    nu, nv = 261, 129; W = 62.; H = nv - 1; rest = W / (nu - 1); arc = math.radians(155); x = np.zeros((nu, nv, 3)); w = np.ones((nu, nv))
    for i in range(nu):
        s = i / (nu - 1) * 2 - 1; a = s * arc; b = surf(29.6, a, .22); rd = np.array([math.sin(a), 0, math.cos(a)]); ph = i * rest * 2 * math.pi / 2.9
        for j in range(nv):
            v = j * rest; f = min(v / 26., 1.); rr = f * 6.5; rip = (.42 + .6 * f) * math.sin(ph + .4 * math.sin(i * .11))
            x[i, j] = b + rd * (rr + max(rip, -.1)) + np.array([0, -v * .965, 0])
    x = np.ascontiguousarray(x + rng.normal(0, .02, x.shape)); w[:, :2] = 0
    v = np.zeros_like(x); cloth.step(x, v, w, rest, vol, org, h, 420, dt=1/240, g=(0, -150, 0), wind=(-14, 6, -120), drag=1.4, bend=1.2, thick=.12, mu=.15, iters=6, vmax=60, suck=(0, 0, 0.))
    cloth.step(x, v, w, rest, vol, org, h, 420, dt=1/240, g=(0, -120, 0), wind=(-10, 8, -150), drag=1.6, bend=1.2, thick=.12, mu=.2, iters=7, vmax=40, damp=.985, suck=(420, 60, 21.)); outs.append(x)
    print('skirt', time.time() - t0)
    # 上衣：胸前薄衣，腰带上蓬出
    nu, nv = 181, 61; rest = 30. / (nu - 1); x = np.zeros((nu, nv, 3)); w = np.ones((nu, nv)); top = 37.2
    for i in range(nu):
        s = i / (nu - 1) * 2 - 1; a = s * math.radians(150); neck = top - 2.9 * math.exp(-(s / .22) ** 2) - 3.4 * sst(.33, .62, abs(s)); p0 = surf(neck, a, .16); p1 = surf(29.4, a, .24)
        for j in range(nv): u = j / (nv - 1); y = neck + (29.4 - neck) * u; q = surf(y, a, .3 + .10 * math.sin(i * rest * 2 * math.pi / 1.15)); x[i, j] = q
        w[i, 0] = w[i, -1] = 0
    x = np.ascontiguousarray(x); v = np.zeros_like(x); cloth.step(x, v, w, rest, vol, org, h, 260, dt=1/240, g=(0, -160, 0), wind=(-8, 0, -50), drag=1.5, bend=.8, thick=.10, mu=.15, iters=6, vmax=40, damp=.985, suck=(500, 500, 0.)); outs.append(x)
    print('top', time.time() - t0)
    for i, o in enumerate(outs): np.save(cache.replace('.npy', f'_{i}.npy') if i else cache, o)
    return outs

def sst(a, b, x): t = min(max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t)

@njit(parallel=True, fastmath=True, cache=True)
def merge(vol, dist, wv, org, h, th):
    nz, ny, nx = vol.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x = org[0] + i*h; y = org[1] + j*h; z = org[2] + k*h
                d = smin(vol[k, j, i], dist[k, j, i] - th, .22)
                X = x * .987 - z * .16; b = math.hypot(0., y - 29.5) - .28                       # 腰带
                c = max(abs(vol[k, j, i] - .30) - .20, abs(y - 29.5) - .34); d = smin(d, c, .12)
                d = smin(d, wv[k, j, i], .35)
                vol[k, j, i] = min(d, prow(x, y, z))

def build(h, cache='tools/sculpt/.cache_nike.npy'):
    t = time.time(); cl = simulate(cache); org = np.array([-19., -9.6, -28.5]); n = (np.array([38., 66., 42.]) / h).astype(int)
    vol = np.zeros((n[2], n[1], n[0]), np.float32); fill(vol, org, h, 1); wv = np.full(vol.shape, 2., np.float32); L, S = wings(np.random.default_rng(2)); hair.splat(wv, org, h, L, S, .13, .06)
    dist = np.full(vol.shape, 1.2, np.float32); side = np.zeros(vol.shape + (3,), np.int8)
    for x in cl:
        y = cloth.refine(x); cloth.smooth(y, .5, 1); cloth.shell(dist, side, org, h, y, .5)
    merge(vol, dist, wv, org, h, .14); print('nike', vol.shape, time.time() - t); return vol, org

if __name__ == '__main__':
    h = .17; vol, org = build(h); sheet(vol, org, h, sys.argv[1], (0, 20, -6), 142, angles=(20, 65, 130), fov=26); sheet(vol, org, h, sys.argv[1].replace('.png', '2.png'), (0, 22, 0), 90, angles=(-35, 15, 180), fov=26)
