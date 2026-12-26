"""《蒙纱贞女》：低首的女子，湿薄面纱由布料模拟覆于面容之上。"""
import numpy as np, math, sys, time, os
from numba import njit, prange
from sdf import *
import head, hair, cloth
from apollo import skull, scalp, socle, compose_generic, pose

TURN, NOD, TILT = -.22, -.24, -.09

BOT = -30.5
@njit(fastmath=True, cache=True)
def torso(x, y, z):
    ax = abs(x)
    d = cap(x, y, z, 0, -13, -3.4, 0, -21, -3.8, 4.7, 5.8)
    d = smin(d, ell(x, y, z, 0, -27.5, -2.6, 13.0, 9.0, 7.2), 3.0)
    d = smin(d, ell(x, y, z, 0, -22.5, -2.2, 12.0, 4.8, 5.6), 2.4)
    d = smin(d, cap(ax, y, z, 2.0, -14.0, -5.0, 12.0, -20.8, -4.0, 2.0, 3.0), 2.8)
    d = smin(d, ell(ax, y, z, 13.8, -25.0, -3.0, 4.2, 5.6, 4.8), 2.0)
    d = smin(d, ell(ax, y, z, 6.2, -29.5, 3.2, 5.0, 5.0, 4.6), 1.6)
    d = smin(d, cap(ax, y, z, 1.4, -19.6, 2.7, 11.5, -19.8, -1.4, .55, .6), 1.5)
    return d

@njit(parallel=True, fastmath=True, cache=True)
def fill_head(vol, org, h, T):
    nz, ny, nx = vol.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x = org[0] + i*h; y = org[1] + j*h; z = org[2] + k*h
                ax = abs(x)
                d = smin(head.face(T, x, y, z, 1.), head.ear(x, y, z), .35)
                # 中分波浪发 + 低髻
                e = 6.6 - .085 * ax**2 if z > 1.2 else -4.5
                s = skull(x, y, z) - .1 - .75 * sstep(0., 5.5, y - e) - .2 * sstep(0., 1.2, ax) * sstep(0., 3., y - e)
                th = math.atan2(ax, y - 1.0); s -= .17 * sstep(0., 3., y - e) * math.sin(th * 13 + .9 * math.sin(z * .7)) * sstep(.3, 1.6, ax)
                s = smax(s, (e - y) * .72, .5)
                b = ell(x, y, z, 0, -1.0, -10.6, 3.6, 3.4, 3.0) - .18 * math.sin(3 * math.atan2(y + 1, x) + 2.2 * math.hypot(x, y + 1))
                vol[k, j, i] = smin(smin(d, s, .3), b, .5)

@njit(parallel=True, fastmath=True, cache=True)
def add_torso(vol, org, h):
    nz, ny, nx = vol.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x = org[0] + i*h; y = org[1] + j*h; z = org[2] + k*h
                if y < -9: vol[k, j, i] = smin(vol[k, j, i], torso(x, y, z), 2.0)

@njit(parallel=True, fastmath=True, cache=True)
def finish(vol, soft, org, h, dist, side, out, th):
    nz, ny, nx = vol.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x = org[0] + i*h; y = org[1] + j*h; z = org[2] + k*h
                q = dist[k, j, i]
                if q < max(th, h * .9) * 1.02: c = (q if cloth.air(out, side, k, j, i, 1.) else -q) - th
                else: c = (q if out[k, j, i] or vol[k, j, i] < 0 else -q) - th
                d = vol[k, j, i] + .02
                if y > -16:
                    X, Y, Z = pose(x, y, z, TURN, NOD, TILT)
                    # 脸前：布褶退让，由贴面薄纱接管
                    r = math.sqrt((X / 5.4) ** 2 + ((Y + 3.4) / 8.6) ** 2)
                    m = (1 - sstep(.62, 1.18, r)) * sstep(1.5, 5., Z)
                    u = X / (1 + .035 * (9 - Y)); wv = noise(X * .22, Y * .16, 4.) * 1.1
                    n1 = 1 - math.sqrt(noise(u * .62 + wv + .05 * Y, Y * .07, 1.7) ** 2 + .002); n2 = 1 - math.sqrt(noise(u * 1.25 - wv + 9., Y * .10, 5.3) ** 2 + .003)
                    fold = .15 * n1 ** 7 + .07 * n2 ** 6
                    e = soft[k, j, i] - .10 - fold * sstep(-1., 3., Z) * (1 - .55 * math.exp(-(X / 1.1) ** 2 - ((Y + 2) / 3.) ** 2))
                    e += 3 * sstep(-10.5, -14., y)
                    d = smin(d, e, .06)
                    d = smin(c, d, .10 + .7 * sstep(1.5, 5., Z))
                else: d = smin(c, d, .10)
                d = smax(d, ell(x, min(y, -15.0), z, 0, -15.0, -2.5, 16.4, 17.2, 15.6), .5)
                if y < -20:
                    d = smin(d, cap(x, y, z, 0, -24, -3.0, 0, BOT, -1.8, 4.2, 3.2), 1.5)
                    d = smin(d, socle(x, y, z, BOT), .25)
                vol[k, j, i] = d

@njit(parallel=True, fastmath=True, cache=True)
def recede(vol, org, h):
    """碰撞体：脸部前缘后退，布垂在脸后，避免鼻尖把纱撑成帐篷。"""
    nz, ny, nx = vol.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x = org[0] + i*h; y = org[1] + j*h; z = org[2] + k*h
                if y < -18: continue
                X, Y, Z = pose(x, y, z, TURN, NOD, TILT)
                lim = 6.6 + 2.6 * sstep(3., 8., Y)
                q = Z + .06 * X * X * sstep(8., 3., Y) - lim
                vol[k, j, i] = smax(vol[k, j, i], q + 6 * sstep(-13., -18., y) * -1., 1.6)

def simulate(cache):
    if os.path.exists(cache): return np.load(cache)
    h = .2; vol, org = base(h); recede(vol, org, h)
    n = 141; L = 124.
    u = np.linspace(-.5, .5, n) * L; U, Z = np.meshgrid(u, u, indexing='ij')
    # 面部区域平整，两侧预先打褶（弧长守恒的波纹）
    A = 1.5; lam = 5.2; g = 1 / 1.42
    s = np.abs(u); f = np.clip((s - 9) / 3, 0, 1)
    ds = np.gradient(s) * np.sign(u); xs = np.zeros(n); c = n // 2
    for i in range(c + 1, n): xs[i] = xs[i-1] + (L/(n-1)) * (1 - f[i] * (1 - g))
    xs[:c] = -xs[:c:-1]
    X = np.repeat(xs[:, None], n, 1); rip = (A * f * np.sin(2*np.pi*s/lam))[:, None]
    rng = np.random.default_rng(3)
    # 前后沿 z 方向预先弯折下垂：脸前平整，余量落到两侧
    t = np.linspace(-.5, .5, n) * L; R = 5.; z0, z1 = -11., 7.5
    def prof(s):
        c = (z0 + z1) / 2; half = (z1 - z0) / 2; q = abs(s); sg = 1 if s >= 0 else -1
        if q < half: return c + s, 0.
        q -= half
        if q < R * math.pi / 2: return c + sg * (half + R * math.sin(q / R)), -R * (1 - math.cos(q / R))
        return c + sg * (half + R), -R - (q - R * math.pi / 2)
    P = np.array([prof(q) for q in t])
    side = np.clip((np.abs(X) - 9) / 9, 0, 1)
    x = np.stack([X, 14.0 + rip + P[None, :, 1] + rng.normal(0, .04, X.shape), P[None, :, 0] + X * 0], -1)
    t = time.time()
    x = cloth.drape(np.ascontiguousarray(x), L, [
        (800, dict(wind=(0, 0, -50), iters=5, suck=(400, 100, -13))),
        (600, dict(wind=(6, 0, -60), iters=6, vmax=90, suck=(3200, 700, -13))),
    ], vol, org, h, bend=1.6, thick=.12, mu=.2)
    print('cloth', x.shape, time.time() - t)
    np.save(cache, x); return x

def base(h):
    hh = h; ho = np.array([-11.5, -13., -15.5]); n = (np.array([23., 27.5, 28.]) / hh).astype(int)
    hv = np.zeros((n[2], n[1], n[0]), np.float32); fill_head(hv, ho, hh, head.face_table(1.))
    org = np.array([-19., -40.6, -19.4]); n = (np.array([38., 56.2, 38.4]) / h).astype(int)
    vol = np.zeros((n[2], n[1], n[0]), np.float32)
    compose_generic(vol, org, h, hv, ho, hh, TURN, NOD, TILT, 1.)
    add_torso(vol, org, h)
    return vol, org

def build(h, cache='tools/sculpt/.cache_veil.npy'):
    x = simulate(cache); t = time.time()
    vol, org = base(h)
    y = x.copy()
    while 124. / (y.shape[0] - 1) > (.13 if h < .12 else .25): y = cloth.refine(y)
    cloth.smooth(y, .5, 4 if h < .12 else 1)
    dist = np.full(vol.shape, 1.0, np.float32); side = np.zeros(vol.shape + (3,), np.int8); cloth.shell(dist, side, org, h, y, .55)
    th = .145
    solid = (dist < max(th, h * .9)) | (vol < 0)
    out = cloth.flood(solid)
    finish(vol, blur(vol, .24 / h), org, h, dist, side, out, th)
    print('veiled', vol.shape, time.time() - t); return vol, org

if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[2] == 'base':
        vol, org = base(.15)
    else: vol, org = build(.15)
    sheet(vol, org, .15, sys.argv[1], (0, -13, 0), 125, angles=(0, 40, 200), fov=26)
    sheet(vol, org, .15, sys.argv[1].replace('.png', '2.png'), (0, -1, 0), 62, angles=(-20, 30, 85), fov=26)
