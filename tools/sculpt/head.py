"""古典理想头像（面部解剖）。原点在两眼连线高度、头部中轴，头高约 23cm。
大形：按解剖水平截面给出的控制点做薄板样条（柱坐标 rho(theta,y)），五官再用 SDF 精雕。"""
import numpy as np, math, sys, time
from numba import njit, prange
from sdf import *

SECT = {  # y: [(x, z), ...] 从正中到耳前
  8.6: [(0,7.7),(2.5,7.1),(4.6,5.3),(6.0,2.5),(6.7,0)],
  7.0: [(0,8.15),(2.5,7.7),(4.6,6.0),(6.2,3.0),(6.9,0)],
  5.0: [(0,8.75),(2.5,8.3),(4.6,6.7),(6.3,3.5),(7.1,0)],
  3.2: [(0,8.85),(2.0,8.65),(3.5,8.0),(5.0,6.5),(6.4,3.3),(7.2,0)],
  2.2: [(0,8.95),(1.0,8.95),(2.0,8.8),(3.2,8.4),(4.4,7.55),(5.4,6.0),(6.5,3.2),(7.25,0)],
  1.3: [(0,8.75),(0.8,8.5),(1.6,7.95),(2.6,8.0),(3.6,7.95),(4.6,7.2),(5.5,5.6),(6.5,3.0),(7.25,0)],
  0.1: [(0,8.45),(0.8,8.0),(1.5,7.35),(2.2,7.3),(3.1,7.4),(4.2,7.05),(5.2,5.8),(6.5,2.9),(7.2,0)],
  -1.2:[(0,8.6),(0.8,8.3),(1.6,7.8),(2.4,7.7),(3.3,7.75),(4.5,7.2),(5.6,5.65),(6.7,2.9),(7.15,0)],
  -2.4:[(0,8.9),(0.8,8.75),(1.6,8.35),(2.4,8.1),(3.5,7.95),(4.7,7.15),(5.8,5.35),(6.72,2.8),(7.1,0)],
  -3.5:[(0,9.1),(0.9,9.0),(1.7,8.6),(2.4,8.2),(3.4,7.8),(4.6,6.85),(5.7,4.9),(6.5,2.4),(6.95,0)],
  -4.5:[(0,9.25),(1.0,9.1),(2.0,8.6),(3.2,7.75),(4.4,6.55),(5.5,4.5),(6.2,2.2),(6.7,0)],
  -5.6:[(0,9.6),(1.0,9.4),(2.0,8.7),(3.1,7.6),(4.2,6.3),(5.3,4.15),(5.95,2.1),(6.4,0)],
  -6.6:[(0,9.55),(1.0,9.3),(2.0,8.45),(2.7,7.75),(3.6,6.95),(4.6,5.45),(5.4,3.4),(6.05,0)],
  -7.6:[(0,9.3),(1.0,9.05),(2.0,8.25),(3.0,7.3),(4.0,5.95),(4.9,3.7),(5.65,.2)],
  -8.5:[(0,8.95),(1.0,8.75),(2.0,8.0),(3.0,6.9),(3.9,5.4),(4.7,3.2),(5.35,.2)],
  -9.7:[(0,9.35),(1.0,9.0),(2.0,7.9),(2.9,6.4),(3.7,4.7),(4.45,2.6),(5.1,.2)],
  -10.9:[(0,9.0),(1.0,8.5),(2.0,7.2),(2.8,5.7),(3.5,4.0),(4.2,2.0)],
}
TH0, TH1, NT = -1.9, 1.9, 384
Y0, Y1, NY = -13.0, 10.0, 460

def face_table(fem):
    P, V = [], []
    for y, row in SECT.items():
        for x, z in row:
            if fem:                       # 女性：下颌收窄、眉弓柔和
                if y < -5: x = x * (1 - .010 * (-5 - y))
                if 1.5 < y < 3.5: z -= .15
                if y > 4: z += .1
            else:
                if y < -5: x = x * (1 + .022 * min(-5 - y, 4.5))
            th = math.atan2(x, z); r = math.hypot(x, z)
            for s in ((1, -1) if x > 0 else (1,)):
                P.append((s * th * 7.5, y)); V.append(r)
    P = np.array(P); V = np.array(V); n = len(P)
    phi = lambda r2: np.where(r2 > 1e-12, .5 * r2 * np.log(np.maximum(r2, 1e-12)), 0.)
    D2 = ((P[:, None] - P[None]) ** 2).sum(-1)
    A = np.zeros((n + 3, n + 3)); A[:n, :n] = phi(D2) + np.eye(n) * .25
    A[:n, n] = 1; A[:n, n+1:] = P; A[n:, :n] = A[:n, n:].T
    w = np.linalg.solve(A, np.r_[V, 0, 0, 0])
    T = np.linspace(TH0, TH1, NT) * 7.5; Y = np.linspace(Y0, Y1, NY)
    G = np.stack(np.meshgrid(T, Y), -1).reshape(-1, 2)
    out = np.empty(len(G))
    for i in range(0, len(G), 20000):
        g = G[i:i+20000]
        out[i:i+20000] = phi(((g[:, None] - P[None]) ** 2).sum(-1)) @ w[:n] + w[n] + g @ w[n+1:]
    return out.reshape(NY, NT).astype(np.float64)

@njit(inline='always', fastmath=True)
def tab(T, x, y, z):
    th = math.atan2(x, z)
    a = clamp((th - TH0) / (TH1 - TH0) * (NT - 1), 1.0, NT - 2.001); b = clamp((y - Y0) / (Y1 - Y0) * (NY - 1), 1.0, NY - 2.001)
    i = int(a); j = int(b); a -= i; b -= j
    v00 = T[j, i]; v10 = T[j, i+1]; v01 = T[j+1, i]; v11 = T[j+1, i+1]
    v = (v00 * (1-a) + v10 * a) * (1-b) + (v01 * (1-a) + v11 * a) * b
    gt = (v10 - v00) * (NT - 1) / (TH1 - TH0); gy = (v01 - v00) * (NY - 1) / (Y1 - Y0)
    r = math.sqrt(x*x + z*z)
    return (r - v) / math.sqrt(1 + (gt / max(v, 3.)) ** 2 + gy * gy)

@njit(fastmath=True, cache=True)
def skull_d(px, y, z):
    x = abs(px)
    d = ell(x, y, z, 0, 2.7, -0.9, 7.35, 8.6, 9.0)
    return smin(d, ell(x, y, z, 0, 3.7, 1.2, 6.5, 6.6, 7.2), 2.0)

@njit(fastmath=True, cache=True)
def base_head(T, px, y, z, fem):
    x = abs(px)
    f = tab(T, x, y, z)
    # 下颌底面：从下颌角斜到颏下
    pl = (-(y + 7.3) - (z - .3) * .47) / 1.105
    f = smax(f, pl, 1.5)
    f = smax(f, -(z + 1.2), 2.4)
    f = smax(f, y - 7.6, 2.5)
    d = smin(f, skull_d(px, y, z), 1.2)
    return smin(d, cap(x, y, z, 5.75, -1.5, -.6, 5.0, -6.0, .2, .75, .9), 1.6)

@njit(fastmath=True, cache=True)
def face(T, px, y, z, fem):
    x = abs(px)
    d = base_head(T, px, y, z, fem)
    if z < 3 or y > 5 or y < -12 or d > 3.5: return d
    # —— 鼻：楔形鼻梁 + 鼻头 + 鼻翼 ——
    n = cap(x, y, z, 0, 2.2, 8.3, 0, -2.3, 9.72, .62, .62)
    n = smin(n, cap(x, y, z, 0, .4, 7.9, 0, -2.7, 8.65, .95, 1.35), .9)
    n = smin(n, ell(x, y, z, 0, -3.1, 9.75, .88, .78, .95), .7)
    n = smin(n, ell(x, y, z, .92, -3.42, 9.0, .68, .72, 1.12), .85)
    n = smin(n, cap(x, y, z, 0, -3.6, 10.0, 0, -4.3, 9.1, .3, .46), .5)
    d = smin(d, n, .85)
    d = smax(d, -cap(x, y, z, 2.05, -2.9, 8.95, 1.95, -4.15, 9.0, .08, .1), .55)   # 鼻翼沟
    d = smax(d, -cap(x, y, z, .62, -4.5, 9.55, .70, -3.75, 9.3, .24, .14), .28)    # 鼻孔
    d = smax(d, -cap(x, y, z, 0, -4.7, 9.92, 0, -5.4, 10.12, .18, .26), .5)         # 人中
    # 眉弓脊线
    if y > 0:
        bx = clamp(x, .9, 5.6)
        by = 2.02 + .62 * math.sin((bx - .9) / 4.7 * 2.3) - .16 * max(0., bx - 3.6)
        e = (y - by) / (.42 if y < by else .85)
        d -= (.17 - .05 * fem) * math.exp(-e * e) * sstep(.3, 1.4, x) * (1 - sstep(4.6, 6.2, x))
    # —— 唇：在牙弓曲面上做截面位移 ——
    if y < -5 and y > -9:
        W = 2.2; u = min(x / W, 1.0); q = 1 - u * u
        c = -6.58 + .06 * math.cos(min(x, 1.3) * 3.4) - .13 * sstep(1.3, 2.3, x)
        dy = y - c
        yt = .80 * q ** .8 + .09 * math.exp(-((x - .52) / .34) ** 2) - .05 * math.exp(-(x / .24) ** 2) + .02
        yb = 1.04 * q ** .6 + .02
        H = 0.
        if dy >= 0:
            s = dy / yt
            if s < 1.6: H = .40 * q ** .55 * (1 - sstep(.38, 1.18, s)) * (1 + .18 * math.exp(-(x / .4) ** 2)) + .05 * q * math.exp(-((s - 1.02) / .12) ** 2)
        else:
            s = -dy / yb
            if s < 1.6: H = .50 * q ** .5 * (1 - sstep(.35, 1.22, s)) * (1 - .10 * math.exp(-(x / .3) ** 2))
        g = .10 + .03 * (1 - q)
        H -= (.40 * q ** .4 + .10) * math.exp(-(dy / g) ** 2) * (1 - sstep(2.05, 2.5, x))
        d -= H * (1 - sstep(.6, 1.6, abs(d)))
        d = smax(d, -ell(x, y, z, 2.45, -6.68, 8.45, .12, .16, .3), .5)
    # —— 眼 ——
    return eye(d, x, y, z, fem)

@njit(fastmath=True, cache=True)
def eye(d, x, y, z, fem):
    ex = 3.1; ey = 0.0; ez = 6.35; R = 1.5
    dx = x - ex; dy = y - ey; dz = z - ez
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    if r > 3.4 or dz < -.3: return d
    d = smax(d, -(r - R - .02), .25)
    t = clamp((dx - .02) / 1.6, -1.25, 1.25)
    q = max(0.0, 1 - t * t)
    tilt = 0.07 * t
    up = tilt + .66 * (q ** .6) * (1 - .10 * t)
    lo = tilt - .46 * (q ** .75) * (1 + .15 * t)
    ap = max(dy - up, lo - dy)
    if q <= 0: ap = max(ap, abs(dx) - 1.6)
    th = .25 if dy > tilt else .13
    lid = smax(r - (R + th), -ap, .10)
    w = ell(x, y, z, ex + .05, ey + .1, ez + .7, 2.15, 1.32, 1.6)
    lid = smax(lid, w, .5)
    d = smin(d, lid, .34 if dy > 0 else .55)
    cy = up + .46 + .05 * t                       # 上睑沟
    rr = r - R - th - .10
    g = math.sqrt((dy - cy) ** 2 + rr * rr) - .05
    d = smax(d, -max(g, abs(dx) - 1.55), .42)
    d = min(d, r - R)
    d = smin(d, ell(x, y, z, ex - 1.42, -.10, 7.12, .2, .15, .3), .15)
    return d

@njit(fastmath=True, cache=True)
def ear(px, y, z):
    x = abs(px)
    X = x - 6.95; Y = y + 1.4; Z = z + 1.0
    if X*X + Y*Y + Z*Z > 30: return 3.0
    a = .2; Z2 = Z * math.cos(a) + Y * math.sin(a); Y2 = -Z * math.sin(a) + Y * math.cos(a)
    b = .38; X3 = X * math.cos(b) + Z2 * math.sin(b); Z3 = -X * math.sin(b) + Z2 * math.cos(b)
    e = 1e9; pX = 0.; pY = 0.; pZ = 0.; n = 16
    for i in range(n):
        th = -0.35 + i * (4.3 / (n - 1))
        s = math.sin(th); c = math.cos(th)
        qz = c * 1.45; qy = s * (2.35 if s > 0 else 2.2) + .55; qx = .42 - .12 * c
        if i: e = min(e, cap(X3, Y2, Z3, pX, pY, pZ, qx, qy, qz, .25, .25))
        pX = qx; pY = qy; pZ = qz
    e = smin(e, ell(X3, Y2, Z3, -.05, .4, -.05, .3, 2.45, 1.45), .3)
    e = smin(e, cap(X3, Y2, Z3, .25, 1.6, .0, .38, .1, -.72, .2, .24), .3)
    e = smin(e, cap(X3, Y2, Z3, .38, .1, -.72, .3, -1.3, .1, .24, .22), .3)
    e = smin(e, ell(X3, Y2, Z3, .2, -2.2, .35, .34, .85, .68), .5)
    e = smin(e, ell(X3, Y2, Z3, .25, -.35, 1.2, .35, .55, .32), .35)
    return smax(e, -ell(X3, Y2, Z3, .5, -.35, .25, .5, .8, .6), .35)

@njit(fastmath=True, cache=True)
def neck(x, y, z, fem):
    """颈：斜方肌、胸锁乳突肌、喉结、锁骨窝。"""
    w = 1 - .10 * fem; ax = abs(x)
    d = cap(x, y, z, 0, -4, -2.6, 0, -17, -3.4, 5.3 * w, 5.6 * w)
    d = smin(d, cap(ax, y, z, 5.6 * w, -4.0, -2.2, 1.3, -17.5, 1.7, 1.15 * w, .85 * w), 1.3)
    d = smin(d, cap(x, y, z, 0, -9.0, 1.4, 0, -16, 1.0, 2.4 * w, 2.2 * w), 1.5)
    if fem < .5: d = smin(d, ell(x, y, z, 0, -12.6, 3.1, .75, 1.0, .75), 1.2)
    return d

@njit(parallel=True, fastmath=True, cache=True)
def fill(vol, org, h, fem, T):
    nz, ny, nx = vol.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x = org[0] + i * h; y = org[1] + j * h; z = org[2] + k * h
                d = face(T, x, y, z, fem)
                d = smin(d, ear(x, y, z), .35)
                vol[k, j, i] = smin(d, neck(x, y, z, fem), 1.3)

if __name__ == '__main__':
    fem = float(sys.argv[2]) if len(sys.argv) > 2 else 0.
    h = .1 if len(sys.argv) > 3 else .15
    org = np.array([-10., -17, -11]); n = (np.array([20., 29, 23]) / h).astype(int)
    vol = np.zeros((n[2], n[1], n[0]), np.float32)
    t = time.time(); fill(vol, org, h, fem, face_table(fem)); print('fill', time.time() - t)
    if len(sys.argv) > 3: sheet(vol, org, h, sys.argv[1], (0, -3, 3), 40, angles=(0, 35, 80), fov=24)
    else: sheet(vol, org, h, sys.argv[1], (0, -1, 0), 62, angles=(0, 40, 90))
    print(time.time() - t)
