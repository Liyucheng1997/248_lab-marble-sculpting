"""XPBD 布料模拟（多分辨率 + 体积碰撞）与 布面 → 实体体积 的转换。"""
import numpy as np, math
from numba import njit, prange
from sdf import *

@njit(parallel=True, fastmath=True, cache=True)
def solve_axis(p, di, dj, rest, alpha, w, phase, span):
    """沿 (di,dj) 方向的距离约束，按 span 分色以便并行。"""
    n, m = p.shape[0], p.shape[1]
    j0 = max(0, -dj); j1 = m - max(0, dj)
    if di > 0:
        rows = [r for r in range(n - di) if (r // di) % 2 == phase]
        rows = np.array(rows)
        for q in prange(len(rows)):
            i = rows[q]
            for j in range(j0, j1): link(p, i, j, i + di, j + dj, rest, alpha, w)
    else:
        for i in prange(n):
            for ph in range(2):
                for j in range(j0, j1):
                    if (j // dj) % 2 == ph: link(p, i, j, i, j + dj, rest, alpha, w)

@njit(inline='always', fastmath=True)
def link(p, i, j, a, b, rest, alpha, w):
    w1 = w[i, j]; w2 = w[a, b]
    if w1 + w2 == 0: return
    dx = p[a, b, 0] - p[i, j, 0]; dy = p[a, b, 1] - p[i, j, 1]; dz = p[a, b, 2] - p[i, j, 2]
    l = math.sqrt(dx*dx + dy*dy + dz*dz) + 1e-9
    if l > rest:                       # 7% 以内几乎自由伸长：湿纱
        q = min(l, rest * 1.07)
        c = ((l - q) + .02 * (q - rest)) / l / (w1 + w2 + alpha)
    else: c = .5 * (l - rest) / l / (w1 + w2 + alpha)
    p[i, j, 0] += w1*c*dx; p[i, j, 1] += w1*c*dy; p[i, j, 2] += w1*c*dz
    p[a, b, 0] -= w2*c*dx; p[a, b, 1] -= w2*c*dy; p[a, b, 2] -= w2*c*dz

@njit(parallel=True, fastmath=True, cache=True)
def integrate(x, v, p, w, dt, g, wind, drag, seed):
    n, m = x.shape[0], x.shape[1]
    for i in prange(n):
        for j in range(m):
            a = x[min(i+1, n-1), j] - x[max(i-1, 0), j]; b = x[i, min(j+1, m-1)] - x[i, max(j-1, 0)]
            nx = a[1]*b[2] - a[2]*b[1]; ny = a[2]*b[0] - a[0]*b[2]; nz = a[0]*b[1] - a[1]*b[0]
            l = math.sqrt(nx*nx + ny*ny + nz*nz) + 1e-9; nx /= l; ny /= l; nz /= l
            gust = 1 + .5 * noise(x[i, j, 0]*.12 + seed, x[i, j, 1]*.12, x[i, j, 2]*.12 + seed)
            rx = wind[0]*gust - v[i, j, 0]*drag; ry = wind[1]*gust - v[i, j, 1]*drag; rz = wind[2]*gust - v[i, j, 2]*drag
            f = nx*rx + ny*ry + nz*rz
            v[i, j, 0] += dt * (g[0] + f*nx); v[i, j, 1] += dt * (g[1] + f*ny); v[i, j, 2] += dt * (g[2] + f*nz)
            s = 1. if w[i, j] > 0 else 0.
            for c in range(3): p[i, j, c] = x[i, j, c] + dt * v[i, j, c] * s

@njit(parallel=True, fastmath=True, cache=True)
def collide(x, p, v, w, vol, org, h, thick, mu, dt, damp, vmax, suck):
    n, m = x.shape[0], x.shape[1]; e = h
    hi = org + h * np.array([vol.shape[2]-2., vol.shape[1]-2., vol.shape[0]-2.])
    for i in prange(n):
        for j in range(m):
            if w[i, j] == 0: continue
            a, b, c = p[i, j]
            if a > org[0]+h and b > org[1]+h and c > org[2]+h and a < hi[0] and b < hi[1] and c < hi[2]:
                d = samp(vol, org, h, a, b, c) - thick
                if d > 0 and d < 4 and suck[0] > 0:
                    ky = sstep(suck[2] - 4, suck[2] + 4, b); f = (suck[1] + (suck[0] - suck[1]) * ky) * (1 - d / 4) * min(1., d / .15) * dt * dt
                    gx = samp(vol, org, h, a+2*e, b, c) - samp(vol, org, h, a-2*e, b, c)
                    gy = samp(vol, org, h, a, b+2*e, c) - samp(vol, org, h, a, b-2*e, c)
                    gz = samp(vol, org, h, a, b, c+2*e) - samp(vol, org, h, a, b, c-2*e)
                    l = math.sqrt(gx*gx + gy*gy + gz*gz) + 1e-9
                    p[i, j, 0] -= gx/l*f; p[i, j, 1] -= gy/l*f; p[i, j, 2] -= gz/l*f
                if d < 0:
                    gx = samp(vol, org, h, a+e, b, c) - samp(vol, org, h, a-e, b, c)
                    gy = samp(vol, org, h, a, b+e, c) - samp(vol, org, h, a, b-e, c)
                    gz = samp(vol, org, h, a, b, c+e) - samp(vol, org, h, a, b, c-e)
                    l = math.sqrt(gx*gx + gy*gy + gz*gz) + 1e-9; gx /= l; gy /= l; gz /= l
                    d = max(d, -1.2)
                    p[i, j, 0] -= gx*d; p[i, j, 1] -= gy*d; p[i, j, 2] -= gz*d
                    tx = p[i, j, 0]-x[i, j, 0]; ty = p[i, j, 1]-x[i, j, 1]; tz = p[i, j, 2]-x[i, j, 2]
                    q = tx*gx + ty*gy + tz*gz; tx -= q*gx; ty -= q*gy; tz -= q*gz
                    tl = math.sqrt(tx*tx + ty*ty + tz*tz) + 1e-9; m2 = mu + 1.4 * max(0., gy) ** 2; k = min(1., m2 * (-d) / tl + .02 + .5 * max(0., gy - .75))
                    p[i, j, 0] -= tx*k; p[i, j, 1] -= ty*k; p[i, j, 2] -= tz*k
            s = 0.
            for q in range(3): v[i, j, q] = (p[i, j, q] - x[i, j, q]) / dt * damp; s += v[i, j, q]**2
            s = math.sqrt(s)
            if s > vmax:
                for q in range(3): v[i, j, q] *= vmax / s
            for q in range(3): x[i, j, q] = p[i, j, q]

def step(x, v, w, rest, vol, org, h, steps, dt=1/240, g=(0, -981*.25, 0), wind=(0, 0, 0), drag=2., bend=.6, thick=.12, mu=.35, damp=.992, iters=3, seed=0., vmax=160., suck=(0., 0., -14.)):
    suck = np.array(suck, float)
    p = x.copy(); g = np.array(g, float); wind = np.array(wind, float); r2 = rest * math.sqrt(2)
    for s in range(steps):
        integrate(x, v, p, w, dt, g, wind, drag, seed)
        for _ in range(iters):
            for ph in (0, 1): solve_axis(p, 1, 0, rest, 0., w, ph, 1)
            solve_axis(p, 0, 1, rest, 0., w, 0, 1)
            for ph in (0, 1): solve_axis(p, 1, 1, r2, .8, w, ph, 1); solve_axis(p, 1, -1, r2, .8, w, ph, 1)
            if bend > 0:
                for ph in (0, 1): solve_axis(p, 2, 0, 2*rest, bend, w, ph, 2)
                solve_axis(p, 0, 2, 2*rest, bend, w, 0, 2)
        collide(x, p, v, w, vol, org, h, thick, mu, dt, damp, vmax, suck)

def refine(x):
    """网格加密一倍（Catmull-Rom 插值）。"""
    def up(a):
        n = a.shape[0]; o = np.zeros((2*n - 1,) + a.shape[1:]); o[::2] = a
        q = np.concatenate([2*a[:1] - a[1:2], a, 2*a[-1:] - a[-2:-1]])
        o[1::2] = (-q[:-3] + 9*q[1:-2] + 9*q[2:-1] - q[3:]) / 16
        return o
    x = up(x); return np.ascontiguousarray(up(x.transpose(1, 0, 2)).transpose(1, 0, 2))

@njit(fastmath=True, cache=True)
def smooth(x, k, it):
    n, m = x.shape[0], x.shape[1]
    for _ in range(it):
        y = x.copy()
        for i in range(1, n-1):
            for j in range(1, m-1):
                for c in range(3): x[i, j, c] = y[i, j, c]*(1-k) + k*.25*(y[i-1, j, c] + y[i+1, j, c] + y[i, j-1, c] + y[i, j+1, c])

@njit(inline='always', fastmath=True)
def tri2(p, a, b, c):
    abx=b[0]-a[0]; aby=b[1]-a[1]; abz=b[2]-a[2]; acx=c[0]-a[0]; acy=c[1]-a[1]; acz=c[2]-a[2]
    apx=p[0]-a[0]; apy=p[1]-a[1]; apz=p[2]-a[2]
    d1=abx*apx+aby*apy+abz*apz; d2=acx*apx+acy*apy+acz*apz
    if d1<=0 and d2<=0: return apx*apx+apy*apy+apz*apz
    d3=d1-(abx*abx+aby*aby+abz*abz); d4=d2-(abx*acx+aby*acy+abz*acz)
    if d3>=0 and d4<=d3: return (p[0]-b[0])**2+(p[1]-b[1])**2+(p[2]-b[2])**2
    d5=d1-(abx*acx+aby*acy+abz*acz); d6=d2-(acx*acx+acy*acy+acz*acz)
    if d6>=0 and d5<=d6: return (p[0]-c[0])**2+(p[1]-c[1])**2+(p[2]-c[2])**2
    vc=d1*d4-d3*d2
    if vc<=0 and d1>=0 and d3<=0:
        t=d1/(d1-d3+1e-12); return (apx-t*abx)**2+(apy-t*aby)**2+(apz-t*abz)**2
    vb=d5*d2-d1*d6
    if vb<=0 and d2>=0 and d6<=0:
        t=d2/(d2-d6+1e-12); return (apx-t*acx)**2+(apy-t*acy)**2+(apz-t*acz)**2
    va=d3*d6-d5*d4
    if va<=0 and d4-d3>=0 and d5-d6>=0:
        t=(d4-d3)/((d4-d3)+(d5-d6)+1e-12)
        return (p[0]-b[0]-t*(c[0]-b[0]))**2+(p[1]-b[1]-t*(c[1]-b[1]))**2+(p[2]-b[2]-t*(c[2]-b[2]))**2
    s=1/(va+vb+vc+1e-20); v=vb*s; w=vc*s
    return (apx-v*abx-w*acx)**2+(apy-v*aby-w*acy)**2+(apz-v*abz-w*acz)**2

@njit(parallel=True, fastmath=True, cache=True)
def shell(dist, side, org, h, x, band):
    """dist <- min(dist, 到布面的无符号距离)，按 z 分片并行。"""
    nz, ny, nx = dist.shape; n, m = x.shape[0], x.shape[1]; S = 48
    for sl in prange(S):
        z0 = sl * nz // S; z1 = (sl + 1) * nz // S
        zlo = org[2] + z0*h - band; zhi = org[2] + z1*h + band
        p = np.zeros(3)
        for i in range(n - 1):
            for j in range(m - 1):
                if (x[i,j,2] < zlo and x[i+1,j+1,2] < zlo) or (x[i,j,2] > zhi and x[i+1,j+1,2] > zhi): continue
                q = (x[i, j], x[i+1, j], x[i, j+1], x[i+1, j+1])
                ux=q[3][0]-q[0][0]; uy=q[3][1]-q[0][1]; uz=q[3][2]-q[0][2]; wx=q[2][0]-q[1][0]; wy=q[2][1]-q[1][1]; wz=q[2][2]-q[1][2]
                mx=uy*wz-uz*wy; my=uz*wx-ux*wz; mz=ux*wy-uy*wx
                ml=100/(math.sqrt(mx*mx+my*my+mz*mz)+1e-12)
                ox=.25*(q[0][0]+q[1][0]+q[2][0]+q[3][0]); oy=.25*(q[0][1]+q[1][1]+q[2][1]+q[3][1]); oz=.25*(q[0][2]+q[1][2]+q[2][2]+q[3][2])
                a0=1e9;a1=1e9;a2=1e9;b0=-1e9;b1=-1e9;b2=-1e9
                for t in q:
                    a0=min(a0,t[0]);a1=min(a1,t[1]);a2=min(a2,t[2]);b0=max(b0,t[0]);b1=max(b1,t[1]);b2=max(b2,t[2])
                for k in range(max(z0, int((a2-band-org[2])/h)), min(z1, int((b2+band-org[2])/h)+2)):
                    p[2] = org[2] + k*h
                    for r in range(max(0, int((a1-band-org[1])/h)), min(ny, int((b1+band-org[1])/h)+2)):
                        p[1] = org[1] + r*h
                        for s in range(max(0, int((a0-band-org[0])/h)), min(nx, int((b0+band-org[0])/h)+2)):
                            p[0] = org[0] + s*h
                            d = math.sqrt(min(tri2(p, q[0], q[1], q[2]), tri2(p, q[3], q[2], q[1])))
                            if d < dist[k, r, s]:
                                dist[k, r, s] = d
                                sg = ml if (p[0]-ox)*mx + (p[1]-oy)*my + (p[2]-oz)*mz > 0 else -ml
                                side[k, r, s, 0] = int(sg*mx); side[k, r, s, 1] = int(sg*my); side[k, r, s, 2] = int(sg*mz)

@njit(fastmath=True, cache=True)
def flood(solid):
    """从体积边界漫水；返回外部掩码（1 = 与外界连通的空气）。"""
    nz, ny, nx = solid.shape; out = np.zeros(solid.shape, np.uint8)
    st = np.empty(nz*ny*nx, np.int64); sp = 0
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                if (k == 0 or i == 0 or k == nz-1 or j == ny-1 or i == nx-1) and not solid[k, j, i]:
                    out[k, j, i] = 1; st[sp] = (k*ny + j)*nx + i; sp += 1
    while sp:
        sp -= 1; q = st[sp]; i = q % nx; q //= nx; j = q % ny; k = q // ny
        for a, b, c in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
            K = k+a; J = j+b; I = i+c
            if K<0 or J<0 or I<0 or K>=nz or J>=ny or I>=nx: continue
            if out[K,J,I] or solid[K,J,I]: continue
            out[K,J,I] = 1; st[sp] = (K*ny + J)*nx + I; sp += 1
    return out

def drape(x, L, stages, vol, org, h, **kw):
    """多分辨率落布。stages: [(加密次数前的步数, 覆盖参数dict)]"""
    n = x.shape[0]; rest = L / (n - 1); v = np.zeros_like(x); w = np.ones(x.shape[:2])
    for i, (steps, over) in enumerate(stages):
        if i and over.pop('refine', True):
            x = refine(x); v = np.zeros_like(x); w = np.ones(x.shape[:2]); rest /= 2
        a = dict(kw); a.update(over); step(x, v, w, rest, vol, org, h, steps, **a)
    return x

@njit(inline='always', fastmath=True)
def air(out, side, k, j, i, s):
    """沿远离布面的方向 1~2.5 体素内是否通向外部空气。"""
    nz, ny, nx = out.shape
    for q in (1., 1.7, 2.5):
        I = int(round(i + s*q*side[k, j, i, 0]/100)); J = int(round(j + s*q*side[k, j, i, 1]/100)); K = int(round(k + s*q*side[k, j, i, 2]/100))
        if I >= 0 and J >= 0 and K >= 0 and I < nx and J < ny and K < nz and out[K, J, I]: return True
    return False
