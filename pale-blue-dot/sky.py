"""지구의 공기에서 한 번 흩어진 햇빛(단일 산란). 레일리 + 먼지 + 오존. 지구는 공 하나로 두고 길이는 km."""
import numpy as np
R, TOP = 6371., 100.
BR = np.array([5.802, 13.558, 33.1]) * 1e-3; BM = 4e-3; BO = np.array([.65, 1.881, .085]) * 1e-3     # 1/km, 빨강 680·초록 550·파랑 440 nm (Bruneton·Neyret 2008, Hillaire 2020)
HR, HM, G = 8., 1.2, .76
def dens(h): return np.exp(-h / HR), np.exp(-h / HM), np.clip(1 - np.abs(h - 25) / 15, 0, 1)
def ext(h): r, m, o = dens(h); return r[..., None] * BR + m[..., None] * BM * 1.1 + o[..., None] * BO
MU = np.sign(np.linspace(-1, 1, 401)) * np.linspace(-1, 1, 401) ** 2; HH = np.linspace(0, 1, 64) ** 2 * TOP
def _sun():
    r = (R + HH)[:, None]; mu = MU[None]; b2 = r*r*(1 - mu*mu); t1 = -r*mu + np.sqrt(np.maximum((R + TOP)**2 - b2, 0)); N = 200
    od = 0.
    for i in range(N): t = t1 * ((i + .5) / N)**2; w = t1 * (2*i + 1) / N**2; od = od + ext(np.maximum(np.sqrt(r*r + t*t + 2*r*t*mu) - R, 0)) * w[..., None]
    b = np.sqrt(b2); clear = np.where(mu >= 0, 1, np.clip((b - R) / (.00465 * np.maximum(-r*mu, 1)) * .5 + .5, 0, 1))      # 해의 지름만큼 지평선에서 서서히 가려진다
    return (np.exp(-od) * clear[..., None]).astype('f4')
SUN = _sun()
def sun(h, mu):
    x = np.sqrt(np.clip(h, 0, TOP) / TOP) * 63; y = (np.sign(mu) * np.sqrt(np.abs(np.clip(mu, -1, 1))) + 1) * 200
    i = np.minimum(x.astype(int), 62); j = np.minimum(y.astype(int), 399); a = (x - i)[..., None]; b = (y - j)[..., None]
    return (SUN[i, j]*(1-b) + SUN[i, j+1]*b)*(1-a) + (SUN[i+1, j]*(1-b) + SUN[i+1, j+1]*b)*a
def scatter(p, u, L, s, N=48):
    """p 에서 u 쪽으로 L km 가는 동안 눈으로 흩어져 들어오는 빛(해의 빛 = 1)과 그 길의 투과율"""
    nu = u @ s; pr = 3/(16*np.pi)*(1 + nu*nu); pm = (1 - G*G)/(4*np.pi)/(1 + G*G - 2*G*nu)**1.5; T = np.ones(p.shape[:-1] + (3,)); S = np.zeros_like(T)
    for i in range(N):
        dt = L / N; q = p + u * (dt * (i + .5))[..., None]; r = np.linalg.norm(q, axis=-1); h = np.maximum(r - R, 0); d = dens(h)
        e = np.exp(-ext(h) * dt[..., None]); src = (d[0]*pr)[..., None]*BR + (d[1]*pm)[..., None]*BM
        S += T * np.sqrt(e) * src * sun(h, (q @ s) / r) * dt[..., None]; T *= e
    return S, T
GM = np.sign(np.linspace(-1, 1, 129)) * np.linspace(-1, 1, 129) ** 2
def _ground():
    """해의 높이마다 땅에 닿는 빛: 바로 오는 빛 + 하늘에서 오는 빛(반구 적분)"""
    z = (np.arange(12) + .5) / 12; a = (np.arange(16) + .5) / 16 * 2 * np.pi; out = []
    Z, A = np.meshgrid(z, a, indexing='ij'); st = np.sqrt(1 - Z*Z); u = np.stack([st*np.cos(A), st*np.sin(A), Z], -1); p = np.zeros_like(u); p[..., 2] = R + .001
    L = -R*Z + np.sqrt((R + TOP)**2 - R*R*(1 - Z*Z))
    for m in GM:
        S, _ = scatter(p, u, L, np.array([np.sqrt(1 - m*m), 0, m]), 24); out.append((S * Z[..., None]).mean((0, 1)) * 2*np.pi + max(m, 0) * sun(np.array(0.), np.array(m)))
    return np.array(out)
GROUND = _ground()
def ground(mu): 
    y = (np.sign(mu) * np.sqrt(np.abs(np.clip(mu, -1, 1))) + 1) * 64; j = np.minimum(y.astype(int), 127); b = (y - j)[..., None]; return GROUND[j]*(1-b) + GROUND[j+1]*b
def polar(d, s, nb=160, na=128):
    """지구 중심에서 d km(축 위)에 있는 카메라의 빛 길을 빗나간 거리 b 와 화면의 각 psi 로 나눈 표. s 는 (오른쪽, 위, 카메라 쪽) 좌표의 해 방향.
    땅에 닿는 길 b = R sin(x), 스쳐 가는 길 b = R + TOP y^2"""
    psi = np.arange(na) / na * 2 * np.pi; x = np.linspace(0, 1, nb); P = np.array([0, 0, d]); r = []
    for hit in (1, 0):
        b = (R * np.sin(x * np.pi/2) if hit else R + TOP * x**2 * .99999)[:, None]; sa = b / d; ca = np.sqrt(1 - sa*sa)
        u = np.stack([sa*np.cos(psi), sa*np.sin(psi), -ca*np.ones(na)], -1); tm = d*ca; half = np.sqrt(np.maximum((R+TOP)**2 - b*b, 0)); t0 = tm - half
        t1 = tm - np.sqrt(np.maximum(R*R - b*b, 0)) if hit else tm + half
        S, T = scatter(P + u * t0[..., None], u, (t1 - t0) * np.ones(na), s, 48 if hit else 64); r.append(np.concatenate([S * np.pi, T], -1).astype('f4'))
    return r
