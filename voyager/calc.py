"""보이저 1호와 태양의 계산. 태양계 안은 JPL Horizons, 은하는 매끈한 중력 모형 MWPotential2014(Bovy 2015, galpy).
usage: calc.py  (주요 값을 적는다)   calc.py 많이  (조건을 바꾼 5000번에서 가장 가까운 거리의 분포와, 헤일로를 1.5배 무겁게 한 경우)"""
import datetime, pathlib, sys, warnings
import numpy as np
from functools import lru_cache
from scipy.interpolate import CubicHermiteSpline
warnings.filterwarnings('ignore')
from galpy.orbit import Orbit
from galpy.potential import MWPotential2014 as POT
from galpy.util import conversion
import astropy.units as u
from astropy.coordinates import SkyCoord
D = pathlib.Path(__file__).parent / 'data'
GM, AU, LD, LY = 1.32712440018e11, 1.495978707e8, 299792.458 * 86400, 3261.56    # km³/s², km, 1광일(km), 1kpc 의 광년
R0, V0, PEC, Z0 = 8.178, 232.8, np.array([11.1, 12.24, 7.25]), .0208              # 은하 중심까지 kpc, 은하가 도는 속도 km/s, 거기에 더한 태양의 속도(중심 쪽, 도는 쪽, 북쪽), 은하면 위 kpc
GYR = conversion.time_in_Gyr(V0, R0)

def jd(y, m, d): return datetime.date(y, m, d).toordinal() + 1721424.5
def date(j): return str(datetime.datetime.fromordinal(int(j - 1721424.5)) + datetime.timedelta(days=(j - 1721424.5) % 1))[:16]
TODAY = jd(2026, 12, 25)
@lru_cache
def load(name):
    rows = (D / f'hz_{name}.txt').read_text().split('$$SOE\n')[1].split('$$EOE')[0].strip().split('\n')
    a = np.array([[float(q) for i, q in enumerate(l.split(',')[:8]) if i != 1] for l in rows]); return a[:, 0], a[:, 1:4], a[:, 4:7]
@lru_cache
def track(name): t, x, v = load(name); return CubicHermiteSpline(t, x, v * 86400)
def voyager_at(j): f = track('voyager'); return f(j), f(j, 1) / 86400

def speed():
    """날짜, 거리(km), 보이저의 속도, 그 자리의 탈출 속도(km/s). 하루 간격"""
    t, x, v = load('voyager'); r = np.linalg.norm(x, axis=1); return t, r, np.linalg.norm(v, axis=1), np.sqrt(2 * GM / r)
def hyperbola(x, v):
    r = np.linalg.norm(x); h = np.cross(x, v); e = np.cross(v, h) / GM - x / r; E = np.linalg.norm(e); eh = e / E
    return np.sqrt(v @ v - 2 * GM / r), (-eh + np.sqrt(E * E - 1) * np.cross(h / np.linalg.norm(h), eh)) / E
def asymptote(x, v):
    """끝까지 남는 속도(km/s)와 향하는 곳의 적경, 적위(도). 태양과의 이체 문제"""
    s, d = hyperbola(x, v); return s, np.degrees(np.arctan2(d[1], d[0])) % 360, np.degrees(np.arcsin(d[2]))
def light_day():
    """태양과 지구에서 잰 거리가 1광일을 넘는 날(들)"""
    from scipy.optimize import brentq
    t = load('voyager')[0]; V, E = track('voyager'), track('earth'); out = []
    for f in (lambda j: np.linalg.norm(V(j)) - LD, lambda j: np.linalg.norm(V(j) - E(j)) - LD):
        y = np.array([f(j) for j in t[-900:]]); out.append([brentq(f, t[-900:][i], t[-900:][i + 1], xtol=1e-6) for i in np.where(np.diff(np.sign(y)))[0]])
    return out

# ---------- 은하 ----------
def drift():
    """태양에 대한 보이저의 속도(은하 중심 쪽, 은하가 도는 쪽, 북쪽) km/s"""
    s, d = hyperbola(*voyager_at(TODAY)); g = SkyCoord(x=d[0], y=d[1], z=d[2], representation_type='cartesian', frame='icrs').galactic
    l, b = g.spherical.lon.rad, g.spherical.lat.rad; return s * np.array([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])
def pair(n=50001, method='dop853_c', r0=R0, v0=V0, pec=PEC, T=5., pot=POT):
    """태양과 보이저의 은하 궤도 50억 년"""
    t = np.linspace(0, T / conversion.time_in_Gyr(v0, r0), n)
    o = Orbit(np.array([[1, -a / v0, 1 + b / v0, Z0 / r0, c / v0, 0.] for a, b, c in (pec, pec + drift())]), ro=r0, vo=v0); o.integrate(t, pot, method=method, progressbar=False); return o, t
def xyz(o, t):
    """은하 중심을 원점으로 한 자리(광년). 북쪽에서 내려다본 방향: 은하는 시계 방향으로 돌고, 태양은 처음에 +x 쪽에 있다"""
    k = LY if o._roSet else R0 * LY; f = dict(use_physical=o._roSet); return np.stack([o.x(t, **f), -o.y(t, **f), o.z(t, **f)], 1) * k
def distance(o, t): p = xyz(o, t); return np.linalg.norm(p[0] - p[1], axis=0)
def nearest(t, d):
    """처음 멀어졌다 돌아온 뒤로 가장 가까운 때와 그 거리"""
    i = 1 + np.argmax((d[1:-1] > d[:-2]) & (d[1:-1] > d[2:])); i += d[i:].argmin(); return t[i], d[i]
def nearest3(t, p):
    """nearest 와 같되 자리의 차이를 표본 사이에서 직선으로 이어 더 촘촘히 잰다"""
    q = p[0] - p[1]; d = np.linalg.norm(q, axis=0); a, b = q[:, :-1], np.diff(q); s = np.clip(-(a * b).sum(0) / (b * b).sum(0), 0, 1); m = np.linalg.norm(a + s * b, axis=0)
    i = 1 + np.argmax((d[1:-1] > d[:-2]) & (d[1:-1] > d[2:])); i += m[i:].argmin(); return t[i] + s[i] * (t[1] - t[0]), m[i]
@lru_cache
def base(): o, t = pair(); p = xyz(o, t); return np.linspace(0, 5, len(t)), np.linalg.norm(p[0] - p[1], axis=0), p
def vary(n, seed=1):
    g = np.random.default_rng(seed)
    for _ in range(n): r0, v0 = g.normal(R0, .03), g.normal(V0, 5); yield dict(r0=r0, v0=v0, pec=PEC + g.normal(0, [1, 2, .5]))
def runs(n=100, seed=1):
    """태양의 위치와 속도를 관측 오차만큼 바꾼 n 번. 시각(십억 년), 거리(n×2001, 광년), 가장 가까운 때와 거리"""
    f = D / f'runs{n}.npz'
    if not f.exists():
        T, d, m = np.linspace(0, 5, 20001), [], []
        for k in vary(n, seed): p = xyz(*pair(20001, **k)); d.append(np.linalg.norm(p[0] - p[1], axis=0)[::10].astype('f4')); m.append(nearest3(T, p))
        np.savez(f, D=np.array(d) if n <= 100 else 0, near=np.array(m))
    z = np.load(f); return np.linspace(0, 5, 2001), z['D'], z['near']

if __name__ == '__main__':
    if len(sys.argv) > 1:
        m = runs(5000, 2)[2][:, 1]; print('5000번: 가장 작은 값 %.1f 광년, 중앙값 %.0f, 100광년 안 %.2f%%, 10광년 안 %.2f%%' % (m.min(), np.median(m), (m < 100).mean() * 100, (m < 10).mean() * 100))
        h = [POT[0], POT[1], 1.5 * POT[2]]; o, t = pair(pot=h); p = xyz(o, t); T = np.linspace(0, 5, len(t)); print('헤일로 1.5배:', nearest3(T, p), '가장 먼 거리', np.linalg.norm(p[0] - p[1], axis=0).max())
    else:
        t, d, p = base(); print('은하 중심 쪽, 도는 쪽, 북쪽 km/s', drift().round(2)); print('가장 가까운 때(십억 년), 거리(광년)', nearest3(t, p), '가장 먼 거리', d.max(), '5억 년까지의 극소', [(round(t[i], 4), round(d[i])) for i in range(1, 5000) if d[i] < d[i-1] and d[i] < d[i+1]])
        n = runs()[2]; i = n[:, 1].argmin(); print('100번: 중앙값', np.median(n[:, 1]), '가장 작은 값', n[i], '가장 큰 값', n[:, 1].max(), '그 시각', n[:, 0].min(), n[:, 0].max())
        r = np.hypot(p[:, 0], p[:, 1]); print('은하 중심에서', r.min(1), r.max(1))
