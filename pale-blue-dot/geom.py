"""1990-02-13 23:11:55 UTC 의 배치: 지구의 자세, 해·달·행성·보이저의 자리. 자리는 JPL Horizons, 지구의 자세는 세차·장동·항성시 식(Meeus 21·22장)."""
import pathlib, re, numpy as np
D = pathlib.Path(__file__).parent / 'data'
C, AU, RE, RP, RM = 299792.458, 149597870.7, 6378.137, 6356.752, 1737.4   # km, km/s
JD_EMIT = 2447935.5 + (23*3600 + 11*60 + 55.174) / 86400          # 1990-02-13 (UTC. UT1 과의 차 0.4초 이하는 무시: 경도 0.002도)
PLANETS = ('mercury', 'venus', 'mars', 'jupiter', 'saturn', 'uranus', 'neptune')

def vec(name):
    row = re.search(r'\$\$SOE\n(.*)\n\$\$EOE', (D / f'hz_{name}.txt').read_text(), re.S).group(1).split(',')
    v = [float(x) for x in row[2:8]]; return np.array(v[:3]), np.array(v[3:])

def observer(name='observer'):
    t = (D / f'hz_{name}.txt').read_text()
    head = [h.strip() for h in re.search(r'\n\s*(Date__\(UT\).*)\n', t).group(1).split(',')]
    return dict(zip(head, [v.strip() for v in re.search(r'\$\$SOE\n(.*)\n\$\$EOE', t, re.S).group(1).split(',')]))

def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

def earth_matrix(jd):
    """ICRF 벡터를 지구에 붙은 좌표(x: 적도의 경도 0도, z: 북극)로 돌린다."""
    T = (jd + 57.2 / 86400 - 2451545) / 36525; s = np.radians(1 / 3600)         # 세차·장동은 역학시
    P = rz(-(2306.2181*T + 1.09468*T*T) * s) @ ry((2004.3109*T - .42665*T*T) * s) @ rz(-(2306.2181*T + .30188*T*T) * s)
    om, L, l = np.radians([125.04452 - 1934.136261*T, 280.4665 + 36000.7698*T, 218.3165 + 481267.8813*T])
    dpsi = (-17.20*np.sin(om) - 1.32*np.sin(2*L) - .23*np.sin(2*l) + .21*np.sin(2*om)) * s
    deps = (9.20*np.cos(om) + .57*np.cos(2*L) + .10*np.cos(2*l) - .09*np.cos(2*om)) * s
    eps = np.radians(23.4392911 - .0130042*T)
    N = rx(-(eps + deps)) @ rz(-dpsi) @ rx(eps)
    d = jd - 2451545; gast = np.radians((280.46061837 + 360.98564736629*d + .000387933*(d/36525)**2) % 360) + dpsi*np.cos(eps)
    return rz(gast) @ N @ P

def geodetic(v):
    """지구 중심에서 v 로 뻗은 선이 타원체를 뚫는 곳의 측지 위도와 동경(도)"""
    return np.degrees(np.arctan2(v[2] / RP**2, np.hypot(v[0], v[1]) / RE**2)), np.degrees(np.arctan2(v[1], v[0])) % 360

EARTH, EV = vec('earth'); VGR = vec('voyager')[0]
LINE = VGR - EARTH; DIST = np.linalg.norm(LINE); U = LINE / DIST          # 물러나는 길: 빛이 떠난 때의 지구에서 빛을 받은 때의 보이저로
M = earth_matrix(JD_EMIT)                                                  # 그 순간의 지구. 카메라가 빛과 함께 물러나므로 끝까지 이 모습이다
def unit(v): return v / np.linalg.norm(v)
def seen(name, d):
    """지구에서 d km 물러난 카메라에 그때 도착하는 빛이 떠난 자리(지구 중심 기준, ICRF, km)"""
    p, v = vec(name) if name not in _c else _c[name]; _c[name] = (p, v); q = p - EARTH
    for _ in range(3): q = p + v * (d - np.linalg.norm(q - U*d)) / C - EARTH
    return q
_c = {}
_s, _sv = vec('sun'); SUN = _s - EARTH; SUN_D = np.linalg.norm(SUN)
SUNDIR = unit(unit(SUN) + EV / C)                                          # 지구에서 본 해의 방향(광행차까지)
# 카메라: 늘 지구 한가운데를 보고, 화면 위쪽은 지구의 북쪽
FWD = -U; NORTH = M.T @ np.array([0, 0, 1.]); RIGHT = unit(np.cross(FWD, NORTH)); UP = np.cross(RIGHT, FWD); CAM = np.array([RIGHT, UP, FWD])

def elevation(lat, lon, direction):
    """그곳에서 본 방향(ICRF)의 고도(도)"""
    a, o = np.radians([lat, lon]); return np.degrees(np.arcsin(np.array([np.cos(a)*np.cos(o), np.cos(a)*np.sin(o), np.sin(a)]) @ (M @ direction)))
if __name__ == '__main__':
    print('거리 km %.0f  빛 %.2f s = %.5f h' % (DIST, DIST/C, DIST/C/3600)); print('한가운데', geodetic(M@U), 'Horizons', {k: v for k, v in observer().items() if k})
    print('해 바로 밑', geodetic(M@SUNDIR)); print('위상각', np.degrees(np.arccos(SUNDIR@U)))
    m = seen('moon', DIST); print('달 거리', np.linalg.norm(m), '각거리(초)', np.degrees(np.arccos(unit(m-LINE)@FWD))*3600, 'Moon obs', observer('observer_moon'))
    print('화면에서 달의 방향', CAM@(m)); print('서울 해 고도', elevation(37.57, 126.98, SUNDIR), '보이저 고도', elevation(37.57, 126.98, U))
    for d in np.geomspace(1.6e4, DIST, 14):
        o = []
        for n in ('sun', 'moon') + PLANETS:
            c = CAM @ (seen(n, d) - U*d); 
            if c[2] > 0: o.append(f'{n} {c[0]/c[2]*1484:.0f},{c[1]/c[2]*1484:.0f}')
        print('%.3g' % d, o)
