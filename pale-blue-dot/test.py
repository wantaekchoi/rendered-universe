"""숫자를 바깥 자료와 대조한다. 검사마다 일부러 틀린 값을 넣어 실패하는지도 본다. usage: test.py"""
import json, numpy as np
np.seterr(invalid='ignore')
import geom as g, maps, film, sky
O, OM = g.observer(), g.observer('observer_moon'); SELF = json.load(open(g.D / 'pbs/results/geometry.json'))['primary']['055590.004']
def near(a, b, tol): assert abs(a - b) <= tol, f'{a} != {b} (±{tol})'
def fails(fn, *a, **k):
    try: fn(*a, **k)
    except AssertionError: return
    raise SystemExit(f'틀린 값에서도 통과함: {fn.__name__} {str(a)[:60]} {str(k)[:60]}')

def light(seconds):
    near(seconds / 60, float(O['1-way_down_LT']), .001); near(seconds / 3600, SELF['light_time_h'], 1e-5)
def centre(jd):
    m = g.earth_matrix(jd); la, lo = g.geodetic(m @ g.U); near(la, float(O['ObsSub-LAT']), .01); near(lo, float(O['ObsSub-LON']), .01); near(la, 11.31, .01); near(lo, 116.09, .01)
    la, lo = g.geodetic(m @ g.SUNDIR); near(la, float(O['SunSub-LAT']), .01); near(lo, float(O['SunSub-LON']), .01)
def phase(s): near(np.degrees(np.arccos(s @ g.U)), float(O['S-T-O']), .005)
def size(ifov):
    """지구의 지름과 햇빛 비친 너비(화소). 너비는 Horizons 의 밝은 부분 비율과 견준다"""
    p = 2 * g.RE / g.DIST / ifov; near(p, np.radians(float(O['Ang-diam']) / 3600) / ifov, .001); near(p, SELF['angular_diameter_pixels'], .005); lit = p * (1 + np.cos(np.radians(float(O['S-T-O'])))) / 2; near(lit / p, float(O['Illu%']) / 100, .001); return p, lit
def moon(v):
    c = g.CAM @ (v - g.LINE); sep = np.degrees(np.hypot(c[0], c[1]) / c[2]) * 3600; a, b = [np.radians([float(q['R.A.___(ICRF)']), float(q['DEC____(ICRF)'])]) for q in (O, OM)]
    near(sep, np.degrees(np.hypot((a[0] - b[0]) * np.cos(a[1]), a[1] - b[1])) * 3600, .02); return sep
def coast(field, sea):
    """호주 둘레에서 위성 지도를 지표 지도 위로 밀어 보며 해안선이 가장 잘 겹치는 자리를 찾는다. 0.15도 안이어야 한다"""
    best = max((np.corrcoef(field.ravel(), 1 - sea[np.ix_(((90 - (la + a)) * 15).astype(int), ((lo + b + 180) * 15).astype(int))].ravel())[0, 1], a, b) for a in np.arange(-15, 16, 1) / 15 * 1.5 for b in np.arange(-15, 16, 1) / 15 * 1.5)
    assert best[0] > .7 and abs(best[1]) < .15 and abs(best[2]) < .15, best; return best
def capes(sea):
    """알려진 곳: 바다와 땅(북위, 동경)"""
    for la, lo, want in ((-10, 146, 1), (-23.7, 133.9, 0), (-33, 130, 1), (-41, 150, 1), (-42, 146.6, 0), (37, 127.8, 0), (37.5, 131.6, 1), (36, 139.6, 0), (24, 121, 0), (24.5, 119.3, 1), (-4, 143, 0), (15, 145, 1), (22, 78, 0)):
        v = sea[int((90 - la) * 15), int(((lo + 180) % 360) * 15)]; assert (v > .5) == bool(want), (la, lo, float(v))
def project(cam):
    """서울·시드니·도쿄가 화면에 놓일 자리를 따로 계산하고, 그리는 쪽이 그 자리에서 같은 위경도를 읽는지"""
    d, f = 3 * g.RE, 1484.; e2 = 1 - (g.RP / g.RE)**2
    for la, lo in ((37.57, 126.98), (-33.87, 151.21), (35.68, 139.77)):
        a, o = np.radians([la, lo]); N_ = g.RE / np.sqrt(1 - e2 * np.sin(a)**2); p = g.M.T @ np.array([N_*np.cos(a)*np.cos(o), N_*np.cos(a)*np.sin(o), N_*(1 - e2)*np.sin(a)]); c = cam @ (p - g.U * d)
        _, _, hit, n = film.place(np.array([c[0]/c[2]*f], 'f4'), np.array([c[1]/c[2]*f], 'f4'), f, d); assert hit[0]; q = np.degrees([v[0] for v in film.latlon(n)]); near(q[0], la, .02); near(q[1], lo, .02); assert g.elevation(la, lo, g.SUNDIR) > 5 and g.elevation(la, lo, g.U) > 20
def east(img):
    """북쪽이 위일 때 해가 뜬 동쪽은 화면 오른쪽"""
    w = img.sum(-1); h = w.shape[1] // 2; assert w[:, h:].sum() > 10 * w[:, :h].sum()
def dot(img):
    y, x = film.SPOT['004']; w = img[440:460, 279:299] - np.median(img[440:460, 279:299]); w = np.where(w > 3, w, 0); i, j = np.mgrid[440:460, 279:299]; near((w*i).sum()/w.sum(), y, .3); near((w*j).sum()/w.sum(), x, .3)
def flux(total):
    """멀리서 본 지구 전체의 밝기(기하 반사율 × 위상 함수)를 보이저 사진에서 잰 값과 견준다: 초록 0.071±0.022, 파랑 0.076±0.022(pale-blue-selfie 5절)"""
    p = total / np.pi; near(p[1], .071, .022); near(p[2], .076, .022); return p

light(g.DIST / g.C); fails(light, g.DIST / g.C + 1); fails(light, g.vec('voyager')[0][0] / g.C)
centre(g.JD_EMIT); fails(centre, g.JD_EMIT + 1/1440); fails(centre, g.JD_EMIT + 1); phase(g.SUNDIR); fails(phase, -g.SUNDIR)
p, lit = size(film.IFOV); fails(size, film.IFOV * 1.2); fails(size, film.IFOV * 2)
sep = moon(g.seen('moon', g.DIST)); fails(moon, g.seen('moon', g.DIST) * 1.01)
Z = np.load(g.D / 'maps.npz'); sea = Z['sea'].astype(float); capes(sea); fails(capes, sea[::-1]); fails(capes, sea[:, ::-1]); fails(capes, np.roll(sea, 2700, 1))
# 호주 둘레(남위 41–9도, 동경 112–155도). 같은 위성 자료의 가시광 반사율에서 보름 가운데 가장 어두운(맑은) 값: 땅이 바다보다 밝다
days = [maps.grid(d, 'vschn') for d in range(7, 22)]; la, lo = days[0][1:]; i, j = (la > -41) & (la < -9), (lo > 112) & (lo < 155); la, lo = la[i], lo[j]
clear = np.clip(np.nanmin(np.stack([d[0][np.ix_(i, j)] for d in days]), 0) / .12, 0, 1); r = coast(clear, sea); fails(coast, clear[::-1], sea); fails(coast, clear[:, ::-1], sea); fails(coast, clear, np.roll(sea, 8, 1)); fails(coast, clear, np.roll(sea, 8, 0))
project(g.CAM); fails(project, g.CAM * np.array([[-1], [1], [1]])); fails(project, g.CAM * np.array([[1], [-1], [1]]))
_, o, _ = film.disk(480, 270, 371., 8 * g.RE); east(o); fails(east, o[:, ::-1])
v = film.raw('004'); dot(v); fails(dot, v[::-1]); fails(dot, v[:, ::-1])
tot, _ = film.far(); m = flux(tot); fails(flux, tot * 2); fails(flux, tot / 2)
# 이어짐: 거리와 화각은 줄거나 튀지 않는다
t = np.arange(film.N) / film.FPS; D = np.log([film.dist(x) for x in t]); F = np.log([film.focal(x) for x in t])
for q in (D, F): assert np.diff(q).min() >= -1e-12 and np.abs(np.diff(q)).max() < .05 and np.abs(np.diff(q, 2)).max() < .003
near(film.dist(60), g.DIST, 1); near(film.focal(42) * film.IFOV, film.S1, 1e-6)
print(f'통과. 빛 {g.DIST/g.C:.1f}초, 한가운데 {g.geodetic(g.M@g.U)[0]:.2f}N {g.geodetic(g.M@g.U)[1]:.2f}E, 지구 지름 {p:.3f}화소·햇빛 비친 너비 {lit:.3f}화소, 달과의 각거리 {sep:.2f}초(보이저 {sep/np.degrees(film.IFOV)/3600:.1f}화소), 지구의 반사율 초록 {m[1]:.3f}·파랑 {m[2]:.3f}, 해안선 상관 {r[0]:.2f}(어긋남 {r[1]:.1f}·{r[2]:.1f}도), 서울 해 고도 {g.elevation(37.57,126.98,g.SUNDIR):.1f}도·보이저 고도 {g.elevation(37.57,126.98,g.U):.1f}도')
