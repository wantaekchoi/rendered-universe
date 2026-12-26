"""계산과 화면 좌표를 검사한다. usage: python test.py  (fetch.py 로 자료를 먼저 받는다)"""
import numpy as np, sys, traceback
from scipy.integrate import solve_ivp
import calc as c
LY = c.LY

def test_paper():
    """남는 속도와 향하는 곳: Bailer-Jones·Farnocchia 2019 표 1(태양계 무게중심 기준). 여기는 태양 기준이라 0.1도, 초속 0.02km 까지 허용"""
    v, ra, dec = c.asymptote(*c.voyager_at(c.TODAY)); print('   남는 속도 %.4f km/s, 적경 %.4f, 적위 %.4f' % (v, ra, dec))
    assert abs(v - 16.6048) < .02 and abs(ra - 262.8760) < .1 and abs(dec - 12.3199) < .1

def test_two_body():
    """1990년의 위치와 속도에서 태양의 중력만으로 움직인다. 에너지가 보존되고 2026년의 Horizons 위치와 맞는다"""
    a, b = c.jd(1990, 6, 1), c.TODAY; x, v = c.voyager_at(a); f = lambda t, y: np.r_[y[3:], -c.GM * y[:3] / np.linalg.norm(y[:3])**3]
    s = solve_ivp(f, (0, (b - a) * 86400), np.r_[x, v], method='DOP853', rtol=1e-12, atol=1e-6).y
    e = (s[3:]**2).sum(0) / 2 - c.GM / np.linalg.norm(s[:3], axis=0); assert np.ptp(e) < 1e-9 * abs(e[0])
    off = np.linalg.norm(s[:3, -1] - c.voyager_at(b)[0]) / c.AU; print('   36년 뒤 Horizons 와 %.3f AU 차이' % off); assert off < .15

def test_escape():
    """목성에 닿기 전에는 탈출 속도보다 느리고, 지난 뒤로는 늘 빠르다"""
    t, r, s, e = c.speed(); j = c.jd(1979, 3, 5); assert (s[t < j - 1] < e[t < j - 1]).all() and (s[t >= j] > e[t >= j]).all()

def test_light_day():
    sun, earth = c.light_day(); print('   1광일을 넘는 때: 태양에서', c.date(sun[0]), '지구에서', c.date(earth[0])); assert len(sun) == len(earth) == 1
    assert abs(np.linalg.norm(c.voyager_at(sun[0])[0]) / c.LD - 1) < 1e-7

def test_conserved():
    """은하 궤도의 에너지와 각운동량(Lz). 위치와 속도에서 직접 계산"""
    from galpy.potential import evaluatePotentials as ev
    o, t = c.pair(); k = np.arange(0, len(t), 100)
    for i in (0, 1):
        q = o[i]; R, z = q.R(t)[k] / c.R0, q.z(t)[k] / c.R0; p = np.array([ev(c.POT, a, b) for a, b in zip(R, z)]); vR, vT, vz = (f(t)[k] / c.V0 for f in (q.vR, q.vT, q.vz))
        E = (vR**2 + vT**2 + vz**2) / 2 + p; L = R * vT; print('   에너지 %.1e, Lz %.1e' % (np.ptp(E) / abs(E[0]), np.ptp(L) / L[0])); assert np.ptp(E) < 1e-7 * abs(E[0]) and np.ptp(L) < 1e-7 * L[0]

def test_step():
    """적분 간격을 반으로 줄이고, 다른 적분법으로도 풀어 같은 거리가 나오는지"""
    t, d, _ = c.base(); r = []
    for n in (50001, 100001): o, tt = c.pair(n, 'symplec6_c'); r.append(c.distance(o, tt)[::(n - 1) // 5000])
    a, b = np.abs(r[0] - r[1]).max(), np.abs(r[1] - d[::(len(d) - 1) // 5000]).max(); print('   간격을 반으로: %.4f 광년, 다른 적분법: %.4f 광년' % (a, b)); assert a < 1 and b < 1

def test_epicycle():
    """원 궤도와, 거기서 은하 바깥쪽 또는 위쪽으로 초속 0.5km 다른 궤도. 거리가 다시 0 에 가까워지는 때가 주전원 근사의 주기와 같다"""
    from galpy.potential import epifreq, verticalfreq
    for name, kick, T in (('바깥쪽', (1, 0), 2*np.pi / epifreq(c.POT, 1)), ('위쪽', (0, 1), np.pi / verticalfreq(c.POT, 1))):
        t = np.linspace(0, 1.3 * T, 20001); e = .5 / c.V0; o = c.Orbit(np.array([[1, 0, 1, 0, 0, 0.], [1, e*kick[0], 1, 0, e*kick[1], 0]])); o.integrate(t, c.POT, method='dop853_c')
        d = c.distance(o, t); k = t > .5 * T; i = np.where(k)[0][d[k].argmin()]; print('   %s: 계산 %.4f억 년, 주전원 근사 %.4f억 년' % (name, t[i] * c.GYR * 10, T * c.GYR * 10)); assert abs(t[i] / T - 1) < .01 and d[i] < .02 * d.max()

def test_bumps():
    """막대와 나선팔을 빼면 calc.py 와 같은 거리, 넣으면 간격을 반으로 줄여도 같은 때"""
    import bumps as b
    t, d, x = c.base(); assert abs(b.one(b.pot(0, 0, 0, []), 50001)[1] - c.nearest3(t, x)[1]) < 1
    p = b.pot(37.6, 25, 1, np.arange(13.)); x, y = b.one(p, 20001), b.one(p, 40001); print('   막대와 나선팔: %.2f억 년, %.1f광년 (간격 절반: %.2f억 년, %.1f광년)' % (*x[:2], *y[:2])); assert abs(x[0] - y[0]) < .02 and abs(x[1] - y[1]) < 20

def test_values():
    """설명에 적은 거리"""
    t, d, _ = c.base()
    for a, b in ((.001, 55), (.01, 547), (.1, 3755), (.25, 6895), (1, 36685), (5, 30922)): x = np.interp(a, t, d); print('   %g억 년 %.0f 광년 (기준 %d)' % (a * 10, x, b)); assert abs(x - b) < 1 + .001 * b
    n = c.nearest(t, d); print('   가장 가까운 때 %.3f억 년, %.0f 광년' % (n[0] * 10, n[1])); assert abs(n[0] - 4.281) < .001 and abs(n[1] - 1502) < 50

def test_captions():
    """화면의 문장: 거리가 처음 줄어드는 때, 태양이 한 바퀴를 앞지르는 때"""
    t, d, p = c.base(); i = np.argmax(np.diff(d) < 0); assert abs(t[i] - .17) < .005
    a = np.unwrap(np.arctan2(p[:, 1], p[:, 0]), axis=1); lap = np.interp(1, (a[1] - a[0]) / (2 * np.pi), t); print('   처음 줄어드는 때 %.2f억 년, 한 바퀴를 앞지르는 때 %.1f억 년' % (t[i] * 10, lap * 10)); assert abs(lap - c.nearest(t, d)[0]) < .35

def test_runs():
    t, D, near = c.runs(); assert D.shape[0] == 100 and (near[:, 0] > .2).all(); print('   100번: 중앙값 %.0f, 가장 작은 값 %.0f 광년(%.1f억 년)' % (np.median(near[:, 1]), near[:, 1].min(), near[near[:, 1].argmin(), 0] * 10))

def blob(im, col, near):
    """그림에서 그 색을 띤 화소들의 한가운데"""
    a = np.asarray(im).astype(int); m = (np.abs(a - np.array(col)).max(-1) < 24); y, x = np.where(m); k = np.hypot(x - near[0], y - near[1]) < 14; assert k.sum() > 20, '점이 없다'; return x[k].mean() + .5, y[k].mean() + .5

def test_screen():
    """그려진 점의 자리가 계산값과 같은지: 화면에서 거꾸로 거리를 잰다"""
    import film as f
    s = 12.4; p = f.solar_px(f.vgr(f.when(s)), s); q = blob(f.render(s, words=False), f.VOY, p); r = np.hypot(q[0] - f.SC[0], q[1] - f.SC[1]) / f.SR * f.view(s) * c.AU; want = np.linalg.norm(c.voyager_at(c.TODAY)[0])
    print('   그림에서 잰 거리 %.1f AU, 계산 %.1f AU' % (r / c.AU, want / c.AU)); assert abs(r - want) < .8 * c.AU
    s = f.S3 + 6.; t = f.age(s); im = f.render(s, words=False); T, d, xyz = c.base(); p = np.array([[np.interp(t, T, xyz[i, k]) for k in range(3)] for i in (0, 1)])
    a, b = (blob(im, col, f.gal_px(p[i])) for i, col in ((0, f.SUN), (1, f.VOY))); got = np.hypot(a[0] - b[0], a[1] - b[1]) / f.GR * f.GV; want = np.hypot(*(p[0] - p[1])[:2]); print('   은하 화면에서 잰 거리 %.0f 광년, 계산 %.0f 광년' % (got, want)); assert abs(got - want) < 1.2 * f.GV / f.GR
    q = blob(im, f.VOY, f.plot_px(f.GRAPH, t, np.interp(t, T, d))); assert np.hypot(*(np.array(q) - f.plot_px(f.GRAPH, t, np.interp(t, T, d)))) < 1
    a, b = (f.gal_px(xyz[0, :, i]) - f.GC for i in (0, 20)); assert a[0] * b[1] - a[1] * b[0] > 0, '북쪽에서 보면 시계 방향으로 돈다'      # 화면은 y 가 아래로 커진다

def test_words():
    """글자끼리 겹치지 않고 화면 안에 있고 가장 작은 글자도 34화소 이상"""
    import film as f
    for i in range(0, f.N, 6):
        f.render(i / f.FPS, draft=True); B = f.BOXES
        for n, (a, sa, za) in enumerate(B):
            assert a[0] >= 30 and a[1] >= 20 and a[2] <= 1890 and a[3] <= 1064, (i / f.FPS, sa, a); assert za >= 34, sa
            for b, sb, _ in B[n+1:]: assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1], (i / f.FPS, sa, sb)

bad = 0
for n, g in [(n, g) for n, g in globals().items() if n.startswith('test_') and (len(sys.argv) < 2 or sys.argv[1] in n)]:
    try: g(); print('통과', n)
    except Exception: bad += 1; print('실패', n); traceback.print_exc(limit=1)
sys.exit(bad > 0)
