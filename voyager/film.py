"""보이저 1호는 돌아올까. 그린 장을 파일로 두지 않고 ffmpeg 로 바로 넘긴다.
  python film.py <출력.mp4>            영상 전체
  python film.py 한장 <초> <출력.png>  장면 하나"""
import subprocess, sys
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
import calc as c
W, H, FPS, SS = 1920, 1080, 30, 2
S2, S3, S4, END = 14.5, 25., 43.5, 54.; N = int(END * FPS)
SUN, VOY, EARTH, JUP, SAT, INK, DIM, ESC = (255, 206, 84), (92, 205, 255), (150, 190, 160), (214, 160, 120), (200, 180, 130), (238, 238, 232), (150, 154, 160), (255, 122, 92)
FONT = '/System/Library/Fonts/AppleSDGothicNeo.ttc'; BOXES = []
def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def span(t, a, b): return float(smooth((t - a) / (b - a)))
def show(t, a, b, e=.5): return span(t, a, a + e) * (1 - span(t, b - e, b))

# ---------- 그리기 ----------
class Page:
    def __init__(s, bg=None): s.im = Image.new('RGB', (W * SS, H * SS)) if bg is None else bg.resize((W * SS, H * SS), Image.NEAREST); s.words = []
    def mask(s, m, col, a=1.):
        """m: 0에서 255 까지의 덮개. 그려진 네모만 섞는다"""
        b = m.getbbox()
        if b and a > 0: s.im.paste(Image.new('RGB', (b[2] - b[0], b[3] - b[1]), col), b[:2], m.crop(b).point(lambda v: int(v * a)) if a < 1 else m.crop(b))
    def line(s, p, col, w=3, a=1., clip=None, fade=None):
        """p(n,2) 화면 자리를 잇는다. fade: 점마다의 진하기 0–1"""
        p = np.asarray(p, float); m = Image.new('L', s.im.size); d = ImageDraw.Draw(m); q = np.clip(p, -4000, 6000) * SS; k = int(round(w * SS))
        if fade is None: d.line([tuple(v) for v in q], fill=255, width=k, joint='curve')
        else:
            e = np.linspace(0, len(q) - 1, min(40, len(q))).astype(int)
            for i, j in zip(e[:-1], e[1:]): d.line([tuple(v) for v in q[i:j + 1]], fill=int(255 * fade[j]), width=k, joint='curve')
        if clip: x = [v * SS for v in clip]; o = Image.new('L', m.size); o.paste(m.crop(x), x[:2]); m = o
        s.mask(m, col, a)
    def dash(s, p, q, col, w=2.5, n=14, a=1.):
        """p 에서 q 까지 n 화소마다 끊어 긋는다"""
        p, q = np.array(p, float), np.array(q, float); L = np.hypot(*(q - p)); m = Image.new('L', s.im.size); d = ImageDraw.Draw(m)
        for i in np.arange(0, L, 2 * n): d.line([tuple((p + (q - p) * v / L) * SS) for v in (i, min(i + n, L))], fill=255, width=int(w * SS))
        s.mask(m, col, a)
    def ring(s, p, r, col, w=3, a=1.): m = Image.new('L', s.im.size); ImageDraw.Draw(m).ellipse([v * SS for v in (p[0] - r, p[1] - r, p[0] + r, p[1] + r)], outline=255, width=int(w * SS)); s.mask(m, col, a)
    def dot(s, p, r, col, a=1.):
        m = Image.new('L', s.im.size); ImageDraw.Draw(m).ellipse([v * SS for v in (p[0] - r, p[1] - r, p[0] + r, p[1] + r)], fill=255); s.mask(m, col, a)
    def shade(s, x0, x1):
        """글자 자리에 걸리는 선을 지운다: x0 왼쪽은 모두, x1 까지는 차츰"""
        m = Image.new('L', (x1 * SS, 1)); m.putdata([int(255 * (1 - smooth((x / SS - x0) / (x1 - x0)))) for x in range(x1 * SS)]); m = m.resize((x1 * SS, H * SS)); s.im.paste(0, (0, 0), m)
    def text(s, p, t, z=40, col=INK, a=1., anchor='la'):
        if a > .02: s.words.append((p, t, z, col, a, anchor))
    def done(s, words=True, draft=False):
        BOXES.clear(); im = None if draft else s.im.reduce(SS); L = Image.new('RGBA', (W, H)); d = ImageDraw.Draw(L)
        for p, t, z, col, a, an in s.words:
            f = ImageFont.truetype(FONT, z, index=4 if z >= 50 else 2); kw = dict(font=f, anchor=None if '\n' in t else an, spacing=int(z * .36)); BOXES.append((d.textbbox(p, t, **kw), t, z))
            if words and not draft: d.text(p, t, fill=col + (int(255 * a),), stroke_width=3, stroke_fill=(0, 0, 0, int(200 * a)), **kw)
        return None if draft else Image.alpha_composite(im.convert('RGBA'), L).convert('RGB') if words else im

# ---------- 1. 태양계 ----------
SC, SR = (1250, 545), 450                              # 태양의 자리와, view(t) AU 가 차지하는 화소
_x, _v = c.voyager_at(c.jd(2020, 1, 1)); _n = np.cross(_x, _v); _n /= np.linalg.norm(_n); _n *= np.sign(_n[2]); _u = c.hyperbola(_x, _v)[1]      # 토성을 지난 뒤 보이저가 움직이는 평면을 똑바로 내려다본다
_a = np.radians(28); _r = np.cos(_a) * _u - np.sin(_a) * np.cross(_n, _u); VIEW = np.array([_r, np.cross(_n, _r)])                                 # 보이저가 화면 오른쪽 위로 28도 방향으로 가도록 돌린다
_when = PchipInterpolator([0, 1.6, 4.3, 6.8, 12.], [c.load('voyager')[0][0], c.jd(1977, 9, 20), c.jd(1979, 3, 5), c.jd(1980, 11, 13), c.TODAY])
_view = PchipInterpolator([0, 1.6, 4.3, 6.8, 11.6, 12.], np.log([1.5, 1.6, 7.2, 13., 173.1446, 173.1446]))
def when(s): return float(_when(min(s, 12.)))
def view(s): return float(np.exp(_view(min(s, 12.))))
def vgr(j): return c.track('voyager')(j)
def solar_px(x, s): q = np.asarray(x) @ VIEW.T / c.AU / view(s) * SR; return np.stack([SC[0] + q[..., 0], SC[1] - q[..., 1]], -1)
def scene1(P, s):
    a = 1 - span(s, S2 - .5, S2); j = when(s); T = c.load('voyager')[0]
    for n, days, col, name in (('earth', 366, EARTH, '지구'), ('jupiter', 4340, JUP, '목성'), ('saturn', 10770, SAT, '토성')):
        f = c.track(n); P.line(solar_px(f(T[0] + np.linspace(0, days, 361)), s), col, 2, .55 * a); p = solar_px(f(j), s); R = np.linalg.norm(f(j)) / c.AU / view(s) * SR
        if p[0] > 790: P.dot(p, 7, col, a)
        m = p + (np.array(SC) - p) / np.hypot(*(np.array(SC) - p)) * 46; g = m - solar_px(vgr(j), s); v = a * smooth((R - 130) / 50) * smooth((max(abs(g[0] - 108) / 126, abs(g[1]) / 42) - 1) * 5); P.text(tuple(m), name, 36, col, v if 840 < p[0] < 1840 and 30 < p[1] < 1000 else 0, 'mm')      # 이름은 행성에서 태양 쪽에 적고 보이저의 이름과 겹치면 감춘다
    r = SR * c.LD / c.AU / view(s)
    if r < 1500: P.ring(SC, r, INK, 2.5, .8 * a); P.text((SC[0], SC[1] + 385), '태양에서 1광일', 40, INK, a * span(s, 11.3, 11.9), 'ma')
    P.shade(700, 790); t = np.r_[T[T < j], j]; P.line(solar_px(vgr(t), s), VOY, 4, a); P.dot(SC, 10, SUN, a); P.text((SC[0], SC[1] + 40), '태양', 36, SUN, a * (show(s, -1, 3.0) + span(s, 10.6, 11.2)), 'ma')
    p = solar_px(vgr(j), s); P.dot(p, 9, VOY, a); P.text((p[0] + 22, p[1]), '보이저 1호', 40, VOY, a * span(s, 1.2, 1.9), 'lm')
    y, m, _ = c.date(j)[:10].split('-'); P.text((64, 850), f'{y}년 {int(m)}월', 60, INK, a * span(s, 1.2, 1.9)); d = np.linalg.norm(vgr(j)) / c.AU; P.text((64, 936), f'태양에서 {d:.{1 if d < 20 else 0}f} AU', 44, VOY, a * span(s, 1.2, 1.9))
    P.text((64, 1002), '1 AU는 지구와 태양 사이의 거리', 34, DIM, a * span(s, 1.2, 1.9))
    P.text((64, 90), '보이저 1호는\n태양 곁으로 돌아올까요?', 64, INK, show(s, -1, 3.0))
    P.text((64, 90), '목성과 토성의 중력으로\n빨라지고 방향이 꺾였습니다', 54, INK, show(s, 3.2, 7.4))
    P.text((64, 90), '토성을 지난 뒤로는\n거의 곧게 멀어집니다', 54, INK, show(s, 7.6, 11.1))
    P.text((64, 90), '원은 빛이 태양에서\n하루 동안 가는 거리입니다\n보이저 1호는 이 원에\n2027년 2월 4일에 닿습니다', 54, INK, show(s, 11.3, S2)); P.text((64, 400), '지구에서 잰 거리는 2026년 11월 18일에\n1광일을 넘었습니다', 36, DIM, show(s, 11.6, S2))
    P.text((64, 560), '점은 실제보다 크게 그렸습니다', 36, DIM, show(s, .3, 11.1))

# ---------- 2. 태양의 중력 ----------
BOX2 = (190, 300, 1800, 900); RMAX, VMAX = 230., 45.
def speed_px(r, v): x0, y0, x1, y1 = BOX2; return np.stack([x0 + (x1 - x0) * np.log(np.asarray(r) / .95) / np.log(RMAX / .95), y1 - (y1 - y0) * np.asarray(v) / VMAX], -1)
def scene2(P, s):
    a = show(s, S2, S3); x0, y0, x1, y1 = BOX2; t, r, v, e = c.speed(); k = t <= c.TODAY; r, v, e = r[k] / c.AU, v[k], e[k]
    for y in (10, 20, 30, 40): q = speed_px(1, y)[1]; P.line([(x0, q), (x1, q)], (44, 46, 50), 1.5, a); P.text((x0 - 16, q), str(y), 38, DIM, a, 'rm')
    P.line([(x0, y0), (x0, y1), (x1, y1)], DIM, 2, a); P.text((x0 - 126, y0 - 66), '속도(초속 km)', 38, DIM, a)
    for x, w in ((1, '지구 1'), (5.2, '목성 5.2'), (9.5, '토성 9.5'), (30, '30'), (100, '100')): q = speed_px(x, 0)[0]; P.line([(q, y1), (q, y1 + 10)], DIM, 2, a); P.text((q, y1 + 18), w, 38, DIM, a, 'ma')
    P.text((x1, y1 + 76), '태양에서 떨어진 거리(AU)', 38, DIM, a, 'ra')
    R = np.geomspace(.97, 215, 300); P.line(speed_px(R, np.sqrt(2 * c.GM / (R * c.AU))), ESC, 4, a * span(s, S2 + .2, S2 + 1)); q = speed_px(48, 6); P.text((q[0], q[1] + 30), '탈출 속도', 44, ESC, a * span(s, S2 + .4, S2 + 1.2), 'ma')
    lr = np.log(r[0]) + (np.log(r[-1]) - np.log(r[0])) * smooth((s - S2 - 2.2) / 5.6) if s > S2 + 2.2 else np.log(r[0]); n = max(int(np.searchsorted(r, np.exp(lr))), 1)
    P.line(speed_px(r[:n + 1], v[:n + 1]), VOY, 5, a); p = speed_px(r[min(n, len(r) - 1)], v[min(n, len(r) - 1)]); P.dot(p, 10, VOY, a); P.text((speed_px(32, 0)[0], speed_px(1, 25.5)[1]), '보이저 1호의 속도', 44, VOY, a * span(s, S2 + 5.4, S2 + 6), 'ma')
    w = a * span(s, S2 + 7.6, S2 + 8.2); g = speed_px(1, VINF)[1]; P.dash((x0, g), (x1, g), INK, 2.5, 12, .7 * w); P.text((x1 - 20, g + 12), f'끝까지 남는 속도 초속 {VINF:.1f}km', 42, INK, w, 'ra')
    P.text((64, 60), '탈출 속도보다 느리면 태양의 중력에 끌려 돌아옵니다\n지구를 떠난 직후의 보이저 1호가 그랬습니다', 52, INK, show(s, S2, S2 + 4.3)); P.text((64, 60), '목성을 지나며 탈출 속도를 넘어섰습니다\n토성에서 한 번 더 빨라졌습니다', 52, INK, show(s, S2 + 4.4, S2 + 7.4))
    P.text((64, 60), '태양의 중력만으로는 돌아오지 않습니다\n느려져도 초속 16.6km 아래로는 내려가지 않습니다', 52, INK, show(s, S2 + 7.5, S3))
VINF = c.asymptote(*c.voyager_at(c.TODAY))[0]

# ---------- 3. 은하 ----------
GC, GR, GV = (420, 462), 330, 36000.                  # 은하 중심의 자리, GV 광년이 차지하는 화소
IN, IV = (830, 142, 1450, 762), 10000.                # 확대한 창과, 창의 절반이 담는 광년
GRAPH = (190, 850, 1800, 1000); BIG = (190, 290, 1800, 860); DMAX = 68000.
_age = PchipInterpolator([0, 1.6, 5.4, 8.6, 17.0], [0, 0, .165, .26, 5.])
def age(s): return float(np.clip(_age(np.clip(s - S3, 0, 17.)), 0, 5))
def gal_px(p): return np.array([GC[0] + p[0] / GV * GR, GC[1] - p[1] / GV * GR])
def plot_px(box, t, d): x0, y0, x1, y1 = box; return np.stack([x0 + (x1 - x0) * np.asarray(t) / 5., y1 - (y1 - y0) * np.asarray(d) / DMAX], -1)
def at(t): T, _, p = c.base(); return np.array([[np.interp(t, T, p[i, k]) for k in range(3)] for i in (0, 1)])
def seen_from_sun(p):
    """태양에서 본 보이저의 자리. 창의 위쪽은 은하 중심의 반대쪽, 오른쪽은 은하가 도는 쪽(광년)"""
    q = p[1] - p[0]; e = p[0, :2] / np.hypot(*p[0, :2]); return np.array([e[1] * q[0] - e[0] * q[1], e[0] * q[0] + e[1] * q[1]])
def in_px(q): return np.array([(IN[0] + IN[2]) / 2 + q[0] / IV * 310, (IN[1] + IN[3]) / 2 - q[1] / IV * 310])
@lru_cache
def disk():
    """중력 모형의 질량을 은하면 위아래 3천 광년까지 더한 값. 로그로 밝기를 매긴다"""
    from galpy.potential import evaluateDensities as rho
    R = np.linspace(100, 60000, 160); z = np.linspace(0, 3000, 31); m = np.array([np.sum([rho(c.POT, a / c.LY / c.R0, b / c.LY / c.R0) for b in z]) for a in R]); y, x = np.mgrid[:H, :W]; r = np.hypot(x + .5 - GC[0], y + .5 - GC[1]) / GR * GV
    v = np.clip((np.log(np.interp(r, R, m)) - np.log(np.interp(GV * 1.06, R, m))) / np.log(m[0] / m[-1]), 0, 1); a = (v * 190)[..., None] * np.array([1, .97, .9]); a += (np.random.default_rng(0).random((H, W, 1)) - .5) * (v[..., None] > 0); return np.clip(a + .5, 0, 255).astype('u1')
def axes(P, box, a, z=36):
    x0, y0, x1, y1 = box; P.line([(x0, y0), (x0, y1), (x1, y1)], DIM, 2, a)
    for t in range(0, 6): q = plot_px(box, t, 0); P.line([q, (q[0], q[1] + 8)], DIM, 2, a); P.text((q[0], q[1] + 12), f'{t * 10}억 년' if t else '오늘', z, DIM, a, 'ma')
    for d in (0, 30000, 60000): q = plot_px(box, 0, d); P.text((x0 - 14, q[1]), f'{d // 10000}만' if d else '0', z, DIM, a, 'rm'); P.line([(x0, q[1]), (x1, q[1])], (44, 46, 50), 1.5, a if d else 0)
def years(t): return '오늘' if t < .001 else f'{t * 10:.1f}억 년 뒤' if t < 1 else f'{t * 10:.0f}억 년 뒤'
def ly(d): return f'{d:.0f}광년' if d < 1000 else f'{round(d, -2):,.0f}광년' if d < 1e4 else f'{int(d // 1e4)}만 {int(d % 1e4 // 1000) * 1000:,}광년' if d % 1e4 >= 1000 else f'{int(d // 1e4)}만 광년'
def scene3(P, s):
    a = show(s, S3, S4); t = age(s); T, D, xyz = c.base(); p = at(t); d = float(np.interp(t, T, D)); i = np.searchsorted(T, t)
    k = np.arange(max(0, i - 1400), i + 1, 10)
    for n, col in ((0, SUN), (1, VOY)):
        if len(k) > 2: P.line(np.stack([GC[0] + xyz[n, 0, k] / GV * GR, GC[1] - xyz[n, 1, k] / GV * GR], 1), col, 3, a, fade=np.linspace(0, .9, len(k)))
    P.dot(GC, 4, INK, a); P.text((GC[0], GC[1] + 10), '은하 중심', 34, INK, a, 'ma')
    P.dot(gal_px(p[0]), 9, SUN, a); P.dot(gal_px(p[1]), 9, VOY, a)
    x0, y0, x1, y1 = IN; q = seen_from_sun(p); mid = in_px((0, 0)); P.line([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], DIM, 2, a)
    k = np.arange(max(0, i - 4600), i + 1, 20)
    if len(k) > 2:
        w = np.array([in_px(seen_from_sun(xyz[:, :, j])) for j in k]); P.line(w, VOY, 3.5, a, (x0, y0, x1, y1), np.linspace(.15, .9, len(k)))
    P.dot(mid, 10, SUN, a); P.text((mid[0] + 18, mid[1] + 10), '태양', 38, SUN, a); inside = np.abs(q).max() < IV - 300
    if inside: P.dot(in_px(q), 9, VOY, a)
    P.text((mid[0], y1 - 150), '보이저 1호는 창 밖에 있습니다', 36, VOY, a * smooth((np.abs(q).max() - IV) / 800), 'ma')
    P.text((x0 + 16, y0 + 12), '태양 둘레를 확대한 창', 36, INK, a); w = 5000 / IV * 310; P.line([(x1 - 24 - w, y1 - 24), (x1 - 24, y1 - 24)], INK, 3, a); P.text((x1 - 24 - w / 2, y1 - 78), '5,000광년', 34, INK, a, 'ma')
    x = 1490; P.text((x, 150), years(t), 58, INK, a); P.text((x, 250), '둘 사이의 거리', 38, DIM, a); P.text((x, 300), ly(d), 56, VOY, a)
    P.dot((x + 12, 452), 10, SUN, a); P.text((x + 38, 430), '태양', 38, SUN, a); P.dot((x + 12, 512), 10, VOY, a); P.text((x + 38, 490), '보이저 1호', 38, VOY, a); P.text((x, 576), '점은 실제보다\n크게 그렸습니다\n은하의 밝기는\n계산에 쓴 모형의\n질량 분포입니다', 36, DIM, a); P.text((x0 + 16, y1 - 54), '위쪽이 은하 바깥쪽', 34, DIM, a)
    axes(P, GRAPH, a, 34); P.text((GRAPH[0], 796), '태양과 보이저 1호 사이의 거리(광년)', 34, DIM, a); P.line(plot_px(GRAPH, np.r_[T[:i:20], t], np.r_[D[:i:20], d]), VOY, 3.5, a); P.dot(plot_px(GRAPH, t, d), 8, VOY, a)
    for u, v, w in ((0, 4.3, '태양도 은하 중심을 돕니다. 보이저 1호도 함께 돕니다'), (4.4, 8.8, '멀어지던 거리가 1억 7천만 년 뒤에 처음으로 줄어듭니다'), (8.9, 13.3, '보이저 1호는 한 바퀴를 도는 데 더 오래 걸려 뒤처집니다'), (13.4, 18.5, '태양이 한 바퀴를 앞지를 무렵 둘은 다시 가까워집니다')): P.text((64, 34), w, 52, INK, show(s, S3 + u, S3 + v, .4))

# ---------- 4. 조건을 바꾼 100번 ----------
@lru_cache
def piles():
    """100번의 그래프를 옅게 겹친 것. 0, 10, …, 100개까지 겹친 열한 장"""
    T, D, _ = c.runs(); acc = np.zeros((H, W), 'f4'); out = [acc.copy()]
    for i, d in enumerate(D):
        m = Image.new('L', (W * SS, H * SS)); ImageDraw.Draw(m).line([tuple(v * SS) for v in plot_px(BIG, T[::4], d[::4])], fill=255, width=3); acc = acc + (1 - acc) * np.asarray(m.reduce(SS), 'f4') / 255 * .16
        if i % 10 == 9: out.append(acc.copy())
    return out
def pile(s): x = np.clip((s - S4 - 1.2) / 2.2, 0, 1) * 10; i = min(int(x), 9); q = piles(); return ((q[i] * (1 - x + i) + q[i + 1] * (x - i))[..., None] * np.array([150, 160, 172]) + .5).astype('u1')
def scene4(P, s):
    a = span(s, S4, S4 + .6); T, D, xyz = c.base(); axes(P, BIG, a, 38); P.text((BIG[0], BIG[1] - 60), '태양과 보이저 1호 사이의 거리(광년)', 38, DIM, a); P.line(plot_px(BIG, T[::20], D[::20]), VOY, 4, a)
    _, _, near = c.runs(); i = near[:, 1].argmin(); b = c.nearest3(T, xyz); w = span(s, S4 + 3.6, S4 + 4.2)
    for (t, d), col, r, an, word in ((near[i], INK, 9, 'ra', f'100번 가운데 가장 가까울 때 {near[i, 1]:.0f}광년'), (b, VOY, 9, 'la', f'파란 선 {round(b[1], -2):,.0f}광년')):
        q = plot_px(BIG, t, d); P.ring(q, r, col, 4, a * w); P.line([(q[0], 914), (q[0], 960)], col, 2, a * w); P.text((q[0] + (6 if an == 'ra' else -6), 966), word, 42, col, a * w, an)
    P.text((64, 56), '태양의 위치와 속도를 관측 오차만큼\n조금씩 바꾸어 100번 계산했습니다', 52, INK, show(s, S4, S4 + 4.6)); P.text((64, 56), '태양 곁으로는 돌아오지 않습니다\n함께 은하를 돌며 가까워졌다 멀어졌다 합니다', 56, INK, span(s, S4 + 4.7, S4 + 5.2))
    P.text((BIG[0], 1016), '지나가는 별과 가스 구름은 넣지 않은 계산입니다', 34, DIM, a * span(s, S4 + 5.4, S4 + 6))

def render(s, words=True, draft=False):
    bg = None
    if not draft and S3 <= s < S4: bg = Image.fromarray((disk() * show(s, S3, S4)).astype('u1'))
    if not draft and s >= S4: bg = Image.fromarray(pile(s))
    P = Page(bg); (scene1 if s < S2 else scene2 if s < S3 else scene3 if s < S4 else scene4)(P, s); return P.done(words, draft)

def _job(i): return render(i / FPS).tobytes()
def movie(out):
    from multiprocessing import Pool
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-framerate', str(FPS), '-i', '-', '-vf', 'scale=out_range=tv:out_color_matrix=bt709,format=yuv420p', '-c:v', 'libx264', '-preset', 'medium', '-crf', '17', '-aq-mode', '3', '-threads', '2',
                          '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
    c.runs()
    with Pool(4) as pool:
        for b in pool.imap(_job, range(N), 2): p.stdin.write(b)
    p.stdin.close(); assert p.wait() == 0
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == '한장': render(float(a[1])).save(a[2])
    else: movie(a[0])
