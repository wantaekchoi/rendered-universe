"""창백한 푸른 점, 한 번에 이어지는 장면. 카메라는 1990-02-13 23:11:55 UTC 에 지구를 떠난 빛과 함께 보이저 1호까지 물러난다.
  python film.py <폴더> [가로 1920] [세로 1080] [n k]   모든 장. 이미 그린 장은 건너뛴다. n 개로 나눠 돌릴 때 k 번째
  python film.py 한장 <초> <출력.png> [가로] [세로]"""
import csv, os, pathlib, re, sys, time
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, median_filter
import geom as g, sky
FPS, F0, D0 = 30, 1484., 2.6 * g.RE                  # F0: 세로 40도의 화각(세로 1080 화소일 때 화소/라디안)
IFOV = np.radians(.424) / 800                        # 보이저 좁은 화각 카메라의 한 화소
S1, S2 = 60., 2.8                                   # 보이저의 한 화소를 화면 몇 화소로: 당겨 볼 때, 마지막 사진
T = dict(go=2.5, stop=28., zoom=30., near=39., photo=43., out=47., full=53.5, color=55., end=60.)
N = int(T['end'] * FPS)
def smooth(x): x = np.clip(x, 0, 1); return x*x*(3 - 2*x)
def ramp(x, e=.14):
    """0→1. 양 끝에서만 천천히 떠나고 멈추고 가운데는 고르다"""
    x = np.clip(x, 0, 1); f = lambda y: np.where(y < e, y*y/(2*e), y - e/2); return np.where(x < .5, f(x), 1 - e - f(1 - x)) / (1 - e)
def span(t, a, b): return smooth((t - a) / (b - a))
def leave(x, c=.85): x = np.clip(x, 0, 1); return np.where(x < c, x*x/c, 1 - (1 - x)**2/(1 - c))     # 점점 빨라지다가 끝의 15% 에서 멈춘다
def dist(t): return float(np.exp(np.log(D0) + np.log(g.DIST / D0) * leave((t - T['go']) / (T['stop'] - T['go']))))      # 1초에 멀어지는 배율이 점점 커진다
def focal(t): return float(np.exp(np.log(F0) + np.log(S1 / IFOV / F0) * ramp((t - T['zoom']) / (T['near'] - T['zoom']))))

# ---------- 지구 ----------
Z = np.load(g.D / 'maps.npz'); CLOUD = .78; MULTI = 1.2                     # MULTI: 두 번 넘게 흩어진 빛의 몫(어림)
c = Z['cloud'].astype('f4')[..., None]; TEX = [np.concatenate([Z['surf'].astype('f4') * (1 - c) + CLOUD * c, Z['sea'].astype('f4')[..., None] * (1 - c)], -1)]
while TEX[-1].shape[0] > 40:
    x = TEX[-1]; h, w = x.shape[0] // 2 * 2, x.shape[1] // 2 * 2; TEX.append((x[:h:2, :w:2] + x[1:h:2, :w:2] + x[:h:2, 1:w:2] + x[1:h:2, 1:w:2]) / 4)
def tex(v, u, level):
    out = 0.; level = np.clip(level, 0, len(TEX) - 1.001); l0 = int(level)
    for l, wt in ((l0, 1 - level + l0), (l0 + 1, level - l0)):
        if wt < .01: continue
        m = TEX[l]; h, w = m.shape[:2]; y = np.clip(v * h - .5, 0, h - 1.001); x = u * w - .5; i = y.astype(np.int32); jf = np.floor(x); j = jf.astype(np.int32); a = (y - i)[:, None]; b = (x - jf)[:, None]; j0, j1 = j % w, (j + 1) % w
        out = out + wt * ((m[i, j0]*(1-b) + m[i, j1]*b)*(1-a) + (m[i+1, j0]*(1-b) + m[i+1, j1]*b)*a)
    return out
SC = np.array([1/g.RE, 1/g.RE, 1/g.RP]) * sky.R                       # 타원체를 반지름 6371 km 의 공으로 바꾸는 배율
BODY = (g.CAM @ g.M.T).T                                              # 카메라 좌표(오른쪽, 위, 앞) → 지구에 붙은 좌표
SB = g.unit(g.M @ g.SUNDIR * SC); SC_CAM = np.array([g.RIGHT, g.UP, g.U]) @ g.SUNDIR
def look(t, y, p):
    t = np.concatenate([t, t[:, :1]], 1); y = np.clip(y, 0, t.shape[0] - 1.001); i = y.astype(int); j = np.minimum(p.astype(int), t.shape[1] - 2); a = (y - i)[:, None]; b = (p - j)[:, None]
    return (t[i, j]*(1-b) + t[i, j+1]*b)*(1-a) + (t[i+1, j]*(1-b) + t[i+1, j+1]*b)*a
def place(X, Y, f, d):
    """화면 자리 X(오른쪽) Y(위)에서 나간 빛 길: 방향, 카메라, 가장 가까운 곳까지의 길이와 빗나간 거리, 땅에 닿았다면 그 점(공 좌표)"""
    u = np.stack([X, Y, np.full_like(X, f)], -1) @ (BODY * SC[:, None]).T.astype('f4'); u /= np.linalg.norm(u, axis=-1, keepdims=True)
    P = (g.M @ g.U * d * SC); tm = -(u @ P); b = np.linalg.norm(P + u * tm[:, None], axis=-1); hit = b < sky.R
    return u, b, hit, (P + u[hit] * (tm[hit] - np.sqrt(sky.R**2 - b[hit]**2))[:, None]) / sky.R
def latlon(n): return np.arctan2(n[:, 2] * g.RE, np.hypot(n[:, 0], n[:, 1]) * g.RP), np.arctan2(n[:, 1], n[:, 0])     # 측지 위도, 동경(라디안)
def earth(X, Y, f, d, tab, lod):
    """그 자리에서 본 지구: 햇빛에 견준 밝기(I/F)와 뒤의 빛이 통과하는 비율"""
    X = X.ravel().astype('f4'); Y = Y.ravel().astype('f4'); u, b, hit, n = place(X, Y, f, d); ps = (np.arctan2(Y, X) / (2*np.pi) % 1) * tab[0].shape[1]
    out = np.zeros((len(X), 3), 'f4'); through = np.ones((len(X), 1), 'f4'); lim = ~hit & (b < sky.R + sky.TOP); nb = tab[0].shape[0] - 1
    if lim.any(): v = look(tab[1], np.sqrt((b[lim] - sky.R) / sky.TOP) * nb, ps[lim]); out[lim] = MULTI * v[:, :3]; through[lim] = v[:, 3:].mean(-1, keepdims=True)
    if hit.any():
        uh = u[hit]; mu = n @ SB; mv = -(uh * n).sum(-1); lat, lon = latlon(n); m = tex(.5 - lat/np.pi, lon/(2*np.pi) + .5, lod)
        h = SB - uh; h /= np.linalg.norm(h, axis=-1, keepdims=True); cb = np.clip((h * n).sum(-1), .05, 1); fr = .02 + .98*(1 - np.clip(-(uh * h).sum(-1), 0, 1))**5     # 바다의 햇빛 반사: Cox·Munk 1954, 바람 6 m/s
        s2 = .003 + .00512*6; gl = np.exp(-(1/cb**2 - 1)/s2) / s2 / (4*np.maximum(mv, .1)*cb**4) * fr * m[:, 3]
        v = look(tab[0], np.arcsin(np.clip(b[hit]/sky.R, 0, 1)) * 2/np.pi * nb, ps[hit])
        out[hit] = (m[:, :3] * sky.ground(mu) + gl[:, None] * sky.sun(np.zeros(len(mu)), mu) * (mu > -.02)[:, None]) * np.sqrt(v[:, 3:]) + MULTI * v[:, :3]     # 공기에서 흩어진 빛의 절반은 그대로 위로 나온다고 보아 투과율에 제곱근; through[hit] = 0
    return out, through
def disk(W, H, f, d):
    """지구가 들어가는 네모와 그 안의 그림"""
    r = f * np.tan(np.arcsin((g.RE + 100) / d)); q = int(np.ceil(r + 4)); x0, x1, y0, y1 = max(W//2 - q, 0), min(W//2 + q, W), max(H//2 - q, 0), min(H//2 + q, H)
    ss = int(np.clip(np.ceil(300 / r), 2, 24)); lod = np.log2(max((d - g.RE) / f / ss / (g.RE * 2*np.pi/5400), .5)); tab = sky.polar(d, SC_CAM)
    o = np.zeros((y1 - y0, x1 - x0, 3), 'f4'); tr = np.ones((y1 - y0, x1 - x0, 1), 'f4'); xs = (np.arange((x1 - x0)*ss) + .5)/ss + x0 - W/2
    for a in range(0, y1 - y0, 64):
        n = min(64, y1 - y0 - a); ys = H/2 - ((np.arange(n*ss) + .5)/ss + y0 + a); XX, YY = np.meshgrid(xs, ys); e, t = earth(XX, YY, f, d, tab, lod)
        o[a:a+n] = e.reshape(n, ss, x1 - x0, ss, 3).mean((1, 3)); tr[a:a+n] = t.reshape(n, ss, x1 - x0, ss, 1).mean((1, 3))
    return (slice(y0, y1), slice(x0, x1)), o, tr
_far = []
def far():
    """아주 멀리서 본 지구 전체의 밝기(반지름 1화소일 때 화소 값의 합, 세 색)와 빛의 중심(반지름 단위)"""
    if not _far:
        d = 1e7; _, o, _ = disk(240, 240, 100 * d / g.RE, d); w = o.sum(-1); w = np.pad(w, (240 - w.shape[0]) // 2); a = (np.arange(240) + .5 - 120) / 100
        _far.append((o.sum((0, 1)) / 1e4, ((w*a[None]).sum()/w.sum(), -(w*a[:, None]).sum()/w.sum())))
    return _far[0]

# ---------- 점으로 보이는 것 ----------
def splat(buf, x, y, flux, s):
    """화면 자리(왼쪽 위 기준)에 흐릿한 점. 빛의 합은 flux(n,3)"""
    H, W = buf.shape[:2]; x, y, flux = np.atleast_1d(x), np.atleast_1d(y), np.atleast_2d(flux); R = int(np.ceil(s * 5)) + 1; ok = (x > -R) & (x < W + R) & (y > -R) & (y < H + R); x, y, flux = x[ok], y[ok], flux[ok]
    i0, j0 = np.floor(y).astype(int), np.floor(x).astype(int)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            i, j = i0 + dy, j0 + dx; k = (i >= 0) & (i < H) & (j >= 0) & (j < W); w = np.exp(-((i + .5 - y)**2 + (j + .5 - x)**2) / (2*s*s)) / (2*np.pi*s*s); np.add.at(buf, (i[k], j[k]), (flux * w[:, None])[k])
def stars(limit=9.5):
    P, m, bv = [], [], []
    for q in csv.DictReader(open(g.D / 'hyg.csv', encoding='utf8')):
        if q['proper'] == 'Sol' or float(q['mag']) > limit: continue
        a, d = float(q['ra'])*np.pi/12, np.radians(float(q['dec'])); P.append((np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d))); m.append(float(q['mag'])); bv.append(float(q['ci'] or .6))
    bv = np.array(bv); K = 4600*(1/(.92*bv + 1.7) + 1/(.92*bv + .62)); lam = np.array([610, 550, 465]) * 1e-9            # B-V → 온도(Ballesteros 2012) → 흑체의 색
    col = (np.exp(.014388/lam/5772) - 1) / (np.exp(.014388/lam/K[:, None]) - 1); col /= col[:, 1:2]
    P = np.array(P); m = np.array(m); ok = P @ g.FWD > .75; return P[ok] @ g.CAM.T, 10**(-.4*(m[ok] + 26.74))[:, None] * col[ok]
MAGS = dict(mercury=(2439.7, .142, (1.05, 1, .95)), venus=(6051.8, .689, (1.03, 1, .9)), mars=(3389.5, .170, (1.5, 1, .55)), jupiter=(69911, .538, (1.08, 1, .85)), saturn=(58232, .499, (1.15, 1, .75)), uranus=(25362, .488, (.75, 1, 1.05)), neptune=(24622, .442, (.7, 1, 1.15)))   # 반지름 km, V 기하 반사율(Mallama 외 2017), 색(임의)
def lambert(a): return (np.sin(a) + (np.pi - a)*np.cos(a)) / np.pi
def ball(x, y, r, s, albedo):
    """달. 어디나 똑같이 어두운 공으로 보고 Lommel-Seeliger 식으로 칠한다"""
    q = int(np.ceil(r + 2)); i0, j0 = int(np.floor(y)) - q, int(np.floor(x)) - q; n = 2*q + 1; ss = int(np.clip(24 / r, 3, 24)); a = (np.arange(n*ss) + .5)/ss; X, Y = np.meshgrid((a + j0 - x)/r, -(a + i0 - y)/r); z2 = 1 - X*X - Y*Y; z = np.sqrt(np.maximum(z2, 0)); m = np.clip(X*s[0] + Y*s[1] - z*s[2], 0, None)
    return i0, j0, np.where(z2 > 0, albedo * m / np.maximum(m + z, 1e-6), 0).reshape(n, ss, n, ss).mean((1, 3))

# ---------- 보이저가 찍은 사진 ----------
SPOT = {'004': (449.4, 288.6), '006': (301.1, 307.8), '007': (419.5, 391.2)}       # 지구가 찍힌 자리(줄, 칸). grzeskot/pale-blue-selfie 의 측정값
def raw(n):
    b = open(g.D.parent / f'voyager/055590.{n}.vic', 'rb').read(); L = int(re.search(rb'LBLSIZE=\s*(\d+)', b).group(1)); return np.frombuffer(b[L:L + 640000], 'u1').reshape(800, 800).astype(float)
def photos():
    """보라 필터 한 장(원본 값 그대로)과, 세 장을 지구 자리에 맞춰 겹친 색 사진(빨강←초록, 초록←파랑, 파랑←보라). ok: 셋이 다 있는 곳"""
    mono = np.clip((raw('004') - 9) / 21, 0, 1); ch = []
    for n in ('006', '007', '004'):
        x = raw(n); top = np.argmax(x.mean(1) > 3); m = median_filter(x, 11); x = np.where(x < m - 3.5, m, x)      # 눈금 점과 끊긴 줄은 둘레의 값으로
        x[:top + 2] = np.nan; dy, dx = (int(round(SPOT['004'][k] - SPOT[n][k])) for k in (0, 1)); y = np.full((1200, 1200), np.nan); y[200+dy:1000+dy, 200+dx:1000+dx] = x; y = y[200:1000, 200:1000]; ch.append((y - np.nanmedian(y) + 7) / 20)
    c = np.stack(ch, -1); return np.repeat(mono[..., None], 3, -1), np.clip(np.nan_to_num(c), 0, 1), ~np.isnan(c).any(-1)
def cover(n, s, off):
    """화면 화소마다 사진 화소를 얼마나 덮는지(넓이로 정확히). off: 사진 0번 화소의 왼쪽 끝이 놓이는 화면 자리"""
    a = (np.arange(n) - off) / s; k = np.arange(800); return np.clip(np.minimum(a[:, None] + 1/s, k + 1) - np.maximum(a[:, None], k), 0, None) * s

# ---------- 화면 ----------
FONT = '/System/Library/Fonts/AppleSDGothicNeo.ttc'
def man(v):
    """유효 숫자 네 자리, 억·만으로 끊어 적는다"""
    v = float(f'{v:.4g}'); a, b, c = int(v // 1e8), int(v % 1e8 // 1e4), int(round(v % 1e4)); return ' '.join(x for x in (f'{a}억' if a else '', f'{b:,}만' if b else '', f'{c:,}' if c else '') if x) + ' km'
def light(s):
    if s < 60: return f'{s:.2f}초' if s < 10 else f'{s:.0f}초'
    return f'{int(s//60)}분 {int(s%60)}초' if s < 3600 else f'{int(s//3600)}시간 {int(s%3600//60)}분'
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent)); import captions
WORDS = captions.load('pale-blue-dot')                                  # 자막은 index.html 의 문장
def text(im, t, d):
    W, H = im.size; k = H / 1080; L = Image.new('RGBA', im.size, (0, 0, 0, 0)); D = ImageDraw.Draw(L); x = int(64*k)
    def put(y, s, z, a, **kw):
        D.text((x, y), s, font=ImageFont.truetype(FONT, max(int(z*k), 7), index=2), fill=(236, 236, 232, int(255*a)), stroke_width=max(int(2.4*k), 1), stroke_fill=(0, 0, 0, int(190*a)), spacing=int(12*k), **kw)
    a = span(t, .3, 1.2); put(H - 122*k, '지구까지 ' + man(d - g.RE), 32, .92*a); put(H - 78*k, '빛이 걸리는 시간 ' + light((d - g.RE) / g.C), 26, .75*a)
    for p, q, s in WORDS:
        a = span(t, p, p + .7) * (1 - span(t, q - .7, q))
        if a > 0: put(64*k, '\n'.join(s), 34, .92*a)
    a = span(t, T['photo'] + .8, T['photo'] + 1.6)
    if a > 0: D.text((W - x, H - 44*k), '실제 사진  NASA/JPL-Caltech', font=ImageFont.truetype(FONT, max(int(26*k), 7), index=2), fill=(236, 236, 232, int(220*a)), stroke_width=max(int(2.4*k), 1), stroke_fill=(0, 0, 0, int(190*a)), anchor='rs')
    return Image.alpha_composite(im.convert('RGBA'), L).convert('RGB')

def render(t, W=1920, H=1080, words=True):
    k = H / 1080; d, f = dist(t), focal(t) * k; vis = 1 - span(t, T['photo'], T['photo'] + 1.6); own = 1 - span(t, T['out'] - .6, T['out'] + .8)      # vis: 계산한 하늘, own: 계산한 지구와 달
    s = .8 * max(k, .7); r = f * g.RE / d; tot, cen = far(); buf = np.zeros((H, W, 3)); full = .30
    q = tot.mean() * r*r / (2*np.pi*s*s + tot.mean() / full * r*r) / full                                  # 지구의 밝기가 큰 원반일 때의 몇 배로 보이는가
    E = 3. / q * (1 + .8*(1 - q)) * 10**(-.95*span(np.log10(d), 8.2, 9.7)*(1 - span(t, T['zoom'], T['zoom'] + 5))); S0 = np.pi * f * f                                                    # 노출: 지구가 늘 비슷한 밝기로 보이게(점일 때 조금 더 밝게, 태양계 바깥에서는 별이 화면을 덮지 않게 9분의 1로). S0: 지구에 닿는 햇빛과 같은 세기의 점광원이 내는 화소 값의 합
    if vis > 0:
        P, fl = STAR; X = P[:, 0]/P[:, 2]*f; Y = P[:, 1]/P[:, 2]*f; k2 = (np.abs(X) < W/2 + 8) & (np.abs(Y) < H/2 + 8) & (fl[:, 1]*S0*E > .004); splat(buf, W/2 + X[k2], H/2 - Y[k2], fl[k2] * S0, s); k3 = k2 & (fl[:, 1]*S0*E > 4); splat(buf, W/2 + X[k3], H/2 - Y[k3], fl[k3] * S0 * .06, 2.4*s)      # 밝은 별은 조금 크게 번진다
        for n, (R, p, col) in MAGS.items():
            v = g.seen(n, d); p3 = g.CAM @ (v - g.U*d); sv = g.SUN - v
            if p3[2] <= 0 or abs(p3[0]/p3[2]*f) > W/2 + 20 or abs(p3[1]/p3[2]*f) > H/2 + 20: continue
            a = np.arccos(np.clip(g.unit(sv) @ g.unit(g.U*d - v), -1, 1)); splat(buf, W/2 + p3[0]/p3[2]*f, H/2 - p3[1]/p3[2]*f, np.array(col) * p*lambert(a)*(R/np.linalg.norm(p3)*g.AU/np.linalg.norm(sv))**2 * S0, s)
    if own > 0:
        v = g.seen('moon', d); p3 = g.CAM @ (v - g.U*d)
        if p3[2] > 0 and abs(p3[0]/p3[2]*f) < W/2 + 60 and abs(p3[1]/p3[2]*f) < H/2 + 60:
            x, y = W/2 + p3[0]/p3[2]*f, H/2 - p3[1]/p3[2]*f; mr = g.RM * f / np.linalg.norm(p3); sm = g.CAM @ g.unit(g.SUN - v); w = smooth(mr - 1)
            if w > 0:
                i0, j0, m = ball(x, y, mr, sm, .24); m = gaussian_filter(np.pad(m, 4), s*.7); i0 -= 4; j0 -= 4; a0, a1, b0, b1 = max(i0, 0), min(i0 + m.shape[0], H), max(j0, 0), min(j0 + m.shape[1], W)
                if a1 > a0 and b1 > b0: buf[a0:a1, b0:b1] += w * m[a0-i0:a1-i0, b0-j0:b1-j0, None]
            if w < 1: h = np.hypot(sm[0], sm[1]); splat(buf, x + .45*mr*sm[0]/h, y - .45*mr*sm[1]/h, np.ones(3) * MOON*mr*mr*(1 - w), float(np.hypot(s, mr*.4)))
        w = smooth((r - 1.2) / 1.8)
        if w > 0:
            box, o, tr = disk(W, H, f, d); z = s * smooth((60 - r) / 40)
            if z > .05: o = gaussian_filter(o, (z, z, 0))
            buf[box] = buf[box] * (1 - w*(1 - tr)) + w*o
        if w < 1: splat(buf, W/2 + cen[0]*r, H/2 - cen[1]*r, tot * r*r*(1 - w), float(np.hypot(s, r*.42)))
    x = buf * E
    if vis > 0:                                                                                                # 태양: 방향·거리·크기는 계산, 눈부심의 모양은 임의
        p3 = g.CAM @ (g.seen('sun', d) - g.U*d); D3 = np.linalg.norm(p3)
        if p3[2] > 0:
            sx, sy = W/2 + p3[0]/p3[2]*f, H/2 - p3[1]/p3[2]*f; rs = max(695700*f/D3, 1.3*k); rg = 46*k*(g.AU/D3)**.5
            if abs(sx - W/2) < W/2 + 40*rg + rs and abs(sy - H/2) < H/2 + 40*rg + rs:
                Y, X = np.ogrid[:H, :W]; e = np.maximum(np.hypot(X + .5 - sx, Y + .5 - sy) - rs, 0); x += (8*np.exp(-e**2/(2*s*s)) + 2.2*(rg/(e + rg))**3.2)[..., None] * np.array([1, .97, .9])
    y = 1 - np.exp(-x); out = np.where(y < .0031308, 12.92*y, 1.055*np.maximum(y, 1e-9)**(1/2.4) - .055)
    if t > T['near'] - 1.5:                                                                                    # 보이저의 화소와 사진
        m = float(ramp((t - T['out']) / (T['full'] - T['out']), .25)); z = S1 * (S2/S1)**m * k; line, samp = SPOT['004']; C0 = (478., 349.)       # 끝에는 세 장이 다 있는 곳의 한가운데가 화면 가운데
        ox = W/2 - (samp + .5)*z + m*(samp + .5 - C0[1])*S2*k; oy = H/2 - (line + .5)*z + m*(line + .5 - C0[0])*S2*k                                                    # 화소의 한가운데가 정수 자리. 당겨 볼 때는 지구가 화면 가운데
        if vis < 1:
            w = span(t, T['color'], T['color'] + 1.8); im = np.einsum('ij,jkc,lk->ilc', cover(H, z, oy), MONO*(1 - w) + COLOR*OK[..., None]*w, cover(W, z, ox), optimize=True); out = np.maximum(out*own, im*(1 - vis))
        grid = span(t, T['near'] - 1.5, T['near']) * (1 - span(t, T['out'] - 1, T['out'] + .3))
        if grid > 0:
            gx = ((np.arange(W) + .5 - ox) / z % 1) * z; gy = ((np.arange(H) + .5 - oy) / z % 1) * z; l = np.maximum((np.minimum(gx, z - gx) < .5)[None, :], (np.minimum(gy, z - gy) < .5)[:, None]); out = out + (.26*grid*l)[..., None] * (1 - out)
    out = out + (np.random.default_rng(int(t*FPS)).random((H, W, 1)) - .5) / 255; im = Image.fromarray((np.clip(out, 0, 1)*255 + .5).astype('u1'))
    return text(im, t, d) if words else im

STAR = stars(); MONO, COLOR, OK = photos(); MOON = ball(0, 0, 40, g.CAM @ g.unit(g.SUN - g.seen('moon', g.DIST)), .24)[2].sum() / 1600
if __name__ == '__main__':
    if sys.argv[1] == '한장': t0 = time.time(); render(float(sys.argv[2]), *[int(v) for v in sys.argv[4:]]).save(sys.argv[3]); print(round(time.time() - t0, 1), '초')
    else:
        O = pathlib.Path(sys.argv[1]); O.mkdir(parents=True, exist_ok=True); W, H = [int(v) for v in (sys.argv[2:4] or (1920, 1080))]; n, k = [int(v) for v in (sys.argv[4:6] or (1, 0))]
        for i in range(k, N, n):
            p = O / f'{i:04d}.jpg'
            if p.exists(): continue
            q = O / f'tmp{k}.jpg'; render(i / FPS, W, H).save(q, quality=96, subsampling=0); q.rename(p)
