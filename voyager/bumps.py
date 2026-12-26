"""은하에 막대와 생겼다 사라지는 나선팔을 넣으면 태양과 보이저 1호가 언제 다시 만나는지 계산한다. usage: bumps.py [횟수=400]
막대와 나선팔의 값은 Webb 등 2020 표 2, 나선팔을 만드는 식은 Hunt 등 2019 식 13과 14"""
import sys, numpy as np
from multiprocessing import Pool
import astropy.units as u, calc as c
from galpy.potential import DehnenBarPotential as Bar, SpiralArmsPotential as Arm, CorotatingRotationWrapperPotential as Wind, GaussianAmplitudeWrapperPotential as Fade
K = dict(ro=c.R0, vo=c.V0); G = c.GYR; T = 5.
def pot(w, phi, amp, pa):
    out = list(c.POT)
    if w: out.append(Bar(Af=645.3 * u.km**2 / u.s**2, rb=5 / c.R0, omegab=w * c.R0 / c.V0, barphi=np.radians(phi), tform=-1e4, tsteady=1., **K))
    if amp:
        for i, a in enumerate(pa):      # 0.46 Gyr 마다 하나씩, 수명 0.46 Gyr = 폭의 5.6배
            t0 = (i - .5) * .46 / G; out.append(Fade(pot=Wind(pot=Arm(amp=.13 * amp * u.Msun / u.pc**3, N=2, alpha=np.radians(25), phi_ref=np.radians(25), Rs=.3, H=.125, **K), vpo=1., beta=0., to=t0, pa=a), to=t0, sigma=.46 / 5.6 / G))
    return out
def one(p, n=20001):
    """둘이 은하의 같은 쪽에 다시 모이는 때(억 년, 50억 년 안에 없으면 nan), 처음 멀어졌다 돌아온 뒤로 가장 가까운 거리(광년)"""
    o, t = c.pair(n=n, pot=p, T=T); x = c.xyz(o, t); s = np.linspace(0, T * 10, n); near = c.nearest3(s, x)[1]
    a = np.unwrap(np.arctan2(x[0, 1], x[0, 0])) - np.unwrap(np.arctan2(x[1, 1], x[1, 0])); far = np.where(abs(a) > np.pi)[0]
    if not len(far): return np.nan, near      # 반대쪽까지도 벌어지지 않았다
    b = a[far[0]:] * np.sign(a[far[0]]); k = np.where((b >= 2 * np.pi) | (b <= 0))[0]; return s[far[0] + k[0]] if len(k) else np.nan, near
def job(q): return one(pot(q[0], q[1], 1, q[2]))
def many(n):
    q = []
    for seed in (13, 14): R = np.random.default_rng(seed); q += [(R.uniform(33, 42), R.uniform(20, 30), R.uniform(0, 2 * np.pi, 13)) for _ in range(n // 2)]
    with Pool(4) as p: return np.array(p.map(job, q))
if __name__ == '__main__':
    r = many(int((sys.argv[1:] or [400])[0])); a, d = r.T; share = lambda k: f'{k.mean():.1%}'
    print(f'{len(r)}번 가운데 다시 모이는 때가 36억 년 전 {share(a < 36)}, 36억~46억 년 {share((a >= 36) & (a <= 46))}, 46억~50억 년 {share(a > 46)}, 50억 년 안에 없음 {share(np.isnan(a))}')
    print(f'가장 가까운 거리: 가운데 값 {np.median(d):,.0f}광년, 가장 작은 값 {d.min():,.0f}광년')
