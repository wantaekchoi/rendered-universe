"""보이저 편의 소리. 태양은 낮은 음 하나, 보이저 1호는 그 위의 음 하나. python sound.py <출력.wav>
14.5초까지와 25초까지: 보이저의 음높이가 그때의 속도를 따른다(목성에서 올라간다). 그 뒤: 두 음의 간격과 좌우 거리가 태양과 보이저 1호 사이의 거리를 따른다."""
import sys, wave, numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
import film as f, calc as c
SR = 48000; n = int(SR * f.END); t = np.arange(n) / SR; K = np.linspace(0, f.END, 2700); tt, r, v, _ = c.speed(); r = r / c.AU; T, D, _ = c.base()
def speed(s):
    if s < f.S2: return np.interp(f.when(s), tt, v)
    lr = np.log(r[0]) + (np.log(np.interp(c.TODAY, tt, r)) - np.log(r[0])) * f.smooth((s - f.S2 - 2.2) / 5.6); return v[min(np.searchsorted(r, np.exp(lr)), len(v) - 1)]
V = np.array([speed(min(s, f.S3)) for s in K]); far = np.array([np.interp(f.age(s), T, D) for s in K]) / D.max()
box = np.ones(24) / 24; up = lambda y: np.interp(t, K, np.convolve(np.pad(y, 12, 'edge'), box, 'same')[12:-12])
w = up(np.clip((K - f.S3 + .6) / 1.2, 0, 1)); V, far = up(V), up(far); hz = 110 * 2**(((1 - w) * 12 * np.log2(np.clip(V, 8, 45) / 10) / 2 + w * (7 + 5 * far)) / 12)      # 앞: 속도가 두 배면 반 옥타브 위. 뒤: 태양의 음에서 5도–8도 위
g = np.random.default_rng(4); x = np.zeros((n, 2))
def voice(hz, bright, gain, pan):
    ph = 2 * np.pi * np.cumsum(np.broadcast_to(hz, n)) / SR
    for ch, p in ((0, np.sqrt(1 - pan)), (1, np.sqrt(pan))):
        for h in range(1, 6): x[:, ch] += gain * p * np.sin(h * ph * (1 + (ch - .5) * .0016) + g.uniform(0, 6.28)) * h**-bright * (1 + .2 * np.sin(2 * np.pi * t / (5 + 2 * h) + ch))
voice(220., 1.6, .7, .5 - .3 * far * w); voice(110., 1.8, .6, np.full(n, .5)); voice(2 * hz, 1.3, .8, .5 + .35 * far * w)      # 작은 스피커에서도 들리는 높이
many = np.clip((t - f.S4) / 4, 0, 1)                                                      # 100번을 겹친 장면: 음도 여럿으로 번진다
for q in (277.18, 329.63, 415.3, 493.88): voice(q, 1.8, .35 * many, np.full(n, g.uniform(.25, .75)))
e = g.standard_normal((SR * 4, 2)) * np.exp(-np.arange(SR * 4) / SR / 1.2)[:, None]; e = sosfilt(butter(2, 4500, 'low', fs=SR, output='sos'), e, axis=0); wet = np.stack([fftconvolve(x[:, i], e[:, i])[:n] for i in (0, 1)], 1)
x = x / x.std() + .8 * wet / wet.std(); x *= (np.clip(t / 2.5, 0, 1) * np.clip((f.END - t) / 3.5, 0, 1))[:, None]; x *= .55 / np.abs(x).max()
print('속도에 따른 음', [round(float(hz[int(s * SR)]), 1) for s in (1, 4.3, 6.8, 11, 17, 20, 24)], '거리에 따른 음', [round(float(hz[int(s * SR)]), 1) for s in (27, 33, 38, 41)])
with wave.open(sys.argv[1], 'wb') as o: o.setnchannels(2); o.setsampwidth(2); o.setframerate(SR); o.writeframes((x * 32767).astype('<i2').tobytes())
