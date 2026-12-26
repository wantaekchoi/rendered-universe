"""영상에 깔 잔잔한 음악을 계산해서 만든다.  python sound.py <초> <출력.wav>"""
import sys, wave, numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
SR = 48000; T, out = float(sys.argv[1]), sys.argv[2]; n = int(SR * T); t = np.arange(n) / SR; g = np.random.default_rng(7)
def low(x, f): return sosfilt(butter(2, f, 'low', fs=SR, output='sos'), x, axis=0)
def wind():  # 낮은 바람 소리: 갈색 잡음을 아주 천천히 키웠다 줄인다
    x = sosfilt(butter(1, 30, 'low', fs=SR, output='sos'), g.standard_normal((n, 2)), axis=0); x = sosfilt(butter(2, 45, 'high', fs=SR, output='sos'), low(x, 420), axis=0)
    return x / x.std() * (1 + .25 * np.sin(2 * np.pi * t / 11 + np.array([[0], [1]])).T)
def pad():   # 긴 화음 넷이 겹치며 바뀐다. 높은 음은 약하게. 배음을 얹어 작은 스피커에서도 들린다
    x = np.zeros((n, 2)); step = 8.; chords = [(73.42, 110., 164.81, 220.), (65.41, 98., 164.81, 246.94), (87.31, 130.81, 174.61, 220.), (73.42, 110., 146.83, 220.)]
    for k in range(int(T / step) + 1):
        e = np.clip((t - k * step + 3) / 5, 0, 1) * np.clip(((k + 1) * step + 3 - t) / 6, 0, 1); e = np.sin(e * np.pi / 2)**2
        for i, f in enumerate(chords[k % 4]):
            for c in (0, 1):
                for d in (-.35, .35): x[:, c] += e / (1 + i * .4) * sum(np.sin(2 * np.pi * h * (2 * f + d * (1 + .3 * c)) * t + g.uniform(0, 6.28)) / h**1.4 for h in (1, 2, 3)) * (1 + .15 * np.sin(2 * np.pi * t / (7 + i) + c))
    r = g.standard_normal((int(SR * 3.5), 2)) * np.exp(-np.arange(int(SR * 3.5)) / SR / .9)[:, None]; r = low(r, 4500); w = np.stack([fftconvolve(x[:, c], r[:, c])[:n] for c in (0, 1)], 1)
    return x / x.std() + .9 * w / w.std()
x = pad() + .12 * wind(); x *= (np.clip(t / 3, 0, 1) * np.clip((T - t) / 4, 0, 1))[:, None]; x = x / np.abs(x).max() * .5
with wave.open(out, 'wb') as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((x * 32767).astype('<i2').tobytes())
