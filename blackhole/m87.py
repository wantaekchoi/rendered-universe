"""M87 의 블랙홀을 지구에서 본 각도로 계산하고, 전파 망원경의 해상도로 흐려 실제 사진과 비교한다.
  python m87.py <출력 폴더>   sharp.npy(밝기), 고리 지름 출력
기울기 163도, 축의 방향 108도: Event Horizon Telescope 2019 논문 V(제트 17도, 회전축은 지구 반대쪽). 질량 65억 태양, 거리 5,500만 광년: ESO eso1907.
가정: 회전 0.94, 빛은 적도면의 얇은 가스에서만 나오고 세기는 r^-3. 실제 가스는 두께가 있다."""
import sys, math, pathlib, numpy as np
from scipy.ndimage import gaussian_filter, rotate, map_coordinates
import kerr
A, INC, N, HALF = .94, 163., 1200, 26.   # HALF: 화면 가운데서 끝까지, GM/c²
UAS = 6.5e9 * 1476.6 / (55e6 * 9.4607e15) * 180 / math.pi * 3.6e9   # GM/c² 하나의 겉보기 크기, 마이크로각초
def sharp():
    kerr.RC = 400.; f = N / 2 / (HALF / 400.); hit, L, end = kerr.trace(A, math.radians(INC), N, N, f, kerr.isco(A), 60., .02)
    r = hit[..., 0].astype(float); ok = r > 0; r = np.where(ok, r, 10.); l = L[..., None]
    g = np.sqrt(np.clip(1 - 3 / r + 2 * A / r**1.5, 0, None)) / (1 + A / r**1.5) / (1 - l / (r**1.5 + A))
    return (np.where(ok, g**4 * r**-3, 0)).sum(-1), end[..., 0] > 2
def ring(im, c=None):
    """밝기가 가장 센 고리의 반지름(화소). 중심도 찾는다"""
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False); H = im.shape[0]; q = np.arange(H * .1, H * .32, 1.); best = None
    for cy in np.arange(H * .42, H * .58, H * .01):
        for cx in np.arange(im.shape[1] / 2 - H * .08, im.shape[1] / 2 + H * .08, H * .01):
            v = map_coordinates(im, [cy + q[:, None] * np.sin(th), cx + q[:, None] * np.cos(th)], order=1); pk = q[v.argmax(0)]
            if best is None or pk.std() < best[0]: best = (pk.std(), cy, cx, pk.mean())
    return best
if __name__ == '__main__':
    out = pathlib.Path(sys.argv[1]); I, dark = sharp(); px = 2 * HALF / N * UAS; print('GM/c² =', round(UAS, 2), '마이크로각초, 그림자 지름', round(2 * math.sqrt(dark.sum() / math.pi) * 2 * HALF / N, 2), 'GM/c² (이론: 축 쪽에서 볼 때 9.66–10.39)')
    I = np.clip(rotate(I, 108, reshape=False, order=1), 0, None); np.save(out / 'sharp.npy', I); s = 20 / 2.3548 / px; b = gaussian_filter(I, s); e = ring(b); print('계산한 고리 지름', round(2 * e[3] * px, 1), '마이크로각초, 관측 42±3')
