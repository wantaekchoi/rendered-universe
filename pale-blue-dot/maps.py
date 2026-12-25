"""지표색·바다·구름 지도를 만들어 data/maps.npz 에 둔다. 모든 지도는 2700×5400, 맨 위 북위 90도, 맨 왼쪽 서경 180도."""
import h5py, numpy as np, pathlib
import geom
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, distance_transform_edt
D = pathlib.Path(__file__).parent / 'data'; H, W = 2700, 5400
NAME = 'gridsat/GRIDSAT-B1.1990.02.{:02d}.00.v02r01.nc'

def grid(day, name='irwin_cdr'):
    """그날 00시(UTC) 11 µm 밝기 온도(K). name='vschn' 이면 가시광 반사율. 관측이 없으면 NaN"""
    with h5py.File(D / NAME.format(day)) as f:
        v = f[name]; a = v[0]; x = np.where(a == v.attrs['_FillValue'][0], np.nan, a * v.attrs['scale_factor'][0] + v.attrs['add_offset'][0]).astype('f4')
        lat, lon = f['lat'][:], f['lon'][:]
    assert lat[0] < lat[-1] and lon[0] < lon[-1]          # 남→북, 서→동
    return x, lat, lon

def linear(s): return np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)

def build():
    im = np.asarray(Image.open(D / 'bluemarble_feb.jpg').convert('RGB'), 'f4') / 255; assert im.shape == (H, W, 3)
    surf = linear(im).astype('f4'); lum = surf.mean(-1)
    sea = np.clip((im[..., 2] - im[..., :2].max(-1) - .015) / .02, 0, 1) * np.clip((.12 - lum) / .06, 0, 1)
    days = [grid(d) for d in range(7, 22)]; now, lat, lon = days[7]
    # 맑은 하늘의 온도: 같은 시각 보름치에서 둘째로 따뜻한 값(잡음 한 번은 버린다). 바다는 넓게, 육지는 좁게 고른다
    st = np.stack([d[0] for d in days]); st[np.isnan(st)] = 0; clear = np.partition(st, -2, 0)[-2]; del st
    ok = clear > 200; clear = gaussian_filter(np.where(ok, clear, 0), 3) / np.maximum(gaussian_filter(ok.astype('f4'), 3), 1e-3)
    seen = ~np.isnan(now)
    near = distance_transform_edt(~seen, return_indices=True)       # 한두 줄 빠진 곳은 가까운 값으로
    now = np.where(near[0] < 4, now[tuple(near[1])], np.nan); hole = np.isnan(now)
    op = np.clip((clear - np.where(hole, 300, now) - 4) / 38, 0, 1); op = np.where(hole, 0, op)
    w = 1 - np.clip(gaussian_filter(hole.astype('f4'), 6) * 2, 0, 1); op *= w      # 관측이 빈 곳은 구름 없이, 가장자리는 부드럽게
    y = (90 - (np.arange(H) + .5) * 180 / H - lat[0]) / (lat[1] - lat[0]); x = (-180 + (np.arange(W) + .5) * 360 / W - lon[0]) / (lon[1] - lon[0])
    Y, X = np.meshgrid(y, x, indexing='ij'); edge = np.clip(np.minimum(Y, len(lat) - 1 - Y) / 25, 0, 1)
    cloud = map_coordinates(op, [Y, X], order=1, mode='nearest') * edge
    # 해가 뜬 곳: 같은 파일의 가시광 반사율(히마와리 4호와 GOES-7)을 해의 높이로 나눠 구름의 밝기를 직접 쓴다. 해가 낮은 곳은 위의 온도
    vis = np.nan_to_num(map_coordinates(np.nan_to_num(grid(14, 'vschn')[0], nan=0), [Y, X], order=1, mode='nearest'))
    la, lo = np.radians(90 - (np.arange(H) + .5) * 180 / H)[:, None], np.radians(-180 + (np.arange(W) + .5) * 360 / W)[None]
    s = geom.earth_matrix(2447936.5) @ geom.SUNDIR   # 48분 동안 해의 적경 변화(0.03도)는 무시
    mu = np.cos(la) * np.cos(lo) * s[0] + np.cos(la) * np.sin(lo) * s[1] + np.sin(la) * s[2]
    k = np.clip((mu - .12) / .2, 0, 1) * (vis > .004) * edge; 
    P = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la) * np.ones_like(lo)], -1)
    for so in (140.15, -107.63):                                    # 바다에 비친 햇빛을 구름으로 잘못 보지 않게, 위성에서 반사가 보이는 곳은 온도로
        q = 6.61 * np.array([np.cos(np.radians(so)), np.sin(np.radians(so)), 0]) - P; q /= np.linalg.norm(q, axis=-1, keepdims=True)
        h = q + s; h /= np.linalg.norm(h, axis=-1, keepdims=True); up = (q * P).sum(-1)
        k *= np.where((np.abs((np.degrees(lo) - so + 180) % 360 - 180) < 57) & (up > .05), 1 - np.clip(((h * P).sum(-1) - .93) / .05, 0, 1) * (sea > .5), 1)
    k = gaussian_filter(k, 3)
    opv = np.clip((vis / np.maximum(mu, .12) - .07 - .8 * lum) / (.72 - .8 * np.minimum(lum, .5)), 0, 1)
    cloud = k * opv + (1 - k) * cloud
    np.savez(D / 'maps.npz', surf=surf.astype('f2'), sea=sea.astype('f2'), cloud=cloud.astype('f2'))
    print('관측이 빈 넓이(위도 70도 안) %.1f%%' % (100 * np.average(hole.mean(1), weights=np.cos(np.radians(lat)))))
    g = np.clip(surf * (1 - cloud[..., None]) + .8 * cloud[..., None], 0, 1)[::3, ::3] ** (1 / 2.2)
    Image.fromarray((g * 255).astype('u1')).save(D / 'maps.jpg')
if __name__ == '__main__': build()
