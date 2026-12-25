"""자료를 data/ 에 받는다. 이미 있으면 건너뛴다. usage: fetch.py  (별 목록, 구름, 지표, Horizons 답)"""
import pathlib, subprocess, urllib.parse
D = pathlib.Path(__file__).parent / 'data'; (D / 'gridsat').mkdir(parents=True, exist_ok=True)
F = {}
F['hyg.csv'] = 'https://raw.githubusercontent.com/astronexus/HYG-Database/main/hyg/CURRENT/hygdata_v41.csv'
F['bluemarble_feb.jpg'] = 'https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-base/february/world.200402.3x5400x2700.jpg'
for d in range(7, 22):
    n = f'GRIDSAT-B1.1990.02.{d:02d}.00.v02r01.nc'; F['gridsat/' + n] = 'https://noaa-cdr-gridsat-b1-pds.s3.amazonaws.com/data/1990/' + n

# 원본 화면의 SCET 와 빛이 떠난 시각(Horizons 답으로 다시 구해 test.py 에서 대조한다)
T_REC, T_EMIT = '1990-02-14 04:48:33.420', '1990-02-13 23:11:55.174'
def horizons(**p):
    p = dict(format='text', MAKE_EPHEM='YES', CSV_FORMAT='YES') | p
    return 'https://ssd.jpl.nasa.gov/api/horizons.api?' + urllib.parse.urlencode({k: v if k == 'format' else f"'{v}'" for k, v in p.items()})
BODIES = dict(sun=10, mercury=199, venus=299, earth=399, moon=301, mars=499, jupiter=5, saturn=6, uranus=7, neptune=8)
vec = dict(EPHEM_TYPE='VECTORS', CENTER='500@0', REF_PLANE='FRAME', REF_SYSTEM='ICRF', OUT_UNITS='KM-S', VEC_TABLE='2', VEC_CORR='NONE', TIME_TYPE='UT')
for n, i in BODIES.items(): F[f'hz_{n}.txt'] = horizons(COMMAND=i, TLIST=T_EMIT, **vec)
F['hz_voyager.txt'] = horizons(COMMAND=-31, TLIST=T_REC, **vec)
F['hz_observer.txt'] = horizons(COMMAND=399, CENTER='500@-31', EPHEM_TYPE='OBSERVER', TLIST=T_REC, TIME_TYPE='UT', QUANTITIES='1,9,10,13,14,15,20,21,23,24', ANG_FORMAT='DEG', EXTRA_PREC='YES')
F['hz_observer_moon.txt'] = horizons(COMMAND=301, CENTER='500@-31', EPHEM_TYPE='OBSERVER', TLIST=T_REC, TIME_TYPE='UT', QUANTITIES='1,9,13,20,24', ANG_FORMAT='DEG', EXTRA_PREC='YES')
if __name__ == '__main__':
    for n, u in F.items():
        p = D / n
        if p.exists(): continue
        q = p.with_name(p.name + '.part'); subprocess.run(['curl', '-sSfL', '-m', '300', '-o', q, u], check=True)   # 파이썬의 인증서 묶음에는 JPL 의 발급처가 없어 curl 을 쓴다
        q.rename(p); print(n, p.stat().st_size, flush=True)
