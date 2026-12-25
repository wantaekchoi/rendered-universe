"""JPL Horizons 답을 data/ 에 받는다. 이미 있으면 건너뛴다. usage: fetch.py  (보이저 1호는 하루 간격, 행성은 열흘 간격)"""
import pathlib, subprocess, urllib.parse, certifi
D = pathlib.Path(__file__).parent / 'data'; D.mkdir(exist_ok=True)
P = dict(format='text', MAKE_EPHEM='YES', CSV_FORMAT='YES', EPHEM_TYPE='VECTORS', CENTER='500@10', REF_PLANE='FRAME', REF_SYSTEM='ICRF', OUT_UNITS='KM-S', VEC_TABLE='2', VEC_CORR='NONE', TIME_TYPE='TDB')
def horizons(**p): return 'https://ssd.jpl.nasa.gov/api/horizons.api?' + urllib.parse.urlencode({k: v if k == 'format' else f"'{v}'" for k, v in (P | p).items()})
F = dict(voyager=horizons(COMMAND=-31, START_TIME='1977-09-06', STOP_TIME='2027-12-31', STEP_SIZE='1 d'))
# 토성의 한 바퀴(29.5년)가 다 그려지도록 행성도 같은 기간을 받는다
for n, i in dict(earth=399, jupiter=5, saturn=6).items(): F[n] = horizons(COMMAND=i, START_TIME='1977-09-06', STOP_TIME='2027-12-31', STEP_SIZE='1 d' if n == 'earth' else '10 d')
if __name__ == '__main__':
    for n, u in F.items():
        o = D / f'hz_{n}.txt'
        if o.exists(): continue
        t = subprocess.run(['curl', '-sSf', '--max-time', '120', '--cacert', certifi.where(), u], check=True, capture_output=True, text=True).stdout
        assert '$$SOE' in t, t[-800:]
        o.write_text(t); print(n, len(t))
