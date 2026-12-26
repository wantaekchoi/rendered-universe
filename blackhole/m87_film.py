"""블랙홀 영상 뒤에 붙는 장면: 계산한 M87 → 망원경만큼 흐림 → 2019년 실제 사진과 나란히.
  python m87_film.py <m87.py 의 출력 폴더> <사진 jpg> <앞 영상 mp4> <출력 mp4>"""
import sys, math, subprocess, pathlib, numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw, ImageFont
import m87
d, photo, first, out = sys.argv[1:5]; W, H, FPS, SEC = 1280, 720, 24, 15; I = np.load(pathlib.Path(d) / 'sharp.npy'); N = m87.N; px = 2 * m87.HALF / N * m87.UAS
Image.MAX_IMAGE_PIXELS = None; ph = Image.open(photo).convert('RGB'); K = ph.height / 720; r = 82.4 * K; cx, cy = 618 * K, 331.2 * K
S = 500
scale = 82.4 * K / 21.      # 사진의 화소/마이크로각초: 관측한 고리 지름 42 에 맞춤
half = N / 2 * px * .92     # 화면에 담는 반너비, 마이크로각초
c = half * scale; ph = ph.crop((int(cx - c), int(cy - c), int(cx + c), int(cy + c))).resize((S, S), Image.LANCZOS)
def color(z):
    x = np.clip(z, 0, 1)[..., None]; return Image.fromarray((np.clip(np.concatenate([2 * x, 2 * x - .5, 2 * x - 1], -1), 0, 1) * 255).astype('u1'))
def ours(s):
    b = gaussian_filter(I, s / 2.3548 / px) if s > .3 else I; top = np.percentile(b, 99.7) if s < 8 else b.max(); k = int(N * .04); return color((b / top)[k:N - k, k:N - k]).resize((S, S), Image.LANCZOS)
F = lambda s: ImageFont.truetype('/System/Library/Fonts/AppleSDGothicNeo.ttc', s); sm = lambda a, b, t: (lambda x: x * x * (3 - 2 * x))(min(max((t - a) / (b - a), 0), 1)); cache = {}
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); import captions
CAPS = captions.load('blackhole'); show = lambda a, b, t: sm(a, a + .5, t) * (1 - sm(b - .5, b, t)) if b < 27 else sm(a, a + .5, t); INK = (238, 238, 232)
def words(g, t, center):
    L = Image.new('RGBA', g.size); D = ImageDraw.Draw(L)
    for a, b, s in CAPS:
        if a <= t < b or b == 27 and t >= a: D.text((W / 2, 62) if center else (43, 60), '\n'.join(s), fill=INK + (int(255 * show(a, b, t)),), font=F(25), anchor='mm' if center else 'la', align='center' if center else 'left', spacing=9, stroke_width=2, stroke_fill=(0, 0, 0, int(190 * show(a, b, t))))
    return Image.alpha_composite(g.convert('RGBA'), L).convert('RGB')
src = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', first, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
n = 0
while len(b := src.stdout.read(W * H * 3)) == W * H * 3: p.stdin.write(words(Image.frombytes('RGB', (W, H), b), n / FPS, False).tobytes()); n += 1
assert n == 12 * FPS, n
for i in range(FPS * SEC):
    t = i / FPS; g = Image.new('RGB', (W, H)); s = round(20 * sm(4, 7, t), 1); im = cache.get(s) or ours(s); cache[s] = im; m = sm(7.6, 9, t); x = int((W - S) / 2 * (1 - m) + 100 * m); fade = sm(0, .8, t)
    g.paste(Image.blend(Image.new('RGB', (S, S)), im, fade), (x, 120)); a = sm(8.6, 9.8, t); D = ImageDraw.Draw(g)
    if a > 0: g.paste(Image.blend(Image.new('RGB', (S, S)), ph, a), (W - 100 - S, 120))
    D.text((x + S / 2, 650), '계산', fill=tuple(int(v * fade) for v in INK), font=F(26), anchor='mm')
    if t > 9.2: D.text((W - 100 - S / 2, 650), '실제 사진', fill=INK, font=F(26), anchor='mm'); D.text((W - 100 - S / 2, 686), 'EHT Collaboration, CC BY 4.0', fill=(150, 154, 160), font=F(17), anchor='mm')
    if i == FPS * 14: g.save(pathlib.Path(d) / 'm87-새그림.jpg', quality=90)
    p.stdin.write(words(g, 12 + t, True).tobytes())
p.stdin.close(); assert p.wait() == 0
