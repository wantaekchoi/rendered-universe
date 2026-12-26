"""앞 60초 뒤에 계산과 실제 사진을 나란히 놓는 10초와, 지구에서 멀어질수록 작아지는 소리를 붙인다.  python ending.py <출력.mp4> <앞 60초.mp4>"""
import subprocess, sys, pathlib, wave, tempfile, numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import butter, sosfilt, fftconvolve
import film as f
W, H, SEC = 1920, 1080, 10; tmp = pathlib.Path(tempfile.mkdtemp()); w, h = 860, 484; X0, Y0 = (70, 990), 290
photo = f.render(59.9, words=False); line, samp = f.SPOT['004']; ex, ey = W/2 + (samp + .5 - 349) * f.S2, H/2 + (line + .5 - 478) * f.S2
b = np.zeros((H, W, 3)); f.splat(b, ex, ey, np.ones((1, 3)) * 60, 2.2); calc = Image.fromarray((np.clip(1 - np.exp(-b), 0, 1) * 255).astype('u1'))
F = lambda s: ImageFont.truetype(f.FONT, s, index=2); side = Image.new('RGB', (W, H)); D = ImageDraw.Draw(side)
for x, im, name in zip(X0, (calc, photo), ('계산', '실제 사진')):
    side.paste(im.resize((w, h), Image.LANCZOS), (x, Y0)); D.rectangle((x - 1, Y0 - 1, x + w, Y0 + h), outline=(70, 72, 76)); px, py = x + ex * w / W, Y0 + ey * h / H; D.ellipse((px - 26, py - 26, px + 26, py + 26), outline=(236, 236, 232), width=2); D.text((px + 36, py - 16), '지구', font=F(28), fill=(236, 236, 232)); D.text((x + w / 2, Y0 + h + 44), name, font=F(38), fill=(236, 236, 232), anchor='mm')
D.multiline_text((W / 2, 160), '\n'.join(next(s for a, b, s in f.captions.load('pale-blue-dot') if a >= 60)), font=F(36), fill=(236, 236, 232), anchor='mm', align='center', spacing=14); D.text((X0[1] + w / 2, Y0 + h + 88), 'NASA/JPL-Caltech', font=F(24), fill=(150, 154, 160), anchor='mm');
last = f.render(59.97, words=False); p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '30', '-i', '-', '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p', '-c:v', 'libx264', '-crf', '18', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', str(tmp / 'e.mp4')], stdin=subprocess.PIPE)
for i in range(SEC * 30): a = float(f.smooth(i / 36)); p.stdin.write((side if a >= 1 else Image.blend(last, side, a)).tobytes())
p.stdin.close(); assert p.wait() == 0
SR = 48000; T = f.T['end'] + SEC; n = int(SR * T); t = np.arange(n) / SR; k = np.linspace(0, T, 2000); far = np.interp(t, k, [np.log(f.dist(min(x, 60)) / f.D0) / np.log(f.g.DIST / f.D0) for x in k]); g = np.random.default_rng(5)
def tones(fs):
    x = np.zeros((n, 2))
    for i, q in enumerate(fs):
        for c in (0, 1):
            for d in (-.3, .3): x[:, c] += sum(np.sin(2 * np.pi * h * (q + d) * t + g.uniform(0, 6.28)) / h**1.4 for h in (1, 2, 3)) / (1 + .3 * i) * (1 + .25 * np.sin(2 * np.pi * t / (9 + 2 * i) + 2 * c))
    return x / x.std()
warm, deep = tones((261.63, 392., 523.25, 659.26, 783.99)), tones((130.81, 196., 261.63)); back = np.clip((t - 43) / 14, 0, 1)
x = warm * (.75 * (1 - far)**1.3 + .45 * back**2)[:, None] + deep * (.35 + .1 * back)[:, None]      # 지구 곁은 따뜻한 화음, 멀어지면 낮은 음만. 사진이 나오면 화음이 돌아온다
r = g.standard_normal((SR * 4, 2)) * np.exp(-np.arange(SR * 4) / SR / 1.2)[:, None]; r = sosfilt(butter(2, 4500, 'low', fs=SR, output='sos'), r, axis=0); r /= np.sqrt((r**2).sum(0)); x = x + .7 * np.stack([fftconvolve(x[:, c], r[:, c])[:n] for c in (0, 1)], 1)
x *= (np.clip(t / 3, 0, 1) * np.clip((T - t) / 4, 0, 1))[:, None]; x = x / np.abs(x).max() * .5
with wave.open(str(tmp / 's.wav'), 'wb') as o: o.setnchannels(2); o.setsampwidth(2); o.setframerate(SR); o.writeframes((x * 32767).astype('<i2').tobytes())
(tmp / 'l.txt').write_text(f"file '{pathlib.Path(sys.argv[2]).resolve()}'\nfile '{tmp / 'e.mp4'}'\n"); subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(tmp / 'l.txt'), '-i', str(tmp / 's.wav'), '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11', '-ar', '48000', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', sys.argv[1]], check=True)
