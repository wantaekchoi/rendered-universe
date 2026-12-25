"""film.py 가 그린 장면에 회전 값을 적어 24fps MP4 로 묶는다. usage: assemble.py <장면 폴더> <나올 mp4>"""
import pathlib, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
src, out = pathlib.Path(sys.argv[1]), sys.argv[2]
fr = sorted(src.glob("[0-9]*.png"))
assert [int(p.stem) for p in fr] == list(range(len(fr))), "빠진 장면이 있다"
spin = lambda i: .998 * (1 - (1 - np.clip((i / 24 - 1.5) / 8.5, 0, 1)) ** 2.2)   # film.py 와 같은 식
w, h = Image.open(fr[0]).size
font = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", h // 28)
p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24", "-i", "-",
                      "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
for i, f in enumerate(fr):
    im = Image.open(f).convert("RGB")
    ImageDraw.Draw(im).text((h // 24, h - h // 14), f"회전 a = {spin(i):.3f}", font=font, fill=(215, 215, 215))
    p.stdin.write(im.tobytes())
p.stdin.close(); sys.exit(p.wait())
