"""그린 장을 영상으로 묶는다. usage: assemble.py <장 폴더> <출력.mp4>"""
import pathlib, subprocess, sys
import film
src = pathlib.Path(sys.argv[1]); fr = sorted(src.glob('[0-9]*.jpg'))
assert [int(p.stem) for p in fr] == list(range(film.N)), '빠진 장이 있다'
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(film.FPS), '-i', src / '%04d.jpg', '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p', '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-aq-mode', '3',
                '-threads', '4', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', '-movflags', '+faststart', sys.argv[2]], check=True)
