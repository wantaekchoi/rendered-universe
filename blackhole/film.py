"""회전하는 블랙홀 영상의 한 장. 빛의 길은 kerr.py 로 풀고(커 시공간), 가스의 무늬와 색은 IakOBiaN/black-hole(MIT) 의 것을 쓴다.
도플러와 중력에 따른 색·밝기 변화를 모두 넣는다(accurate).
  BLACKHOLE=<black-hole 폴더> HYG=<별 목록 파일> python film.py <a> <출력.png> [가로] [세로] [시각 M]
  BLACKHOLE=... HYG=... python film.py 영상 <장을 둘 폴더> [n k]   회전 0 → 0.998, 12초. 이미 그린 장은 건너뛴다. n 개로 나눠 돌릴 때 k 번째"""
import os, sys, math, pathlib, numpy as np
sys.path.append(os.environ['BLACKHOLE'])
import kerr, _bootstrap
from black_hole import postprocess, texture
from black_hole.disk import Disk
from black_hole.renderer import shade_kerr_scene
from black_hole.texture import debris_extent
from PIL import Image
INC, FOV, OUT, SS = 84., 58., 17., 3
bloom = postprocess.add_bloom

def frame(a, S, W=1280, H=720, t=0.):
    rin=kerr.isco(a); f=.5*W*SS/math.tan(math.radians(FOV/2)); hit,L,cam,end=kerr.trace(a,math.radians(INC),W*SS,H*SS,f,rin*.98,debris_extent(rin,OUT,.22),.045)
    n=(hit[...,0]>0).sum(-1); scene=dict(hits_r=hit[...,0].astype(float),hits_phi=hit[...,1].astype(float),n_hits=n,b=L.astype(float),r_cam=kerr.RC,theta_cam=math.radians(INC),max_hits=3,supersample=SS)
    ok=end[...,0]<2; x=np.clip(np.where(ok,end[...,0],0),-1,1); p=end[...,1]; s=np.sqrt(1-x*x); sky=kerr.starlight(np.stack([s*np.cos(p),s*np.sin(p),x],-1),ok,S,f)*STAR*SS*SS
    alphas.clear()
    def add(img, k):   # 가스를 뚫고 온 만큼의 별빛을 더해 같은 빛 번짐과 밝기 곡선을 거치게 한다
        T=np.ones(ok.shape)
        for q,al in enumerate(alphas): m=(n>q)&(T>1e-3); T[m]*=1-al
        return bloom(img+(sky*(T*ok)[...,None]).reshape(H,SS,W,SS,3).mean((1,3)),k)
    postprocess.add_bloom=add
    return Image.fromarray(shade_kerr_scene(scene,a,Disk(inner=rin,outer=OUT),mode='accurate',time=t))
STAR = 1.5
alphas = []

gas, CYCLE = texture.disk_material, 240.
def blended(r, phi, rin, rout, time=0., **kw):
    """안쪽이 더 빨리 돌아 무늬가 끝없이 감기므로, 두 벌을 반 주기 어긋나게 새로 시작하며 섞는다"""
    e=a=0.
    for n in (0,1):
        c=time/CYCLE+n*.5; w=1-abs(2*(c%1)-1); em,al=gas(r,phi+2.4*math.floor(c)+n,rin,rout,time=c%1*CYCLE,**kw); e=e+w*em*al; a=a+w*al
    alphas.append(a); return e/np.maximum(a,1e-9), a
texture.disk_material=blended

if __name__=='__main__':
    import time
    S=kerr.stars()
    if sys.argv[1]=='영상':
        O=pathlib.Path(sys.argv[2]); O.mkdir(parents=True,exist_ok=True)
        n,k=[int(v) for v in (sys.argv[3:5] or (1,0))]
        for i in range(k,288,n):
            p=O/f'{i:04d}.png'
            if p.exists(): continue
            x=min(max((i/24-1.5)/8.5,0),1); a=.998*(1-(1-x)**2.2); q=O/f'tmp{k}.png'   # 1.5초 머물고, 끝은 천천히
            frame(a,S,t=i*3.).save(q); q.rename(p)
    else:
        a=float(sys.argv[1]); W,H=[int(v) for v in (sys.argv[3:5] or (1280,720))]; t=time.time(); frame(a,S,W,H,float(sys.argv[5]) if len(sys.argv)>5 else 0.).save(sys.argv[2]); print(round(time.time()-t,1),'초')
