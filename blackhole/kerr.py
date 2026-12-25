"""회전하는 블랙홀(커)과 얇은 원반. 길이 단위 GM/c², 회전 a 는 0(안 돎)부터 1(한계)까지.
화면의 점마다 카메라에 닿은 빛을 거꾸로 따라간다. 미노 시간 λ 로 쓰면 u=1/r 과 x=cosθ 가 따로 풀린다
(r 을 그대로 쓰면 먼 곳의 큰 값에 끝자리가 뭉개져 그림자가 1% 작아진다):
  u'' = U'(u)/2,  U = (1+cu²)² - (1-2u+a²u²)Ku², c = a²-aL        x'' = -(Q+L²-a²)x - 2a²x³
  φ'  = L/(1-x²) - a + a(r²+a²-aL)/Δ            Δ = r²-2r+a², K = Q+(L-a)²
L 은 회전축 둘레의 각운동량, Q 는 카터 상수(둘 다 빛 에너지로 나눈 값). 원반은 원 궤도, 안쪽 끝은 가장 안쪽 안정 궤도(ISCO)
  python kerr.py   그림자의 크기를 이론값과 비교"""
import csv, gzip, math, os
import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree
RC = 40.

def isco(a):
    z1=1+(1-a*a)**(1/3)*((1+a)**(1/3)+(1-a)**(1/3)); z2=math.sqrt(3*a*a+z1*z1); return 3+z2-math.sqrt((3-z1)*(3+z1+2*z2))

@njit(fastmath=True)
def camera(a, ci, si, ex, ey, ez):
    """카메라 자리(RC, 기울기)의 돌지 않는 관측자. (ex,ey,ez) = 보는 방향의 φ, -θ(위), 안쪽 성분 → (L, Q, vr, vx)"""
    r=RC; D=r*r-2*r+a*a; rho2=r*r+a*a*ci*ci; S2=(r*r+a*a)**2-a*a*D*si*si; S=math.sqrt(S2); rho=math.sqrt(rho2); w=2*a*r/S2; pom=S*si/rho; al=rho*math.sqrt(D)/S
    nr, nth, nph = ez, ey, -ex   # 빛은 보는 방향의 반대로 온다
    E=al+w*pom*nph; L=pom*nph/E; pth=rho*nth/E; Q=pth*pth+ci*ci*(L*L/(si*si)-a*a); P=r*r+a*a-a*L
    return L, Q, math.sqrt(max(P*P-D*(Q+(L-a)**2),0.))*(1. if nr>0 else -1.), -si*pth, (1-w*L)/al

@njit(fastmath=True)
def turn(a, c, L, u, x): return L/max(1-x*x,1e-12)-a+a*(1+c*u*u)/(1-2*u+a*a*u*u)   # φ'

@njit(parallel=True, fastmath=True)
def trace(a, inc, W, H, f, rin, rout, eps):
    """점마다 (원반을 지난 자리 r·φ·L 세 번까지, 끝: 하늘의 x·φ 또는 삼켜짐)"""
    ci, si = math.cos(inc), math.sin(inc); rp=1+math.sqrt(1-a*a); hit=np.zeros((H,W,3,2),np.float32); LL=np.zeros((H,W),np.float32); cam=np.zeros((H,W),np.float32); end=np.full((H,W,2),9.,np.float32)
    for j in prange(H):
        for i in range(W):
            X=(i+.5-W/2)/f; Y=(H/2-j-.5)/f; n=math.sqrt(X*X+Y*Y+1); L,Q,vr,vx,g=camera(a,ci,si,X/n,Y/n,1/n); LL[j,i]=L; cam[j,i]=g
            K=Q+(L-a)**2; B=Q+L*L-a*a; c=a*a-a*L; u=1/RC; w=-vr*u*u; x=ci; ph=0.; k=0; h0=-eps*(.2 if abs(L)<.25 else 1.)/max(3.,.5*math.sqrt(K))   # 거꾸로 간다
            for step in range(20000):
                h=h0*(max(.0002,math.sqrt(max(1-x*x,0.))) if abs(x)>.9 else 1.); u0,x0,ph0,w0,v0=u,x,ph,w,vx
                a1=2*c*u+2*c*c*u**3-K*(u-3*u*u+2*a*a*u**3); b1=-B*x-2*a*a*x**3
                u2=u+h/2*w; p2=w+h/2*a1; x2=x+h/2*vx; q2=vx+h/2*b1; a2=2*c*u2+2*c*c*u2**3-K*(u2-3*u2*u2+2*a*a*u2**3); b2=-B*x2-2*a*a*x2**3
                u3=u+h/2*p2; p3=w+h/2*a2; x3=x+h/2*q2; q3=vx+h/2*b2; a3=2*c*u3+2*c*c*u3**3-K*(u3-3*u3*u3+2*a*a*u3**3); b3=-B*x3-2*a*a*x3**3
                u4=u+h*p3; p4=w+h*a3; x4=x+h*q3; q4=vx+h*b3; a4=2*c*u4+2*c*c*u4**3-K*(u4-3*u4*u4+2*a*a*u4**3); b4=-B*x4-2*a*a*x4**3
                u+=h/6*(w+2*p2+2*p3+p4); x+=h/6*(vx+2*q2+2*q3+q4); w+=h/6*(a1+2*a2+2*a3+a4); vx+=h/6*(b1+2*b2+2*b3+b4)
                if u>=.9992/rp: break   # 삼켜짐
                um=.5*(u0+u)+h/8*(w0-w); xm=.5*(x0+x)+h/8*(v0-vx); ph+=h/6*(turn(a,c,L,u0,x0)+4*turn(a,c,L,um,xm)+turn(a,c,L,u,x))   # 축 바로 위에서 φ 가 급히 돌아 가운데 값을 곡선으로 잡는다
                if x0*x<=0 and k<3 and x0!=x:
                    t=x0/(x0-x); q=1/max(u0+t*(u-u0),1e-9)
                    if rin<q<rout: hit[j,i,k,0]=q; hit[j,i,k,1]=ph0+t*(ph-ph0); k+=1
                if u<=0: t=u0/(u0-u); end[j,i,0]=x0+t*(x-x0); end[j,i,1]=ph0+t*(ph-ph0); break
    return hit, LL, cam, end

def bb(T):   # 온도(K)의 빛깔, 밝기는 따로
    T=np.clip(T,900,40000)/100; r=np.where(T<=66,255,329.7*np.clip(T-60,1e-3,None)**-.1332); g=np.where(T<=66,99.47*np.log(T)-161.12,288.1*np.clip(T-60,1e-3,None)**-.0755); bl=np.where(T>=66,255,np.where(T<=19,0,138.5*np.log(np.clip(T-10,1e-3,None))-305.04))
    return (np.clip(np.stack([r,g,bl],-1),0,255)/255)**2.2

def stars(limit=8.5):
    """진짜 별(HYG 목록, CC BY-SA 4.0): 방향·밝기·빛깔"""
    P,M,T=[],[],[]
    p=os.environ['HYG']
    with (gzip.open if p.endswith('.gz') else open)(p,'rt',encoding='utf8') as f:
        for q in csv.DictReader(f):
            m=float(q['mag'])
            if m>limit or q['proper']=='Sol': continue
            ra,de=float(q['ra'])*math.pi/12,math.radians(float(q['dec'])); bv=float(q['ci'] or .6); P.append((math.cos(de)*math.cos(ra),math.cos(de)*math.sin(ra),math.sin(de))); M.append(10**(-.4*m*.62)); T.append(4600*(1/(.92*bv+1.7)+1/(.92*bv+.62)))
    return np.array(P),np.array(M)[:,None]*bb(np.array(T))

def starlight(d, ok, S, f, k=3):
    """점마다 그 점이 보는 하늘 방향 d. 별은 점이므로 화면에서 늘 같은 크기로 찍고, 휘어진 만큼 밝아진다"""
    P,C=S; out=np.zeros(d.shape); jx,jy=np.gradient(d,axis=1),np.gradient(d,axis=0); a,b,c=(jx*jx).sum(-1),(jx*jy).sum(-1),(jy*jy).sum(-1); det=np.maximum(a*c-b*b,1e-30)
    dist,idx=cKDTree(P).query(d[ok],k=k,workers=4)
    for n in range(k):
        e=P[idx[:,n]]-d[ok]; p,q=(e*jx[ok]).sum(-1),(e*jy[ok]).sum(-1); A,B,G,D=a[ok],b[ok],c[ok],det[ok]; x,y=(G*p-B*q)/D,(A*q-B*p)/D
        near=(a[ok]+c[ok])<.02   # 하늘이 접히는 자리(이웃 점과 방향이 크게 다름)는 뺀다
        out[ok]+=(near*np.exp(-(x*x+y*y)/1.6)*np.minimum(1/(f*f*np.sqrt(D)),30))[:,None]*C[idx[:,n]]
    return out

def edges(a):
    """적도에서 본 그림자의 양 끝(이론): 적도 빛 고리의 L. 도는 쪽 / 거스르는 쪽"""
    if a==0: return math.sqrt(27),math.sqrt(27)
    o=[]
    for s in (1,-1): r=2*(1+math.cos(2/3*math.acos(-s*a))); o.append(abs((r*r*(3-r)-a*a*(r+1))/(a*(r-1))))
    return o

def test():
    for a in (0.,.6,.998):
        W=4001; hit,L,cam,end=trace(a,math.radians(89.999),W,1,.5*W/math.tan(math.radians(14)),1e9,1e9+1,.02); dark=np.where(end[0,:,0]>2)[0]; got=sorted((abs(L[0,dark[0]]),abs(L[0,dark[-1]]))); th=sorted(edges(a)); print('a=%.3f 그림자 양 끝 %.3f %.3f, 이론 %.3f %.3f, 안쪽 안정 궤도 %.3f'%(a,*got,*th,isco(a)))
        assert all(abs(x-y)<.007 for x,y in zip(got,th))
    assert abs(isco(0)-6)<1e-9 and abs(isco(.998)-1.237)<1e-3
    for a in (0.,.998):   # 축 위를 지나는 빛의 좌우에서 원반 무늬가 이어져야 한다(세로줄 방지)
        W=2560; hit=trace(a,math.radians(84.),W,1440,.5*W/math.tan(math.radians(26)),isco(a),17.,.045)[0]; p=np.unwrap(hit[190,1260:1300,0,1].astype(float)); assert np.abs(np.diff(p)).max()<math.radians(.1),np.degrees(np.abs(np.diff(p)).max())
    print('통과')

if __name__=='__main__': test()
