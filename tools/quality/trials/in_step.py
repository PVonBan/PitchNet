"""Trial: a moved voice's harmonics turned back in step the way the recording's are."""
import sys; sys.path[:0]=['/home/claude/pitchnet/tools/quality','/tmp']; import numpy as np
from scipy.signal import resample_poly
import vocal_quality as v
R=44100
def track(x):
    lag,vo,_,_=v.pitch(resample_poly(x,160,441)); return np.arange(len(lag))*441+1411,np.where(vo,16000/lag,0)
def step(out,src,strength=1.0,top=6000,N=2048,H=256,smooth=.05):
    to,fo=track(out); ts,fs=track(src); W=np.hanning(N+1)[:-1]; n=len(out); y=np.zeros(n+N); wt=np.zeros(n+N); keep=np.exp(-H/(smooth*R)); old=None; bh=R/N; A=np.linspace(-np.pi,np.pi,256,endpoint=False); grid=np.arange(100,top+400,50.); K=np.arange(N//2+1)
    def phases(x,c,f):
        s=np.zeros(N); a=c-N//2; i0,i1=max(0,a),min(len(x),a+N); s[i0-a:i1-a]=x[i0:i1]; X=np.fft.rfft(np.roll(s*W,-N//2)); h=np.arange(1,int(top/f)+1); q=h*f/bh; k=np.round(q).astype(int); return X,h,X[np.minimum(k,N//2)]
    def outline(Z,h):      # the linear part (where in the cycle we are) out; what is left belongs to the voice
        w=np.sqrt(abs(Z)); u=Z/(abs(Z)+1e-12); a=A[np.argmax(((w*u)[None]*np.exp(-1j*A[:,None]*h)).sum(1).real)]
        # fine
        for _ in range(3): r=u*np.exp(-1j*a*h); a+=np.sum(w*h*np.angle(r)*(abs(np.angle(r))<1.5))/max(1e-9,np.sum(w*h*h*(abs(np.angle(r))<1.5)))
        return a,u*np.exp(-1j*a*h),w
    for c in range(0,n+H,H):
        f1=np.interp(c,to,fo); f0=np.interp(c,ts,fs); near=lambda t,f:f[np.clip(np.searchsorted(t,c),1,len(t)-1)]>0 and f[np.clip(np.searchsorted(t,c)-1,0,len(t)-1)]>0
        s=np.zeros(N); a=c-N//2; i0,i1=max(0,a),min(n,a+N); s[i0-a:i1-a]=out[i0:i1]; X=np.fft.rfft(np.roll(s*W,-N//2))
        if f1>60 and f0>60 and near(to,fo) and near(ts,fs) and i1-i0==N and 2.6*bh<f1:
            _,hs,Zs=phases(src,c,f0); _,ho,Zo=phases(out,c,f1); as_,us,ws=outline(Zs,hs); ao,uo,wo=outline(Zo,ho)
            want=np.interp(ho*f1,hs*f0,(us*ws).real)+1j*np.interp(ho*f1,hs*f0,(us*ws).imag); have=uo*wo
            # both on a grid of frequencies, so they can be followed in time
            G=lambda z,h,f:np.interp(grid,h*f,z.real)+1j*np.interp(grid,h*f,z.imag)
            d=G(want/(abs(want)+1e-9)*np.conj(uo),ho,f1); old=d if old is None else keep*old+(1-keep)*d
            ang=np.angle(np.interp(ho*f1,grid,old.real)+1j*np.interp(ho*f1,grid,old.imag))*strength; ang-=np.sum(wo*ho*ang)/np.sum(wo*ho*ho)*ho   # no shift in time
            hz=K*bh; m=np.clip(np.round(hz/f1).astype(int),1,len(ho)); far=abs(hz-m*f1)/f1; amt=np.clip((.5-far)/.2,0,1)*np.clip((top-hz)/500,0,1)*(hz>.5*f1); X=X*np.exp(1j*ang[m-1]*amt)
        else: old=None
        z=np.roll(np.fft.irfft(X,N),N//2)*W; y[max(0,a):a+N][:]+=z[max(0,-a):][:len(y[max(0,a):a+N])]; wt[max(0,a):a+N]+=(W*W)[max(0,-a):][:len(wt[max(0,a):a+N])]
    return y[:n]/np.maximum(wt[:n],1e-3)
if __name__=='__main__':
    import vocal_compare as vc,warnings; warnings.filterwarnings('ignore')
    K=['pulse','breath_pulse','rough_high','rough','breath_off','outline','like_low','like_mid','like_high','flux','tremor']; print('%-26s'%'',*('%8s'%k[-8:] for k in K))
    for st in(-7,-3,3):
        for nm,kw in(('perfect',{}),('out of step',dict(order=1.5))):
            a=[];b=[]
            for i in(1,3,5,7): f,w,br=vc.BANK[i]; s=vc.voice(1,f,w,br,1); y=vc.voice(2**(st/12),f,w,br,2,**kw); a.append(vc.compare(s,y,R,st)); b.append(vc.compare(s,step(y,s),R,st))
            for t,q in(('before',a),('after',b)): print('%-26s'%f'{st:+d} {nm} {t}',*('%+8.2f'%np.median([z[k] for z in q]) for k in K))
