"""Trial: the recording's fast level flicker (15 to 80 Hz) put back into a moved voice, low and high band apart."""
import sys; sys.path[:0]=['/home/claude/pitchnet/tools/quality','/tmp']; import numpy as np
from scipy.signal import resample_poly,butter,sosfiltfilt
import vocal_quality as v
R=44100
def track(x): lag,vo,_,_=v.pitch(resample_poly(x,160,441)); return np.arange(len(lag))*441+1411,np.where(vo,16000/lag,0)
def flick(out,src,lo=True,most=4.0):
    n=min(len(out),len(src)); out,src=out[:n].copy(),src[:n]; to,fo=track(out); ts,fs=track(src); m=min(len(fo),len(fs)); ok=(fo[:m]>0)&(fs[:m]>0); w=np.convolve(ok,np.ones(5)/5,'same')*ok; mask=np.interp(np.arange(n),to[:m],w)
    def level(y,f):        # over whole cycles of its own pitch, 64 samples apart
        q=np.cumsum(np.r_[0,y**2]); c=np.arange(0,n,64); L=R/np.maximum(60,np.interp(c,to[:m],np.where(f[:m]>0,f[:m],200))); g=lambda q,L:(np.interp(c+L/2,np.arange(n+1),q)-np.interp(c-L/2,np.arange(n+1),q))/L
        a=g(q,L); q2=np.cumsum(np.r_[0,np.interp(np.arange(n),c,a)]); return 10*np.log10(g(q2,L)+1e-10)
    bp=butter(2,[15,80],'band',fs=R/64,output='sos'); res=np.zeros(n); sp=butter(3,2000,'high',fs=R,output='sos'); H=lambda y:sosfiltfilt(sp,y)
    ho,hs=H(out),H(src)
    for a,b,use in((ho,hs,True),(out-ho,src-hs,lo)):
        if not use: res+=a; continue
        d=sosfiltfilt(bp,level(b,fs))-sosfiltfilt(bp,level(a,fo)); res+=a*10**(np.interp(np.arange(n),np.arange(0,n,64),np.clip(d,-most,most))*mask/20)
    return res
if __name__=='__main__':
    import vocal_compare as vc,warnings; warnings.filterwarnings('ignore'); K=['rough','rough_high','breath_off','outline','pulse','breath_pulse','like_low','like_mid','like_high','flux','tremor']; print('%-26s'%'',*('%8s'%k[-8:] for k in K))
    t=np.arange(4*R)/R; g=np.random.default_rng(5); fl=sosfiltfilt(butter(2,[18,65],'band',fs=R,output='sos'),g.standard_normal(4*R)); fl=10**(1.0*fl/fl.std()/20)
    for st in(-7,3,7):
        for nm,wob in(('flicker kept',fl),('flicker gone',1)):
            a=[];b=[]
            for i in(1,3,5,7): f,w,br=vc.BANK[i]; s=vc.voice(1,f,w,br,1)*fl; y=vc.voice(2**(st/12),f,w,br,2)*wob; a.append(vc.compare(s,y,R,st)); b.append(vc.compare(s,flick(y,s),R,st))
            for q,z in(('before',a),('after',b)): print('%-26s'%f'{st:+d} {nm} {q}',*('%+8.2f'%np.median([r[k] for r in z]) for k in K))
