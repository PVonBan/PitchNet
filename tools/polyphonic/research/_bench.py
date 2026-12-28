import time,torch,numpy as np,train_notenet as T
d='mps'; B=48
def t(name,f,n=4):
    f(); torch.mps.synchronize(); s=time.time()
    for _ in range(n): f()
    torch.mps.synchronize(); print(f'{name:28s} {(time.time()-s)/n*1000:7.0f} ms',flush=True)
net=T.NoteNet().to(d); x=torch.randn(B,1,T.WIN,device=d)*.1
with torch.no_grad():
    t('fine',lambda:net.fine(x)); t('fast',lambda:net.fast(x))
h=torch.randn(B,18,172,264,device=d); g=torch.randn(B,104,172,88,device=d)
def fb(m,z):
    y=m(z); y.square().mean().backward()
t('input convs f+b',lambda:fb(net.inp,h)); t('block f+b',lambda:fb(net.blocks[0],g))
t('dw time f+b',lambda:fb(net.blocks[0].t,g)); t('dw freq f+b',lambda:fb(net.blocks[0].f,g)); t('pw f+b',lambda:fb(net.blocks[0].a,g))
c=torch.nn.Conv2d(104,104,3,padding=1).to(d); t('plain 3x3 104 f+b',lambda:fb(c,g))
w=torch.randn(8192,1025,device=d); 
def spec():
    f=torch.nn.functional.pad(x[:,0],(4096,4096)).unfold(1,8192,256)[:,:172]
    return torch.fft.rfft(f)
t('8192 rfft frames',spec)
s=0
m=T.Material('/Users/'+__import__('getpass').getuser()+'/pitchnet-train/lib',5); m.setup(); r=np.random.default_rng(1); q=time.time(); [m.scene(r) for _ in range(20)]; print('scene ms',(time.time()-q)*50)
