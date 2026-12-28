import time,torch,torch.nn as nn,numpy as np
d='mps'; B=48
def t(name,f,n=5):
    f(); torch.mps.synchronize(); s=time.time()
    for _ in range(n): f()
    torch.mps.synchronize(); print(f'{name:44s} {(time.time()-s)/n*1000:7.0f} ms',flush=True)
class Bl(nn.Module):
    def __init__(s,c,e,kt,kf,act):
        super().__init__(); s.t=nn.Conv2d(c,c,(kt,1),padding=(kt//2,0),groups=c); s.f=nn.Conv2d(c,c,(1,kf),padding=(0,kf//2),groups=c); s.n=nn.BatchNorm2d(c); s.a=nn.Conv2d(c,e*c,1); s.b=nn.Conv2d(e*c,c,1); s.act=act
    def forward(s,x): return x+s.b(s.act(s.a(s.n(s.t(x)+s.f(x)))))
class Res(nn.Module):
    def __init__(s,c,m):
        super().__init__(); s.a=nn.Conv2d(c,m,3,padding=1); s.n=nn.BatchNorm2d(m); s.b=nn.Conv2d(m,c,3,padding=1)
    def forward(s,x): return x+s.b(torch.relu(s.n(s.a(x))))
class Fq(nn.Module):      # dense mixing along pitch, shared over time and grouped channels
    def __init__(s,c):
        super().__init__(); s.n=nn.BatchNorm2d(c); s.w=nn.Linear(88,88); s.a=nn.Conv2d(c,c,1)
    def forward(s,x): return x+s.a(torch.relu(s.w(s.n(x))))
def run(m,shape,amp):
    m=m.to(d); x=torch.randn(shape,device=d)
    def f():
        with torch.autocast('mps',dtype=torch.float16,enabled=bool(amp)): y=m(x)
        y.float().square().mean().backward()
    return f
for amp in (0,1):
    for T in (172,86):
        t(f'dw block c104 e2 T{T} gelu amp{amp}',run(Bl(104,2,5,25,torch.nn.functional.gelu),(B,104,T,88),amp))
        t(f'dw block c104 e2 T{T} relu amp{amp}',run(Bl(104,2,5,25,torch.relu),(B,104,T,88),amp))
        t(f'res 3x3 c64 T{T} amp{amp}',run(Res(64,64),(B,64,T,88),amp))
        t(f'res 3x3 c96 T{T} amp{amp}',run(Res(96,96),(B,96,T,88),amp))
        t(f'pitch mix c96 T{T} amp{amp}',run(Fq(96),(B,96,T,88),amp))
    t(f'input conv 54->96 3x3 T172 amp{amp}',run(nn.Conv2d(54,96,3,padding=1),(B,54,172,88),amp))
