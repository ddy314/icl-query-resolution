"""Ordinary pre-norm Transformer. The SO(3) operations below are used only for labels."""
import math, torch, json, time, argparse
from pathlib import Path
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
WT=ROOT/'weights'
OUT=ROOT/'results'
DEV='cuda' if torch.cuda.is_available() else 'cpu'
SEEDS=[61,103,251]
def tasks(bs):
    return .8*F.normalize(torch.randn(bs,1,3,device=DEV),dim=-1)*torch.rand(bs,1,1,device=DEV)**(1/3)
def pairs(w,n):
    x,z=torch.randn(2,len(w),n,3,device=DEV)
    s=(1-w.square().sum(-1,keepdim=True)).sqrt()
    y=torch.linalg.cross(w.expand_as(x),x)+s*z+w*(w*z).sum(-1,keepdim=True)/(1+s)
    return x,y
def skew(x):
    a,b,c=x.unbind(-1);z=a*0
    return torch.stack((z,-c,b,c,z,-a,-b,a,z),-1).reshape(*a.shape,3,3)
def rot(x):
    k=skew(x); v=x.norm(dim=-1)[...,None,None]/math.pi
    return torch.eye(3,device=x.device)+torch.sinc(v)*k+0.5*torch.sinc(.5*v)**2*(k@k)
def product(p):
    while p.shape[1]>1:p=p[:,::2]@p[:,1::2]
    return p[:,0]
def batch(bs,n,r,t=1.,twin=False):
    w=tasks(bs)
    a,b=pairs(w,n);x,y=pairs(w,r)
    u,v=rot(x*(t/r**.5)),rot(y*(t/r**.5))
    return torch.cat([a,b],2),x+y,product(u@v),product(v@u) if twin else None,w[:,0]
def swap(c):return c.roll(3,2)
def score(p,y):return (p.float()-y).square().sum((-1,-2))/3

class Block(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.ln=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2),nn.GELU(),nn.Linear(d*2,d))
        self.h=heads
    def forward(self,x):
        b,l,d=x.shape
        q,k,v=self.qkv(self.ln(x)).reshape(b,l,3,self.h,d//self.h).permute(2,0,3,1,4).unbind()
        z=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,l,d)
        x=x+self.out(z)
        return x+self.ff(x)

class Model(nn.Module):
    def __init__(self,d=64,layers=4,heads=4):
        super().__init__()
        self.read=nn.Parameter(torch.randn(1,1,d)*.45)
        self.demo=nn.Linear(6,d)
        self.query=nn.Linear(3,d)
        self.pos=nn.Linear(12,d,bias=False)
        self.blocks=nn.ModuleList([Block(d,heads) for _ in range(layers)])
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,9))
    def embed(self,c,z):
        t=(torch.arange(z.size(1),device=z.device)+.5)/z.size(1)
        phase=math.pi*t[:,None]*torch.arange(1,7,device=z.device)
        p=self.pos(torch.cat([phase.sin(),phase.cos()],1))
        return torch.cat([self.read.expand(len(z),1,-1),self.demo(c),self.query(z)+p],1)
    def run(self,x,start=0,end=None):
        for b in self.blocks[start:end]:x=b(x)
        return x
    def finish(self,x):
        return self.head(x[:,0]).reshape(-1,3,3)
    def forward(self,c,z):
        return self.finish(self.run(self.embed(c,z)))

def load(seed,key='base'):
    net=Model()
    net.load_state_dict(torch.load(WT/f'{key}{seed}.pt',map_location='cpu',weights_only=True))
    return net.to(DEV).eval()
def train(seed,key='base'):
    torch.manual_seed(seed)
    net=Model().to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,fused=DEV=='cuda',capturable=DEV=='cuda')
    vdata=[batch(128,64,64,twin=True) for _ in range(4)]
    print('parameters',sum(p.numel() for p in net.parameters()),flush=True)
    start=time.time()
    best=100.;step=0;curve=[]
    schedule=[(32,16,.35,900,.0012),(64,32,.65,1200,.00085),(64,64,1.,2800,.0006),(64,64,1.,1100,.00016)]
    if key=='nopos': net.pos.weight.data.zero_();net.pos.requires_grad_(False)
    for n,r,t,count,lr in schedule:
        for group in opt.param_groups:group['lr']=lr
        def update():
            c,z,y,_,_=batch(64,n,r,t)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=DEV=='cuda'):
                pred=net(c,z)
            loss=score(pred,y).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            return loss
        if DEV=='cuda':
            stream=torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5): loss=update()
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                loss=update()
        for j in range(count):
            if DEV=='cuda':
                if j>=5:graph.replay()
            else:loss=update()
            step+=1
            if step%200==0:
                with torch.no_grad():
                    v=[]
                    for c,z,y,yr,_ in vdata:
                        a=net(c,z)
                        b=net(swap(c),z)
                        v.append(torch.stack([score(a,y),score(b,y),score(b,yr),score(a-b,y-yr),score(y,yr)]))
                    vals=torch.cat(v,1).mean(1).tolist()
                    curve.append([step,loss.item()]+vals)
                    if vals[0]<best:
                        best=vals[0];choice=step
                        torch.save(net.state_dict(),WT/f'{key}{seed}.pt')
                if step%400==0 or step==200:print(key,seed,step,[round(x,5) for x in curve[-1][1:]],round(time.time()-start,1),flush=True)
        if DEV=='cuda': del graph
    (OUT/f'{key}{seed}.json').write_text(json.dumps(dict(schedule=schedule,seed=seed,key=key,choice=choice,curve=curve),indent=1)+'\n')
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--key',default='base')
    arg.add_argument('seeds',nargs='*',type=int)
    a=arg.parse_args()
    for seed in a.seeds or SEEDS:train(seed,a.key)
