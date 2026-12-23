"""A paired continuation experiment, independent of the area-correction test."""
from area import *
STAGES=(0,2400,4800,9600)
def file(seed,m,step):return WEIGHTS/f's{seed}_m{m}_u{step}.pt'
def retrieve(seed,m,step):
    if not step:return load(seed,'cosine'+str(m))
    net=Model()
    net.load_state_dict(torch.load(file(seed,m,step),map_location='cpu',weights_only=True))
    return net.to(DEV).eval()
def resume(seed,m):
    net=retrieve(seed,m,0).train()
    M=op(256,m)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00019,weight_decay=.01,fused=DEV=='cuda',capturable=DEV=='cuda')
    torch.manual_seed(43207+seed)
    def update():
        c,z,t,_,_=batch(64,64,256)
        q=M@z
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=DEV=='cuda'):
            loss=score(net(c,q),t).mean()
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        return loss.detach(),z[0,0,0]
    if DEV=='cuda':
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):loss,sample=update()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            loss,sample=update()
    trace=[]
    for step in range(1,STAGES[-1]+1):
        if DEV!='cuda':loss,sample=update()
        elif step>5:graph.replay()
        if step%200==0:trace.append([step,float(loss),float(sample)])
        if step in STAGES:
            torch.save(net.state_dict(),file(seed,m,step))
            print(seed,m,step,trace[-1],flush=True)
    (OUT/f'curve{seed}_{m}.json').write_text(json.dumps(trace,indent=1)+'\n')
@torch.no_grad()
def test(seed,reps=64):
    nets=[(j,retrieve(seed,16,j),retrieve(seed,64,j)) for j in STAGES]
    torch.manual_seed(4621346)
    data=[]
    M=basis(1024,64,'cosine')
    S,B=basis(16,16,'cosine')*math.sqrt(2),basis(64,64,'cosine')*math.sqrt(2)
    for rep in range(reps):
        w=tasks(64);c=torch.cat(pairs(w,64),2)
        x,y=pairs(w,1024)
        h=M.T@(x+y)/math.sqrt(2)
        hp=torch.cat([h[:,:16],torch.randn_like(h[:,16:])],1)
        dz=M@(hp-h)/math.sqrt(2);dw=torch.linalg.cross(w.expand_as(dz),dz)
        t=endpoint(x,y);tp=endpoint(x+dz-dw,y+dz+dw)
        d=transported(h,estimate(c));dp=transported(hp,estimate(c))
        for j,f,g in nets:
            a=f(c,S@h[:,:16]);b=g(c,B@h);bp=g(c,B@hp)
            r1=(risk(a,t)+risk(a,tp))/2;r2=(risk(b,t)+risk(bp,tp))/2
            delta=r2-r1
            V=risk(b,bp)/2;C=inner(b-bp,t-tp)/2
            J=inner(b-bp,d-dp)/2
            v=risk(d,dp)/2
            info=dict(short=r1,long=r2,gap=delta,V=V,C=C,high=V-2*C,low=delta-V+2*C,
                      J=J,v=v,corrected=(risk(b+d,t)+risk(bp+dp,tp))/2)
            data.append(dict(seed=seed,step=j,rep=rep,**floats(info)))
    store(f'long{seed}',data)
if __name__=='__main__':
    for seed in SIX:
        if '--test' not in sys.argv:
            for m in [16,64]:resume(seed,m)
        test(seed)
