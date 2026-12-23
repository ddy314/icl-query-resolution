"""Matched endpoint-only adaptation on two measurement laws."""
from spectral import *
def operator(r,m,kind):
    if kind=='cosine':return basis(m,m,'cosine')@basis(r,m,'cosine').T
    assert kind=='bins'
    return torch.eye(m,device=DEV).repeat_interleave(r//m,dim=1)/math.sqrt(r//m)
KINDS=('bins','cosine')
def adapt(seed,m,kind,count=2400):
    net=load(seed).train()
    op=operator(256,m,kind)
    opt=torch.optim.AdamW(net.parameters(),lr=.00019,weight_decay=.01,fused=DEV=='cuda',capturable=DEV=='cuda')
    torch.manual_seed(10407+seed)
    def step():
        c,z,t,_,_=batch(64,64,256)
        opt.zero_grad(set_to_none=True)
        q=op@z
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=DEV=='cuda'):
            loss=score(net(c,q),t).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return loss,z[0,0,0]
    audit=[]
    if DEV=='cuda':
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):loss,sample=step()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            loss,sample=step()
    for i in range(count):
        if DEV!='cuda':loss,sample=step()
        elif i>=5:graph.replay()
        if (i+1)%100==0:audit.append([i+1,float(loss.detach()),float(sample)])
    tag=kind+str(m)
    torch.save(net.state_dict(),WT/f'{tag}{seed}.pt')
    (OUT/f'{tag}{seed}.json').write_text(json.dumps(audit,indent=1)+'\n')
    print(tag,seed,audit[-1],flush=True)
@torch.no_grad()
def test(ms):
    rows=[]
    for m in ms:
        for seed in SEEDS:
            models={kind:load(seed,kind+str(m)) for kind in KINDS}
            torch.manual_seed(776183)
            for r in (256,1024):
                ops={kind:operator(r,m,kind) for kind in KINDS}
                for rep in range(64):
                    c,z,t,tr,w=batch(64,64,r,twin=True)
                    for method,op in ops.items():
                        q=op@z
                        for training,net in models.items():
                            p=net(c,q);b=net(swap(c),q)
                            rows.append(dict(m=m,seed=seed,r=r,rep=rep,training=training,method=method,
                              risk=avg(score(p,t)),swapped=avg(score(b,t)),counter=avg(score(b,tr))))
        save('adapt',rows)
if __name__=='__main__':
    ms=(16,64)
    for m in ms:
        for seed in SEEDS:
            for kind in KINDS:adapt(seed,m,kind)
    test(ms)
