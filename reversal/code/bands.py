"""Project both models onto identical frequency prefixes. No high-frequency test shift."""
from common import *
@torch.no_grad()
def main(reps=256):
    sets=models()
    torch.manual_seed(199142)
    Q=basis(64,64,'cosine');S=basis(16,16,'cosine')
    rows=[]
    for rep in range(reps):
        c,z,t,_,w=batch(64,64,1024)
        h=basis(1024,64,'cosine').T@z
        noise=torch.randn_like(h)*math.sqrt(2)
        for seed,f,g in sets:
            a=f(c,S@h[:,:16]);b=g(c,Q@h)
            for j in (0,1,2,4,8,12,16,24,32,48,64):
                v=torch.cat([h[:,:j],noise[:,j:]],1)
                ar=f(c,S@v[:,:16]) if j<16 else a
                br=g(c,Q@v) if j<64 else b
                delta=inner(br-ar,b+a-2*t)
                rows.append(dict(rep=rep,seed=seed,j=j,gap=float(delta),
                    norm=float(inner(br-ar,b-a)),short=float(inner(ar,a-2*t)+1),long=float(inner(br,b-2*t)+1)))
        if rep%32==31:print(rep,flush=True);store('bands',rows)
if __name__=='__main__':main()
