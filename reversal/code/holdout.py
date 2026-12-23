"""Fresh pooled test of all precomputed crossover signs. One batch supplies a whole quadratic."""
from area import *
@torch.no_grad()
def test():
    assert (OUT/'forecast.csv').exists()
    sets=models()
    torch.manual_seed(12301645)
    M=basis(1024,64,'cosine').T/math.sqrt(2)
    Uk=basis(16,16,'cosine')*math.sqrt(2);Um=basis(64,64,'cosine')*math.sqrt(2)
    rows=[]
    for rep in range(128):
        c,z,t,_,w=batch(128,64,1024)
        x=M@z;s=Uk@x[:,:16];q=Um@x
        d=transported(x,estimate(c))
        for seed,f,g in sets:
            a=f(c,s);b=g(c,q)
            gap=risk(b,t)-risk(a,t)
            slope=2*inner(d,b-t);v=inner(d,d)
            assert abs(float(gap+slope+v-risk(b+d,t)+risk(a,t)))<2e-6
            rows.append(dict(rep=rep,seed=seed,**floats(dict(gap=gap,slope=slope,v=v,
                   short=risk(a,t),long=risk(b,t),adjusted=risk(b+d,t)))))
    store('holdout',rows)
if __name__=='__main__':test()
