"""Independent confirmation of the 16 versus 64 nested-cosine comparison."""
from adapt import *
from model import train
NEW=[419,701,953]
@torch.no_grad()
def confirm():
    data=[]
    for seed in NEW:
        models={(m,k):load(seed,k+str(m)) for m,k in [(16,'bins'),(16,'cosine'),(64,'cosine')]}
        ops={(m,k):operator(1024,m,k) for m,k in models}
        torch.manual_seed(998151)
        for rep in range(64):
            c,z,t,tr,w=batch(64,64,1024,twin=True)
            # Same query. The smaller sketch factors through the larger one.
            small=ops[16,'cosine']@z
            large=ops[64,'cosine']@z
            assert (small-operator(64,16,'cosine')@large).abs().max()<2e-5
            for (m,k),net in models.items():
                q=ops[m,k]@z
                p=net(c,q);b=net(swap(c),q)
                data.append(dict(seed=seed,m=m,method=k,rep=rep,risk=avg(score(p,t)),
                               swapped=avg(score(b,t)),counter=avg(score(b,tr))))
    save('confirm',data)
if __name__=='__main__':
    import sys
    if '--test' not in sys.argv:
        for seed in NEW:
            train(seed)
            for m,k in [(16,'bins'),(16,'cosine'),(64,'cosine')]:adapt(seed,m,k)
    confirm()
