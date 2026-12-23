"""Fresh confirmation when n and r are simultaneously 1024, paired across all arms."""
from repair import *
@torch.no_grad()
def evaluate_joint():
    data=[]
    for seed in SEEDS:
        net=load(seed)
        torch.manual_seed(622531)
        for rep in range(32):
            c,z,t,tr,w=batch(32,1024,1024,twin=True)
            q=reducez(z)
            both=balance(net,c,q)
            twin=balance(net,swap(c),q)
            data.append(dict(seed=seed,rep=rep,raw=avg(score(net(c,z),t)),
                        context=avg(score(balance(net,c,z),t)),query=avg(score(net(c,q),t)),
                        both=avg(score(both,t)),prefix=avg(score(net(c[:,:64],q),t)),
                        swapped=avg(score(twin,t)),counter=avg(score(twin,tr)),
                        unrelated=avg(score(balance(net,c.roll(1,0),q),t)),
                        reversed=avg(score(balance(net,c,q.flip(1)),t))))
        save('joint',data)
        print(seed,flush=True)
if __name__=='__main__':evaluate_joint()
