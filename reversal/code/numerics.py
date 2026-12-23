"""Compare the implemented quadratic correction to an independent direct integral."""
from area import *
from sector import project
from scipy.integrate import quad_vec
from scipy.spatial.transform import Rotation
def reference(x,w,k,B):
    m=len(x);p=np.arange(m);fac=np.full(m,math.sqrt(2.));fac[0]=1
    def low(t):
        return np.sqrt(2)*(fac[:k]*np.cos(p[:k]*np.pi*t))@x[:k]+w
    def area(t):
        u=p[k:]*np.pi
        a=np.sqrt(2)*(np.sin(u*t)/u)@x[k:]
        b=np.sqrt(2)*np.cos(u*t)@x[k:]
        return np.cross(a,b)
    v=np.eye(3);z=np.zeros(3)
    for i in range(B):
        j=quad_vec(low,i/B,(i+1)/B,epsabs=1e-12)[0]
        a=quad_vec(area,i/B,(i+1)/B,epsabs=1e-12)[0]
        half=Rotation.from_rotvec(j/2).as_matrix()
        z+=v@half@a
        v=v@half@half
    return np.cross(z,v.T).T
def test():
    torch.manual_seed(25242);errs=[]
    for k,m,b in [(3,9,5),(5,15,9),(16,64,32)]:
        x=torch.randn(2,m,3,dtype=torch.double)
        w=torch.randn(2,3,dtype=torch.double)*.3
        ref=np.stack([reference(xi.numpy(),wi.numpy(),k,b) for xi,wi in zip(x,w)])
        f=lambda h:transported(torch.cat([x[:,:k],h],1),w,k,b)
        d=f(x[:,k:])
        err=np.max(abs(ref-d.numpy()))
        assert err<1e-11,err
        errs.append(err)
        components=project(f,x[:,k:])
        assert torch.allclose(components['axial'],d,atol=1.e-11)
        assert max(float(components[key].abs().max()) for key in ('odd','scalar','symmetric'))<1.e-11
    # Independent verification of the cosine jump coefficient for a two-insertion kernel.
    def jump(p,q):
        return quad_vec(lambda s:2*np.cos(q*math.pi*s)*np.sin(p*math.pi*s)/(math.pi*p),0,1)[0]
    for p,q in [(1,2),(3,8),(6,7),(16,17)]:
        assert abs(jump(p,q)+jump(q,p))<1.e-11
    for seed in SIX:
        for m in [16,64]:
            tag=f'cosine{m}{seed}'
            net=load(seed,'cosine'+str(m))
            for j in [2400,4800,9600]:
                weights=torch.load(WEIGHTS/f's{seed}_m{m}_u{j}.pt',map_location='cpu',weights_only=True)
                net.load_state_dict(weights)
                with torch.no_grad():
                    c,z,t,_,w=batch(2,64,m)
                    assert torch.isfinite(net(c,z)).all()
    print('Direct quadrature maximum difference',max(errs),', 12 starting and 36 continuation checkpoints loaded.')
if __name__=='__main__':test()
