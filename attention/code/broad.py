"""Measured trajectories. Fixed stationary calibration for every reconstruction."""
from pathlib import Path
import sys, csv
import numpy as np
from scipy.fft import dct,idct
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'motion'/'code'))
from data import TEST,episode,prod,mat,angle,N

def local(x,m,d):
    k=N*d//m
    i=np.arange(k)+.5
    f=np.arange(1,d-1,2)
    phase=np.pi/k*i[:,None]*f
    q=np.linalg.qr(np.c_[np.ones(k),i/k,np.cos(phase),np.sin(phase)])[0]
    assert q.shape==(k,d)
    return (q@(q.T@x.reshape(-1,k,3))).reshape(x.shape)
def main():
    rows=[]
    for trial in TEST:
        t=episode(trial)
        x=(t['gyro']-t['ref'])/t['hz']
        full=prod(mat(x))
        y=t['target']
        for m in [16,32,64,128,256,512]:
            freq=dct(x,axis=1,norm='ortho')
            freq[:,m:]=0.
            for name,approx in [('bins',np.repeat(x.reshape(len(x),m,-1,3).mean(2),N//m,axis=1)),
                                ('cosine',idct(freq,axis=1,norm='ortho')),
                                ('local8',local(x,m,8)),('linear',local(x,m,2))]:
                assert abs(x.sum(1)-approx.sum(1)).max()<1.e-10
                p=prod(mat(approx))
                for i,(a,b,c) in enumerate(zip(angle(full,p),angle(y,p),angle(y,full))):
                    rows.append(dict(trial=trial,window=i,m=m,method=name,
                                full_distance=a,optical=b,uncompressed=c))
    with (ROOT/'results'/'broad.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    print(len(rows)//24,'windows')
if __name__=='__main__':main()
