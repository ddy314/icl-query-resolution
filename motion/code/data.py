"""BROAD episodes. Default cache is local and untracked, never part of a release."""
from pathlib import Path
import os, json, hashlib, subprocess
from scipy.io import loadmat
from scipy.spatial.transform import Rotation as Rot
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CACHE=Path(os.environ.get('BROAD_CACHE', ROOT.parent/'tmp/rotation')).resolve()
DATA=CACHE/'broad'
OUT=ROOT/'results'
SHA='7e2f8189bb4a3ac91eae32c69b6bc87f08a6e2ad'
TEST=[11,14,17,20,23,26,29,32,35,38,39]
VAL=[12,18,24,30,36]
TRAIN=sorted(set(range(1,40))-set(TEST+VAL))
N=2048
SHIFT=2

def prod(Q,axis=-3):
    """Balanced, chronological product of rotation matrices."""
    Q=np.moveaxis(Q,axis,-3)
    while Q.shape[-3]>1:
        assert Q.shape[-3]%2==0
        Q=Q[...,::2,:,:] @ Q[...,1::2,:,:]
    return Q[...,0,:,:]

def mat(v):
    return Rot.from_rotvec(np.asarray(v).reshape(-1,3)).as_matrix().reshape(v.shape[:-1]+(3,3))

def log(R):
    return Rot.from_matrix(R.reshape(-1,3,3)).as_rotvec().reshape(R.shape[:-2]+(3,))

def tr(A,B):
    return (A*B).sum(axis=(-1,-2))/3

def angle(A,B):
    return np.rad2deg(np.arccos(np.clip((3*tr(A,B)-1)/2,-1,1)))

def episode(i):
    return dict(np.load(CACHE/f'trial{i:02}.npz'))

def extract(f):
    i=int(f.name[:2])
    d=loadmat(f,squeeze_me=True)
    hz=float(d['sampling_rate'])
    q=d['opt_quat'].copy()
    valid=np.isfinite(q).all(1)&(np.linalg.norm(q,axis=1)>.9)
    q[~valid]=[1,0,0,0]
    R=Rot.from_quat(np.roll(q,-1,axis=-1)).as_matrix()
    move=d['movement'].astype(bool)
    first,last=np.flatnonzero(move)[[0,-1]]
    cut=first+round(16*hz)
    g=d['imu_gyr']
    assert first>3*hz and np.isfinite(g).all()
    ref=g[int(first-3*hz):first].mean(0)
    def blocks(start,end,size,check=False):
        ix=np.arange(start,end-size+1,size)
        ix=ix[valid[ix]&valid[ix+size]]
        if check: ix=ix[move[ix[:,None]+np.arange(size)].mean(1)>=.7]
        x=g[ix[:,None]+np.arange(size)+SHIFT]
        y=R[ix].transpose(0,2,1)@R[ix+size]
        return ix,x,y
    s,x,y=blocks(first,cut-SHIFT,32)
    p=prod(mat(x/hz))
    # Local right-trivialized residual in rad/s, plus dynamics covariates.
    residual=log(y.transpose(0,2,1)@p)*(hz/32)
    feats=np.c_[residual,x.mean(1),x.std(1),np.linalg.norm(np.diff(x,axis=1),axis=2).mean(1)]
    ix,G,Y=blocks(cut,min(last,len(g)-SHIFT),N,True)
    assert len(s)>32 and len(ix)>0 and s[-1]+32+SHIFT<=ix[0]
    np.savez(CACHE/f'trial{i:02}.npz',support=feats,gyro=G,target=Y,hz=hz,ref=ref,starts=ix,support_starts=s)
    return dict(trial=i,split='train' if i in TRAIN else 'val' if i in VAL else 'test',file=f.name,
                sha256=hashlib.sha256(f.read_bytes()).hexdigest(),hz=hz,pairs=len(s),windows=len(ix),
                start=ix.tolist(),support_first=int(s[0]),support_last=int(s[-1]))

def prepare():
    CACHE.mkdir(parents=True,exist_ok=True)
    if not DATA.exists():
        subprocess.run(['git','clone','--filter=blob:none','--no-checkout','--depth','1',
                        'https://github.com/dlaidig/broad.git',str(DATA)],check=True)
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=DATA,text=True).strip()!=SHA:
        subprocess.run(['git','fetch','--depth','1','origin',SHA],cwd=DATA,check=True)
    subprocess.run(['git','restore','--source='+SHA,'--worktree','--','data_mat'],cwd=DATA,check=True)
    files=sorted((DATA/'data_mat').glob('*.mat'))
    assert len(files)==39
    info=[extract(f) for f in files]
    (OUT/'episodes.json').write_text(json.dumps(info,indent=2)+'\n')
    for part in ['train','val','test']:
        print(part,sum(d['windows'] for d in info if d['split']==part))
if __name__=='__main__': prepare()
