"""Regenerate all manuscript figures from batch tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
def read(f):return pd.read_csv(ROOT/'results'/(f+'.csv'))
INK,BLUE,RED,GREEN,GOLD,GRAY='#1D3B53','#2867A0','#BA4A39','#008173','#BA7B19','#728396'
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'font.family':'DejaVu Sans',
 'pdf.fonttype':42,'axes.edgecolor':'#91A2AE','axes.titlelocation':'left','axes.titleweight':'bold','legend.frameon':False,
 'axes.labelcolor':INK,'axes.titlesize':10,'axes.titlepad':9})
def finish(fig,name):
    for a in fig.axes:
        a.grid(axis='y',lw=.5,color='#e1e7ef');a.set_axisbelow(True)
        a.tick_params(length=2)
    fig.tight_layout(w_pad=1.7)
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
seeds=[61,103,251,419,701,953]
def signal():
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.82))
    j=['axial','odd','symmetric','scalar']
    t=read('target')[['target_'+x for x in j]].mean().to_numpy()
    p=read('sector')[['v_'+x for x in j]].mean().to_numpy()
    a.bar(np.arange(4)-.18,t/t.sum(),.36,color=GREEN,label='Target')
    a.bar(np.arange(4)+.18,p/p.sum(),.36,color=GOLD,label='Network')
    a.set_xticks(range(4),['Alternating','Odd','Symmetric','All-even'],rotation=18,ha='right',fontsize=8)
    a.set_ylabel('Share of energy');a.legend(loc='upper right',fontsize=8)
    a.set_title('A   Where does variation go?')
    d=read('sweep').groupby('k').mean();k=d.index
    b.plot(k,k*d.D,'o-',ms=4,c=INK,label='Oracle gain')
    b.plot(k,k*(2*d.feasible_c-d.feasible_v),'s-',ms=4,c=GREEN,label='Area correction')
    b.axhline(6/np.pi**2,c=GRAY,ls='--',lw=1.1)
    b.set_ylabel('k × reduction in risk')
    b.set_xscale('log',base=2);b.set_xticks(k,k);b.set_xlabel('Initial coefficients k')
    b.set_ylim(.4,.74);b.set_title('B   Adding the next 3k modes')
    b.legend(fontsize=8,loc='lower right')
    finish(f,'signal')
def dynamics():
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.92))
    ds=pd.concat([read('long'+str(s)) for s in seeds])
    for seed,col,mark in zip(seeds,[RED,BLUE,GOLD,GREEN,GRAY,'#7258A1'],'osD^vP'):
        d=ds[ds.seed==seed].groupby('step').mean()
        a.plot(d.index/1000,d.gap*1000,color=col,label=str(seed),ms=4,marker=mark)
    a.set_xlabel('Additional updates (thousands)')
    a.set_xticks([0,2.4,4.8,9.6])
    a.axhline(0,c=INK,lw=.8);a.set_ylabel('Risk gap × 1,000')
    a.set_title('A   Paired continuation')
    a.legend(loc='upper left',ncol=3,fontsize=7,columnspacing=.7,handlelength=1)
    a.set_ylim(-28,84)
    v=read('direction').groupby('seed')
    x=np.arange(6)
    for off,key,color,label in [(-.26,'gap',GREEN,'Intact'),(0,'no_area',GOLD,'Remove area'),
                                (.26,'no_rest',BLUE,'Remove remainder')]:
        b.bar(x+off,1000*v[key].mean(),.245,color=color,label=label,
              yerr=1000*v[key].sem()*1.96,error_kw=dict(ecolor=INK,lw=.65,capsize=1.4))
    b.set_xticks(x,seeds)
    b.legend(loc='upper right',fontsize=7.5)
    b.axhline(0,c=INK,lw=.8);b.set_ylim(-28,66);b.set_xlabel('Training seed')
    b.set_title('B   Isolating one area direction')
    finish(f,'dynamics')
if __name__=='__main__':signal();dynamics()
