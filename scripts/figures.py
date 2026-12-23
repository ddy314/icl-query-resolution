"""Vector figures and table rows used in both TeX editions."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'reversal'/'code'))
import plots as p
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
OUT=ROOT/'paper'/'figures'
OUT.mkdir(exist_ok=True)
p.FIG=OUT
plt.rcParams.update({'axes.titlesize':9.4,'font.size':8.5})
ink,green,red,blue=p.INK,p.GREEN,p.RED,p.BLUE

def overview():
    f,(a,b,c)=plt.subplots(1,3,figsize=(7.12,1.97),gridspec_kw={'width_ratios':[.9,1.23,1.3]})
    f.subplots_adjust(left=.012,right=.98,bottom=.23,top=.80,wspace=.34)
    for ax,title in zip((a,b,c),('A   Same sum','B   Nested observations','C   Fine minus coarse')):
        ax.set_title(title,color=ink,loc='left',pad=10,fontsize=9.3)
    a.set(xlim=(-.12,2.55),ylim=(-.41,1.37))
    a.axis('off')
    for x,sign,color in [(0,1,green),(1.48,-1,red)]:
        u=[(x,0),(x+1,0) if sign==1 else (x,1),(x+1,1)]
        a.add_patch(Polygon(u,facecolor=color,alpha=.14))
        a.plot([x,x+1],[0,1],lw=1,ls=':',color=ink)
        for j in range(2):
            a.annotate('',xy=u[j+1],xytext=u[j],arrowprops=dict(arrowstyle='-|>',color=color,shrinkA=0,shrinkB=.4,lw=1.6))
        a.text(x+.5,-.28,'x then y' if sign==1 else 'y then x',ha='center',fontsize=8,color=ink)
        a.text(x+(.71 if sign==1 else .3),.28 if sign==1 else .74,'+' if sign==1 else '−',ha='center',va='center',color=color,fontsize=11,weight='bold')
    a.text(.5,-.28,'Opposite signed areas',transform=a.transAxes,ha='center',color=ink,fontsize=8)
    b.set(xlim=(0,1),ylim=(0,1));b.axis('off')
    for x,w,color,label in [(0,.39,blue,'16 low'),(.40,.60,green,'48 added')]:
        b.add_patch(Rectangle((x,.78),w,.22,fc=color))
        b.text(x+w/2,.89,label,ha='center',va='center',color='white',fontsize=8)
    for x,txt,color in [(.195,'Frame',blue),(.70,'Loop area',green)]:
        b.annotate('',xy=(x,.55),xytext=(x,.78),arrowprops=dict(arrowstyle='->',color=color,lw=1.2))
        b.text(x,.47,txt,color=color,ha='center',va='center',fontsize=8.3,weight='bold')
        b.plot([x,x,.45],[.37,.23,.23],lw=1,color=color)
    b.annotate('',xy=(.45,.01),xytext=(.45,.26),arrowprops=dict(arrowstyle='->',color=ink,lw=1.2))
    b.text(.45,-.12,'Transported area',ha='center',va='center',color=ink,fontsize=8.3,weight='bold')
    b.text(.45,-.30,'Add to prediction',ha='center',va='center',color=ink,fontsize=8)
    d=p.read('holdout').groupby('seed').mean()
    c.axvline(0,color=ink,lw=.8)
    y=np.arange(len(d))
    x1=1000*(d.adjusted-d.short)
    x2=1000*d.gap
    c.hlines(y,x1,x2,color='#bdcbd5',lw=1.6)
    c.scatter(x1,y,marker='s',s=17,color=green,zorder=3)
    c.scatter(x2,y,s=19,color=red,zorder=3)
    c.set(yticks=y,yticklabels=d.index,xlim=(-30,30),xticks=[-20,0,20],ylim=(5.5,-.5))
    c.tick_params(axis='both',length=0,pad=2.5,labelsize=7.7)
    c.text(.19,-.30,'■ Corrected',transform=c.transAxes,color=green,ha='center',fontsize=7.6)
    c.text(.81,-.30,'● Original',transform=c.transAxes,color=red,ha='center',fontsize=7.6)
    c.text(.99,1.015,'× 1,000',transform=c.transAxes,color=p.GRAY,ha='right',fontsize=6.7)
    c.spines['left'].set_visible(False)
    f.savefig(OUT/'overview.pdf',bbox_inches='tight',pad_inches=.035)
    plt.close(f)

def rows(name,lines):
    (OUT/(name+'.tex')).write_text('\n'.join(lines)+'\n')

def line(key,vs,places=2):
    return str(key)+' & '+' & '.join('$'+f'{1000*v:.{places}f}'+'$' for v in vs)+r' \\'

def tables():
    z=p.read('pair').groupby('seed').mean()
    def dec(s,r):
        return line(s,[r.low,r.V,2*r.C,r.high,r.gap])
    rows('decomposition',[dec(s,r) for s,r in z.iterrows()]+[r'\midrule',dec('Mean',z.mean())])
    data=p.read('ablate')
    lines=[]
    for s,d in data.groupby('seed'):
        if d.gap.mean()>=0:continue
        delta=1000*(d.removed-d.short)
        cols=[d.gap,d.odd_removed-d.short,d.sym_removed-d.short]
        vals=['$%.2f$'%(1000*x.mean()) for x in cols]
        vals.insert(1,r'$%.2f\;(%.2f)$'%(delta.mean(),delta.sem()))
        lines.append(str(s)+' & '+' & '.join(vals)+r' \\')
    rows('removal',lines)
    ds=pd.read_csv(ROOT/'artifacts/tables/continuation.csv')
    rows('continued',[line(int(r.seed),[r.short,r.long,r.low,r.high,r.J,r.corrected],2)
                      for _,r in ds[ds.step==9600].iterrows()])
    proj=pd.read_csv(ROOT/'artifacts/tables/direction.csv')
    lines=[]
    for row in proj.itertuples():
        fmt=r'%d & $%.3f$ & $%.2f$ & $%.2f$ & $%.2f$ & $%.2f$ & $%.2f$ & $%.2f$ \\'
        lines.append(fmt%(row.seed,row.eta,100*row.explained,1000*row.gap,
                        1000*row.no_area,1000*row.no_rest,1000*row.no_both,1000*row.transfer))
    rows('direction',lines)
    contrasts=pd.read_csv(ROOT/'artifacts/tables/matched-intervals.csv')
    rows('matched',[line(s,d.sort_values(['r','contrast']).excess) for s,d in contrasts.groupby('seed')])

if __name__=='__main__':
    overview()
    p.signal()
    p.dynamics()
    tables()
