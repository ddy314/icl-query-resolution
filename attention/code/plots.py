from checks import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,
                     'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.edgecolor':'#9aa6af',
                     'axes.titlelocation':'left','axes.titleweight':'bold','legend.frameon':False,
                     'axes.labelcolor':'#253448','axes.titlesize':10,'axes.titlepad':9})
ink,green,red,gold,gray='#1B405E','#007B70','#B74332','#AE7000','#758390'
def finish(fig,name):
    fig.tight_layout(w_pad=1.9)
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.035)
    plt.close(fig)
def linearaxis(ax,vals,label):
    ax.set_xscale('log',base=2);ax.set_xticks(vals,vals)
    ax.set_xlabel(label)
    ax.grid(axis='y',lw=.6,color='#dfe6ec')
    ax.set_axisbelow(True);ax.tick_params(length=2)
def line(ax,x,y,c,l,m='o',lw=1.8):
    ax.plot(x,y,color=c,label=l,marker=m,lw=lw,ms=4)
def length():
    f,aa=plt.subplots(1,2,figsize=(7.15,2.72),sharey=True)
    for ax,file,k,xlabel,method in zip(aa,['context','repair'],['n','r'],['Demonstrations n','Query pairs r'],['balanced','coarse']):
        d=read(file)
        d=d[d[k]>=64].groupby(k).mean(numeric_only=True)
        linearaxis(ax,d.index,xlabel)
        ax.set_ylim(0,1.62)
        ax.axhline(1,c=gray,ls='--',lw=.8)
        if k=='n':
            ax.set_title('A   Fixed query of 64 pairs')
            ax.set_ylabel('Endpoint risk')
            line(ax,d.index,d.duplicate,gold,'Replicas',m='s',lw=.9)
        else:
            ax.set_title('B   Fixed set of 64 examples')
            line(ax,d.index,d.calibrated,gold,'Log weights',m='s',lw=.9)
        line(ax,d.index,d.raw,red,'Unmodified')
        line(ax,d.index,d[method],green,'Log weights' if k=='n' else 'Pooled query','D')
        ax.legend(loc='upper left',fontsize=8,borderaxespad=.2,handlelength=1.5)
    finish(f,'length')
def plots():
    length()
    f,aa=plt.subplots(1,2,figsize=(7.15,2.92))
    a=aa[0]
    s=read('sketch').query('r==8192')
    for label,k,col,marker in [('Time bins','bins',red,'o'),('Local spectral','local',gold,'^'),('Cosine','cosine',green,'s')]:
        d=s[s.kind==k]
        if k=='local':d=d[d.blocks*16==d.m]
        d=d.groupby('m').risk.mean()
        line(a,d.index,d.index*d,col,label,marker)
    m=np.array([64,256,1024]);linearaxis(a,m,'Retained vectors m')
    a.plot(m,[v*sharp(8192,v) for v in m],c=ink,ls='--',lw=1.35,label='Leading terms')
    a.set_ylim(0,2.18);a.set_ylabel('m × oracle risk')
    a.legend(ncol=2,fontsize=7.3,loc='lower left',columnspacing=.7,handlelength=1.8)
    a.set_title('A   Gaussian queries, r = 8,192')
    a=aa[1]
    b=read('broad').groupby(['trial','method','m']).optical.mean().groupby(['method','m']).mean()
    for label,k,col,marker in [('Time bins','bins',red,'o'),('Local spectral','local8',gold,'^'),('Cosine','cosine',green,'s')]:
        d=b.loc[k]
        line(a,d.index,d,col,label,marker)
    linearaxis(a,d.index,'Retained vectors m')
    a.set_yscale('log');a.set_yticks([1,2,5,10,20,50],[1,2,5,10,20,50])
    a.axhline(.91705,c=ink,lw=1,ls='--')
    a.set_ylabel('Optical error (degrees)')
    a.set_title('B   BROAD, 2,048 samples')
    a.annotate('Full signal',(210,.94),xytext=(180,3.6),fontsize=8,color=ink,
               arrowprops={'arrowstyle':'->','color':ink,'lw':.75})
    finish(f,'sketch')
    f,aa=plt.subplots(1,2,figsize=(7.15,2.76))
    d=read('linear').groupby(['stream','layer']).r2.mean()
    for s,l,c,m in [('demo','Examples',green,'o'),('query','Query',gold,'s'),('read','Readout',ink,'^')]:
        q=d.loc[s].loc[1:]
        line(aa[0],q.index,q,c,l,m)
    d=read('patch').groupby(['stream','layer','method']).mean(numeric_only=True).loc['read']
    q=(1-d.remaining/d.reference).unstack()
    for k,l,c,m in [('all','Full readout',ink,'^'),('task3','Task subspace',green,'o'),('norm_control','Norm control',red,'s')]:
        line(aa[1],q.index,q[k],c,l,m)
    for a,title in zip(aa,['A   Linear task decoding','B   Readout intervention']):
        a.set_xticks([1,2,3,4])
        a.set_xlabel('Block');a.set_title(title)
        a.set_ylim(-.025,1.06);a.grid(axis='y',lw=.6,color='#dfe6ec')
        a.legend(loc='lower left' if a==aa[0] else 'upper left',fontsize=7.5,handlelength=1.35)
    aa[0].set_ylabel('Held-out R²');aa[1].set_ylabel('Output discrepancy removed')
    finish(f,'probe')
if __name__=='__main__':plots()
