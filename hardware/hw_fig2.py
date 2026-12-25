"""Plot of the hardware run (Fig. 8)."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import numpy as np
from sklearn.svm import SVC
d=np.load("hw_kawasaki_v2.npz")
ideal,hw,yc,yte=d["ideal"],d["hw"],d["yc"],d["yte"]; nc=len(yc); nte=len(yte)
def deff(F): K=F@F.T; w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-9,None); return (w.sum()**2)/(w**2).sum()
def correct(F):
    K=F@F.T; return SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],yc).predict(K[nc:,:nc])==yte
ci,ch=correct(ideal),correct(hw); acc_i,acc_h=ci.mean(),ch.mean()
rng=np.random.default_rng(0); B=20000; idx=rng.integers(0,nte,(B,nte))
bi,bh=ci[idx].mean(1),ch[idx].mean(1); db=bh-bi
lo_i,hi_i=np.percentile(bi,[2.5,97.5]); lo_h,hi_h=np.percentile(bh,[2.5,97.5])
dlo,dhi=np.percentile(db,[2.5,97.5])
de_i,de_h=deff(ideal),deff(hw)
plt.rcParams.update({'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
    'legend.fontsize':7.5,'pdf.fonttype':42})
fig,ax=plt.subplots(1,3,figsize=(6.02,2.2),constrained_layout=True,gridspec_kw={'width_ratios':[1.35,1,1]})
bl,rd='#2a6fdb','#d6402b'
xi,xh=ideal.ravel(),hw.ravel(); sl=np.polyfit(xi,xh,1)[0]; lim=np.array([-1.05,1.05])
ax[0].scatter(xi,xh,s=4,alpha=0.35,color=bl,linewidths=0)
ax[0].plot(lim,lim,'k--',lw=0.9,label='no change'); ax[0].plot(lim,sl*lim,color=rd,lw=1.3,label=f'slope {sl:.2f}')
ax[0].set_xlim(lim); ax[0].set_ylim(-1.05,1.35); ax[0].set_xlabel('ideal feature'); ax[0].set_ylabel('hardware feature')
ax[0].set_title('(a) features'); ax[0].legend(loc='upper left',borderpad=0.3,labelspacing=0.2,handlelength=1.4)
ax[1].bar(['ideal','hardware'],[de_i,de_h],color=[bl,rd],width=0.55); ax[1].set_ylim(0,4.9)
for i,v in enumerate([de_i,de_h]): ax[1].text(i,v+0.1,f'{v:.2f}',ha='center')
ax[1].set_title('(b) effective dimension'); ax[1].set_ylabel('$d_\\mathrm{eff}$')
for i,(v,lo,hi,c) in enumerate([(acc_i,lo_i,hi_i,bl),(acc_h,lo_h,hi_h,rd)]):
    ax[2].errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt='o',color=c,ms=5,capsize=4,lw=1.3); ax[2].text(i+0.12,v,f'{v:.3f}',va='center')
ax[2].set_xticks([0,1]); ax[2].set_xticklabels(['ideal','hardware']); ax[2].set_xlim(-0.4,1.95); ax[2].set_ylim(0.75,1.0)
ax[2].set_title('(c) test accuracy'); ax[2].set_ylabel('accuracy')
for a in ax: a.grid(alpha=.25,axis='both' if a is ax[0] else 'y'); a.set_axisbelow(True)
fig.savefig('hardware.pdf')
print(f'saved  d_eff {de_i:.2f}->{de_h:.2f}  acc {acc_i:.3f}[{lo_i:.3f},{hi_i:.3f}] -> {acc_h:.3f}[{lo_h:.3f},{hi_h:.3f}]  delta CI [{dlo:+.3f},{dhi:+.3f}]')
