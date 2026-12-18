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
fig,ax=plt.subplots(1,3,figsize=(9.6,3.0))
xi,xh=ideal.ravel(),hw.ravel()
ax[0].scatter(xi,xh,s=5,alpha=0.35,c='C0')
lim=[min(xi.min(),xh.min())-0.05,max(xi.max(),xh.max())+0.05]
ax[0].plot(lim,lim,'k--',lw=0.8,label='no change')
sl=np.polyfit(xi,xh,1)[0]; ax[0].plot(lim,[sl*l for l in lim],'C3-',lw=1.3,label=f'hardware (slope {sl:.2f})')
ax[0].set_xlabel('ideal feature $\\langle\\cdot\\rangle$'); ax[0].set_ylabel('hardware feature')
ax[0].set_title('Heron shrinks features toward 0',fontsize=9.5); ax[0].legend(fontsize=7); ax[0].grid(alpha=.25)
ax[1].bar(['ideal','hardware'],[de_i,de_h],color=['C0','C3'],width=0.55)
ax[1].set_title('effective dimension $d_\\mathrm{eff}$',fontsize=9.5); ax[1].set_ylabel('$d_\\mathrm{eff}$')
ax[1].annotate(f'$-{(1-de_h/de_i)*100:.0f}\\%$',xy=(1,de_h),xytext=(0.5,de_i*0.7),fontsize=9,ha='center',
   arrowprops=dict(arrowstyle='->',color='gray'))
for i,v in enumerate([de_i,de_h]): ax[1].text(i,v+0.1,f'{v:.2f}',ha='center',fontsize=8)
ax[1].grid(alpha=.25,axis='y')
err=np.array([[acc_i-lo_i,acc_h-lo_h],[hi_i-acc_i,hi_h-acc_h]])
ax[2].bar(['ideal','hardware'],[acc_i,acc_h],color=['C0','C3'],width=0.55,
          yerr=err,capsize=5,ecolor='0.25')
ax[2].set_ylim(0.7,1.0); ax[2].set_title(f'test accuracy ($n={nte}$, 95% CI)',fontsize=9.5); ax[2].set_ylabel('accuracy')
for i,v in enumerate([acc_i,acc_h]): ax[2].text(i-0.34,v+0.004,f'{v:.3f}',fontsize=8)
ax[2].text(0.5,0.72,f'$\\Delta={acc_h-acc_i:+.3f}$  (95% CI [{dlo:+.3f}, {dhi:+.3f}])',
           ha='center',fontsize=8.5)
ax[2].grid(alpha=.25,axis='y')
plt.suptitle('Real IBM Heron: hardware noise contracts $d_\\mathrm{eff}$; accuracy moves in the predicted direction',fontsize=10)
plt.tight_layout(); plt.savefig('hardware.pdf',bbox_inches='tight')
print(f'saved  d_eff {de_i:.2f}->{de_h:.2f}  acc {acc_i:.3f}[{lo_i:.3f},{hi_i:.3f}] -> {acc_h:.3f}[{lo_h:.3f},{hi_h:.3f}]  delta CI [{dlo:+.3f},{dhi:+.3f}]')
