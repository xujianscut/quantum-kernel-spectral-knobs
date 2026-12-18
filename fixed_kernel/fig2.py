"""Plot of the cross-ansatz collapse (Fig. 6)."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
data={'product':[(46.71,.423),(37.82,.418),(29.78,.423),(17.57,.445),(10.23,.482),(4.88,.514)],
'chain':[(38.55,.555),(30.03,.573),(20.87,.632),(9.52,.718),(5.10,.723),(2.75,.736)],
'ring':[(39.19,.545),(28.88,.582),(18.99,.636),(7.93,.768),(4.12,.768),(2.32,.745)],
'all2all':[(37.58,.536),(28.51,.545),(20.38,.582),(9.86,.682),(5.27,.718),(2.79,.709)]}
ed=[d for k in('chain','ring','all2all') for d,a in data[k]]
ea=[a for k in('chain','ring','all2all') for d,a in data[k]]
co=np.polyfit(np.log(ed),ea,2); xs=np.linspace(min(ed),max(ed),100)
mk={'product':'x','chain':'o','ring':'s','all2all':'^'}; cl={'product':'0.5','chain':'C0','ring':'C1','all2all':'C2'}
plt.figure(figsize=(5.2,3.7))
for k,v in data.items():
    d=[p[0] for p in v]; a=[p[1] for p in v]
    plt.scatter(d,a,marker=mk[k],c=cl[k],label=k,s=48,zorder=3,
                edgecolors='k' if k!='product' else 'none',linewidths=0.4)
plt.plot(xs,np.polyval(co,np.log(xs)),'k--',lw=1.3,label='collapse fit (entangled, $R^2$=0.92)',zorder=2)
plt.annotate('product:\noff-curve (+0.16)',(6,.46),fontsize=7,color='0.4')
plt.xscale('log'); plt.xlabel(r'effective dimension $d_\mathrm{eff}$ (log scale)')
plt.ylabel('test accuracy')
plt.title(r'Accuracy collapses onto $d_\mathrm{eff}$ regardless of knob',fontsize=9.5)
plt.legend(fontsize=7,framealpha=0.92,loc='lower left'); plt.grid(alpha=0.25); plt.tight_layout()
plt.savefig('collapse.pdf'); print('saved collapse.pdf')
