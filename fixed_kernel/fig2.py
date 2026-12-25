"""Plot of the cross-ansatz collapse (Fig. 6). usage: python fig2.py [out.pdf]"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
data = {'product': [(46.71,.423),(37.82,.418),(29.78,.423),(17.57,.445),(10.23,.482),(4.88,.514)],
        'chain': [(38.55,.555),(30.03,.573),(20.87,.632),(9.52,.718),(5.10,.723),(2.75,.736)],
        'ring': [(39.19,.545),(28.88,.582),(18.99,.636),(7.93,.768),(4.12,.768),(2.32,.745)],
        'all2all': [(37.58,.536),(28.51,.545),(20.38,.582),(9.86,.682),(5.27,.718),(2.79,.709)]}
name = {'product': 'product', 'chain': 'chain', 'ring': 'ring', 'all2all': 'all-to-all'}
ed, ea = np.array([p for k in ('chain', 'ring', 'all2all') for p in data[k]]).T
co = np.polyfit(np.log(ed), ea, 2); xs = np.linspace(ed.min(), ed.max(), 200)
R2 = 1 - ((ea - np.polyval(co, np.log(ed)))**2).sum() / ((ea - ea.mean())**2).sum()
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 7.5, 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(3.9, 2.5), constrained_layout=True)
mk = {'product': 'x', 'chain': 'o', 'ring': 's', 'all2all': '^'}
cl = {'product': '0.45', 'chain': '#2a6fdb', 'ring': '#e8702a', 'all2all': '#2ca02c'}
for k, v in data.items():
    ax.scatter(*np.array(v).T, marker=mk[k], color=cl[k], label=name[k], s=24, zorder=3, linewidths=1 if k == 'product' else 0)
ax.plot(xs, np.polyval(co, np.log(xs)), 'k--', lw=1.1, label=f'fit, entangled ($R^2={R2:.2f}$)', zorder=2)
ax.set_xscale('log'); ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(['2', '5', '10', '20', '50']); ax.minorticks_off()
ax.set_xlabel(r'effective dimension $d_\mathrm{eff}$'); ax.set_ylabel('test accuracy'); ax.set_ylim(0.22, 0.80)
ax.legend(loc='lower left', ncol=2, columnspacing=1, handletextpad=0.4, borderpad=0.3); ax.grid(alpha=.25)
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else 'collapse.pdf')
