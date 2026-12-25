"""Plot of the sign flip (Fig. 5), values from underfit.log and underfit2.log. usage: python fig3.py [out.pdf]"""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
# damping rates 0, .05, .1, .2, .3, .45, .6
over = ([38.22,30.16,21.89,10.37,5.31,2.72,1.87], [0.637,0.656,0.688,0.787,0.800,0.781,0.781])
under = ([3.73,3.46,3.21,2.76,2.37,1.91,1.56], [0.775,0.775,0.775,0.775,0.765,0.755,0.730])
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'pdf.fonttype': 42})
fig, ax = plt.subplots(1, 2, figsize=(5.0, 2.1), constrained_layout=True)
for a, (d, t), c, ti, xt, ar in ((ax[0], over, '#d6402b', '(a) overfitting', [2, 5, 10, 20, 40], (0.05, 0.08, 0.06, 0.40)),
                                 (ax[1], under, '#2a6fdb', '(b) underfitting', [1.5, 2, 3, 4], (0.62, 0.08, 0.55, 0.90))):
    a.plot(d, t, 'o-', color=c, lw=1.4, ms=4); a.set_xscale('log'); a.minorticks_off()
    a.set_xticks(xt); a.set_xticklabels([f'{x:g}' for x in xt]); a.set_title(ti); a.set_xlabel(r'$d_\mathrm{eff}$'); a.grid(alpha=.25)
    a.text(ar[0], ar[1], rf'$\rho={spearmanr(d, t)[0]:+.2f}$', transform=a.transAxes)
    a.annotate('', xy=(ar[2], 0.30), xytext=(ar[3], 0.30), xycoords='axes fraction', arrowprops=dict(arrowstyle='->', color='0.4'))
    a.text((ar[2] + ar[3]) / 2, 0.33, r'increasing $\gamma$', transform=a.transAxes, ha='center', color='0.4', fontsize=7.5)
ax[0].set_ylabel('test accuracy')
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else 'sign_flip.pdf')
