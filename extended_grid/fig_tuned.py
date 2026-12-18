"""Fig. 7 of the paper: (a) paired gains with seed-cluster bootstrap intervals, (b) accuracy against
d_{1/C} for every (ansatz, gamma, C) configuration of one seed, (c, d) ring ZZ(phi) sweep.
usage: python fig_tuned.py grid_main.pkl grid_ent.pkl feat_ent.csv out.pdf"""
import sys, csv, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

matplotlib.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'stix', 'font.size': 7,
                            'axes.titlesize': 7.5, 'pdf.fonttype': 42})
M = pickle.load(open(sys.argv[1], 'rb')); E = pickle.load(open(sys.argv[2], 'rb'))
FE = {(r['ds'], int(r['seed']), r['ans']): float(r['mw']) for r in csv.DictReader(open(sys.argv[3]))
      if float(r['gamma']) == 0}
CS = M['CS']; I10 = int(np.argmin(np.abs(CS - 10)))
ENT = ['chain', 'ring', 'all2all', 'star', 'brick', 'cz_ring', 'rand']
DS = ['digits', 'fashion', 'blood']; NAME = {'digits': 'Digits', 'fashion': 'Fashion', 'blood': 'Blood'}
SEEDS = sorted(set(r['seed'] for r in M['rows'])); NS = len(SEEDS)
G = sorted(set(r['gamma'] for r in M['rows']))
IDX = {(r['ds'], r['seed'], r['ans'], r['gamma']): r for r in M['rows']}
rng = np.random.default_rng(0)
tuned = lambda r: r['raw'][0][int(np.argmax(r['raw'][2]))]

fig, ax = plt.subplots(2, 2, figsize=(5.5, 3.6))
# (a)
lab = ['noise, $C{=}10$ fixed', 'tune $C$ only', 'noise on top of tuned $C$']
col = ['#2a6fdb', '#e8702a', '#2ca02c']
for di, ds in enumerate(DS):
    Q = np.zeros((3, NS, 7))
    for si, s in enumerate(SEEDS):
        for ai, a in enumerate(ENT):
            rs = [IDX[(ds, s, a, g)] for g in G]
            te = np.array([r['raw'][0] for r in rs]); cv = np.array([r['raw'][2] for r in rs])
            g10 = int(np.argmax(cv[:, I10])); c0 = int(np.argmax(cv[0]))
            gj, cj = np.unravel_index(np.argmax(cv), cv.shape)
            Q[:, si, ai] = [te[g10, I10] - te[0, I10], te[0, c0] - te[0, I10], te[gj, cj] - te[0, c0]]
    for k in range(3):
        sm = Q[k].mean(1); b = sm[rng.integers(0, NS, (20000, NS))].mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5]); m = Q[k].mean()
        ax[0, 0].bar(di + (k - 1) * 0.26, m, 0.26, color=col[k], label=lab[k] if di == 0 else None,
                     yerr=[[m - lo], [hi - m]], capsize=1.5, error_kw=dict(lw=0.7))
ax[0, 0].set_xticks(range(3)); ax[0, 0].set_xticklabels([NAME[d] for d in DS])
ax[0, 0].set_ylabel('test-accuracy gain'); ax[0, 0].axhline(0, color='k', lw=0.5)
ax[0, 0].set_ylim(top=0.175); ax[0, 0].legend(fontsize=5.5, frameon=False, loc='upper center', ncol=2, columnspacing=0.8, handlelength=1.2); ax[0, 0].set_title('(a) noise vs. tuning $C$')
# (b)
rs = [IDX[('digits', 0, a, g)] for a in ENT for g in G]
w = np.array([np.clip(r['eig_raw'], 0, None) for r in rs])
dr = (w[:, :, None] / (w[:, :, None] + 1 / CS)).sum(1).ravel()
acc = np.array([r['raw'][0] for r in rs]).ravel()
gam = np.repeat([r['gamma'] for r in rs], len(CS))
sc = ax[0, 1].scatter(dr, acc, c=gam, s=1.5, cmap='viridis', alpha=0.6, rasterized=True)
bins = np.logspace(np.log10(dr.min()), np.log10(dr.max()), 30); idx = np.digitize(dr, bins)
med = [(np.sqrt(bins[i - 1] * bins[i]), np.median(acc[idx == i])) for i in range(1, len(bins)) if (idx == i).sum() > 5]
ax[0, 1].plot(*zip(*med), color='#e8702a', lw=1.5)
ax[0, 1].set_xscale('log'); ax[0, 1].set_xlabel(r'$d_{1/C}(K)$'); ax[0, 1].set_ylabel('test accuracy')
ax[0, 1].text(0.04, 0.9, f'LOAO $R^2$={float(sys.argv[5]):.2f}', transform=ax[0, 1].transAxes, fontsize=6)
cb = fig.colorbar(sc, ax=ax[0, 1], pad=0.01); cb.set_label(r'damping $\gamma$', fontsize=6); cb.ax.tick_params(labelsize=5.5)
ax[0, 1].set_title('(b) one capacity scalar')
# (c, d)
for ds, c in [('digits', '#2a6fdb'), ('fashion', '#e8702a')]:
    q, d, a = [], [], []
    for k in range(9):
        name = f'zz_ring_phi{k}'
        rr = [r for r in E['rows'] if r['ds'] == ds and r['ans'] == name and r['gamma'] == 0]
        assert len(rr) == NS
        q.append(np.mean([FE[(ds, r['seed'], name)] for r in rr]))
        ev = [np.clip(r['eig_raw'], 0, None) for r in rr]
        d.append(np.mean([e.sum() ** 2 / (e ** 2).sum() for e in ev])); a.append(np.mean([tuned(r) for r in rr]))
    ax[1, 0].plot(q, d, 'o-', ms=2.5, lw=1, color=c, label=NAME[ds])
    ax[1, 1].plot(q, a, 'o-', ms=2.5, lw=1, color=c, label=NAME[ds])
ax[1, 0].set_xlabel('Meyer-Wallach entanglement $Q$'); ax[1, 0].set_ylabel(r'$d_{\mathrm{eff}}$')
ax[1, 0].set_title(r'(c) entangling strength moves $d_{\mathrm{eff}}$'); ax[1, 0].legend(fontsize=6, frameon=False)
ax[1, 1].set_xlabel('Meyer-Wallach entanglement $Q$'); ax[1, 1].set_ylabel('test accuracy')
ax[1, 1].set_title('(d) test accuracy at tuned $C$')
for a_ in ax.ravel():
    a_.grid(alpha=0.3, lw=0.4)
fig.tight_layout(pad=0.4)
fig.savefig(sys.argv[4], dpi=300)
print('wrote', sys.argv[4])
