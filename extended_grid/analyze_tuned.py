"""Noise versus a tuned regularizer (paper Sec. V E, Table X, Fig. 7a/b).
Reads grid_main.pkl written by feat2.py and recomputes, per dataset, the four
paired gains over the (seed x entangled ansatz) sweeps (sweep-level; see analyze_seeds.py for seed-level statistics), with percentile
bootstrap intervals and Wilcoxon tests, plus the median test-optimal C per gamma.
usage: python analyze_tuned.py grid_main.pkl"""
import sys, pickle
import numpy as np
from scipy.stats import wilcoxon

d = pickle.load(open(sys.argv[1], 'rb'))
CS, rows = d['CS'], d['rows']
i10 = int(np.argmin(np.abs(CS - 10.0)))
assert abs(CS[i10] - 10) < 1e-9
SEEDS = sorted(set(r['seed'] for r in rows))
ENT = ['chain', 'ring', 'all2all', 'star', 'brick', 'cz_ring', 'rand']
rng = np.random.default_rng(0)


def boot(x, B=10000):
    m = rng.choice(x, (B, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


for kern in ['raw', 'cos']:
    for ds in ['digits', 'fashion', 'blood']:
        G = {'n10': [], 'tC': [], 'nt': [], 'or': []}
        for s in SEEDS:
            for a in ENT:
                rs = sorted([r for r in rows if r['ds'] == ds and r['seed'] == s and r['ans'] == a],
                            key=lambda r: r['gamma'])
                assert len(rs) == 14
                te = np.array([r[kern][0] for r in rs])   # (gamma, C) test acc
                cv = np.array([r[kern][2] for r in rs])   # (gamma, C) CV acc on noisy labels
                g10 = int(np.argmax(cv[:, i10]))
                G['n10'].append(te[g10, i10] - te[0, i10])
                c0 = int(np.argmax(cv[0]))
                G['tC'].append(te[0, c0] - te[0, i10])
                gj, cj = np.unravel_index(np.argmax(cv), cv.shape)
                G['nt'].append(te[gj, cj] - te[0, c0])
                G['or'].append(te.max() - te[0].max())
        assert len(G['nt']) == 7 * len(SEEDS)
        out = []
        for k in ['n10', 'tC', 'nt', 'or']:
            x = np.array(G[k]); lo, hi = boot(x)
            out.append(f'{k} {x.mean():+.3f} [{lo:.3f},{hi:.3f}]')
        x = np.array(G['nt'])
        p = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        print(kern, ds, ' | '.join(out), f'| nt>0 {np.mean(x > 0):.0%} p={p:.2g}')

print('median test-optimal C per gamma (raw kernel, entangled ansatze):')
for ds in ['digits', 'fashion', 'blood']:
    for g in [0.0, 0.2, 0.9]:
        cs = [CS[int(np.argmax(r['raw'][0]))] for r in rows
              if r['ds'] == ds and r['ans'] in ENT and abs(r['gamma'] - g) < 1e-9]
        print(ds, g, f'{np.median(cs):.3g}')
