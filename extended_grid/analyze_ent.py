"""Entanglement results (paper Sec. V A, Table IV, Fig. 7c/d) and deff monotonicity
counts (Sec. V D, Table IX bottom).
usage: python analyze_ent.py grid_main.pkl grid_ent.pkl"""
import sys, pickle
import numpy as np
from scipy.stats import spearmanr

def deff(w):
    w = np.clip(w, 0, None); return w.sum() ** 2 / (w ** 2).sum()

M = pickle.load(open(sys.argv[1], 'rb')); E = pickle.load(open(sys.argv[2], 'rb'))
SEEDS = sorted(set(r['seed'] for r in M['rows']))
ENT = ['chain', 'ring', 'all2all', 'star', 'brick', 'cz_ring', 'rand']
rng = np.random.default_rng(0)

def tuned(r, kern='raw'):           # test acc at the CV-selected C
    te, _, cv, _ = r[kern]; return te[int(np.argmax(cv))]

print('entangled minus product, C tuned per kernel, gamma=0:')
for ds in ['digits', 'fashion', 'blood']:
    diffs = []
    for s in SEEDS:
        r0 = {r['ans']: r for r in M['rows'] if r['ds'] == ds and r['seed'] == s and r['gamma'] == 0}
        for a in ENT:
            diffs.append(tuned(r0[a]) - tuned(r0['product']))
    x = np.array(diffs); b = rng.choice(x, (10000, len(x))).mean(1)
    print(f'  {ds}: {x.mean():+.3f} [{np.percentile(b,2.5):.3f},{np.percentile(b,97.5):.3f}] positive {np.sum(x>0)}/{len(x)}')

print('ZZ(phi) sweep, gamma=0 (mean over seeds): k deff acc_tunedC')
for ds in ['digits', 'fashion']:
    for top in ['ring', 'all2all']:
        line = []
        for k in range(9):
            rs = [r for r in E['rows'] if r['ds'] == ds and r['ans'] == f'zz_{top}_phi{k}' and r['gamma'] == 0]
            assert len(rs) == len(SEEDS)
            line.append(f'{k}:{np.mean([deff(r["eig_raw"]) for r in rs]):.1f}/{np.mean([tuned(r) for r in rs]):.3f}')
        print(f'  {ds} {top}: ' + ' '.join(line))

print('strictly decreasing deff sweeps (raw kernel), 14 damping rates:')
for ds in ['digits', 'fashion', 'blood']:
    n = 0; up = []
    for s in SEEDS:
        for a in ENT:
            rs = sorted([r for r in M['rows'] if r['ds'] == ds and r['seed'] == s and r['ans'] == a], key=lambda r: r['gamma'])
            dv = np.array([deff(r['eig_raw']) for r in rs]); inc = np.diff(dv) >= 0
            n += not inc.any()
            if inc.any(): up.append(a)
    print(f'  {ds}: {n}/{7 * len(SEEDS)} strictly decreasing; non-monotone ansatze: {sorted(set(up))}')
