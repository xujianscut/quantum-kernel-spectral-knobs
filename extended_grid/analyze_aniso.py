"""Isotropic and anisotropic parts of amplitude damping (paper Prop. 3, Sec. V E).
usage: python analyze_aniso.py grid_main.pkl aniso_main.csv aniso_rot_main.csv"""
import sys, csv, pickle
import numpy as np
from scipy.stats import spearmanr

d = pickle.load(open(sys.argv[1], 'rb')); CS = d['CS']
A = {(r['ds'], int(r['seed']), r['ans'], float(r['gamma'])): r for r in csv.DictReader(open(sys.argv[2]))}
B = {(r['ds'], int(r['seed']), r['ans'], float(r['gamma'])): r for r in csv.DictReader(open(sys.argv[3]))}
SEEDS = sorted(set(r['seed'] for r in d['rows']))
ENT = ['chain', 'ring', 'all2all', 'star', 'brick', 'cz_ring', 'rand']
G = sorted(set(r['gamma'] for r in d['rows']))
idx = {(r['ds'], r['seed'], r['ans'], r['gamma']): r for r in d['rows']}
oracle = lambda r: r['raw'][0].max()
for ds in ['digits', 'fashion', 'blood']:
    prod = []
    for g in G:
        rs = [idx[(ds, s, a, g)] for s in SEEDS for a in ENT]
        ccv = np.array([CS[np.argmax(r['raw'][2])] for r in rs])
        c = np.array([float(A[(ds, r['seed'], r['ans'], g)]['c']) for r in rs])
        prod.append((np.median(ccv), np.exp(np.median(np.log(ccv * c)))))
    print(f'{ds}: median CV-selected C from {prod[0][0]:.3g} to {max(p[0] for p in prod):.3g}; '
          f'geometric median of c*C_cv in [{min(p[1] for p in prod):.2f}, {max(p[1] for p in prod):.2f}]')
    for g in [0.3, 0.9]:
        an = np.mean([float(A[(ds, s, a, g)]['aniso']) for s in SEEDS for a in ENT])
        rot = np.mean([float(B[(ds, s, a, g)]['rot']) for s in SEEDS for a in ENT])
        sh = np.mean([float(B[(ds, s, a, g)]['shape']) for s in SEEDS for a in ENT])
        print(f'   gamma={g}: anisotropy {an:.2f}, rotation {rot:.2f}, spectral shape {sh:.2f}')
    for nm, src, key in [('anisotropy', A, 'aniso'), ('rotation', B, 'rot'), ('shape', B, 'shape')]:
        w = []
        for g in G[1:]:
            x = [float(src[(ds, s, a, g)][key]) for s in SEEDS for a in ENT]
            y = [oracle(idx[(ds, s, a, g)]) - oracle(idx[(ds, s, a, 0.0)]) for s in SEEDS for a in ENT]
            w.append(spearmanr(x, y).correlation)
        print(f'   mean within-gamma Spearman({nm}, gain over best C at gamma=0): {np.mean(w):+.2f}')
