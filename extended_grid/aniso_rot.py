"""Split the anisotropy of each channel (Proposition 3) into a spectral part and a
rotation part. With H K_0 H = U diag(l) U^T, write M = U^T (H K_gamma H) U.
  rot   = ||offdiag(M)||_F^2 / ||M||_F^2      eigenbasis rotation (0 for any spectral
                                              filter g(K_0), in particular for isotropic noise)
  shape = 1 - cos^2(diag(M), l)               reshaping of the spectrum in the fixed basis
usage: python aniso_rot.py   (reads cache/, writes aniso_rot_main.csv)"""
import os, csv
import numpy as np
import gen

NC = 150
H = np.eye(NC) - np.ones((NC, NC)) / NC
rows = []
for ds in ['digits', 'fashion', 'blood']:
    for s in range(gen.NSEED):
        for a in gen.ANS_MAIN:
            K0 = H @ np.load(gen.fname(ds, s, a, None, 0.0))['K'][:NC, :NC] @ H
            l, U = np.linalg.eigh(K0)
            for g in gen.GAMMAS:
                Kg = H @ np.load(gen.fname(ds, s, a, None, g))['K'][:NC, :NC] @ H
                M = U.T @ Kg @ U; dg = np.diag(M)
                rot = 1 - np.sum(dg ** 2) / np.sum(M ** 2)
                shape = 1 - (dg @ l) ** 2 / ((dg @ dg) * (l @ l))
                rows.append(dict(ds=ds, seed=s, ans=a, gamma=g, rot=rot, shape=shape))
assert len(rows) == 3 * gen.NSEED * len(gen.ANS_MAIN) * len(gen.GAMMAS)
with open(os.path.join(gen.ROOT, 'aniso_rot_main.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('ok', len(rows))
