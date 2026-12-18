"""Anisotropy of each noise channel on the data (Proposition 3): for every sweep
(dataset, seed, ansatz) and damping rate gamma, compare the centered training Gram
matrix of the noisy kernel, H K_gamma H, with that of the noiseless kernel, H K_0 H.
An isotropic channel gives H K_gamma H = c H K_0 H exactly. We record
  aniso = 1 - cos^2(H K_gamma H, H K_0 H)   (Frobenius cosine; 0 iff proportional)
  c     = <H K_gamma H, H K_0 H>_F / ||H K_0 H||_F^2   (best isotropic scale)
and the kernel-target alignment of the centered kernel with the noisy training
labels (A_noisy), the clean training labels (A_clean) and, on the test block, the
test labels (A_test).
usage: python aniso.py   (reads cache/ written by gen.py, writes aniso_main.csv)"""
import os, csv
import numpy as np
import gen

NC = 150
H = np.eye(NC) - np.ones((NC, NC)) / NC


def align(Kc, y, ncls):
    Y = np.eye(ncls)[y]; Y = Y - Y.mean(0); T = Y @ Y.T
    return np.sum(Kc * T) / (np.linalg.norm(Kc) * np.linalg.norm(T))


rows = []
for ds in ['digits', 'fashion', 'blood']:
    for s in range(gen.NSEED):
        dd = gen.prep(ds, s); ncls = int(dd['C'])
        nt = len(dd['yte']); Ht = np.eye(nt) - np.ones((nt, nt)) / nt
        for a in gen.ANS_MAIN:
            K0 = H @ np.load(gen.fname(ds, s, a, None, 0.0))['K'][:NC, :NC] @ H
            for g in gen.GAMMAS:
                Kfull = np.load(gen.fname(ds, s, a, None, g))['K']
                Kg = H @ Kfull[:NC, :NC] @ H
                Kt = Ht @ Kfull[NC:, NC:] @ Ht
                ip = np.sum(Kg * K0); n0 = np.sum(K0 * K0); ng = np.sum(Kg * Kg)
                rows.append(dict(ds=ds, seed=s, ans=a, gamma=g, aniso=1 - ip ** 2 / (n0 * ng), c=ip / n0,
                                 A_noisy=align(Kg, dd['ytr'], ncls), A_clean=align(Kg, dd['ytr_clean'], ncls),
                                 A_test=align(Kt, dd['yte'], ncls)))
assert len(rows) == 3 * gen.NSEED * len(gen.ANS_MAIN) * len(gen.GAMMAS)
with open(os.path.join(gen.ROOT, 'aniso_main.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('ok', len(rows))
