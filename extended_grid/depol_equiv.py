"""Numerical check of Proposition 2: SVC(K_p, C) and SVC(K, (1-p)^2 C) give identical predictions (720 cases)."""
import sys, os
import numpy as np
from sklearn.svm import SVC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen
NC = 150; D = 64
tot = agree = 0; maxdiff = 0
for ds in ['digits', 'fashion', 'blood']:
    for s in range(5):
        d = gen.prep(ds, s)
        for a in ['ring', 'all2all', 'cz_ring']:
            K = np.load(gen.fname(ds, s, a, None, 0.0))['K']
            for p in [0.1, 0.3, 0.5, 0.8]:
                Kp = (1 - p) ** 2 * K + p * (2 - p) / D
                for C in [0.3, 1, 10, 100]:
                    c1 = SVC(kernel='precomputed', C=C, tol=1e-8).fit(Kp[:NC, :NC], d['ytr'])
                    c2 = SVC(kernel='precomputed', C=(1 - p) ** 2 * C, tol=1e-8).fit(K[:NC, :NC], d['ytr'])
                    y1, y2 = c1.predict(Kp[NC:, :NC]), c2.predict(K[NC:, :NC])
                    f1 = c1.decision_function(Kp[NC:, :NC]); f2 = c2.decision_function(K[NC:, :NC])
                    tot += 1; agree += (y1 == y2).all(); maxdiff = max(maxdiff, np.abs(f1 - f2).max())
print(f'identical test predictions in {agree}/{tot} (dataset,seed,ansatz,p,C) cases; max |decision diff| {maxdiff:.2e}')
