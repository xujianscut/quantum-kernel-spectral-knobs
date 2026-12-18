"""Tuned-regularizer control for the IBM Heron run (Sec. V J): select C separately
for the ideal and the hardware feature kernels by stratified 5-fold cross-validation
on the 50 noisy training labels (same 25-point C grid as the extended grid, first
maximum on ties), then score both on the same 80 test points. The fold assignment is
varied over 20 seeds as a sensitivity check.
usage: python hw_tuned.py hw_kawasaki_v2.npz"""
import sys
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold

d = np.load(sys.argv[1])
ideal, hw, yc, yte = d['ideal'], d['hw'], d['yc'], d['yte']
nc = len(yc)
CS = np.logspace(-2, 4, 25)


def run(F, fold_seed):
    K = F @ F.T; Ktr, Kte = K[:nc, :nc], K[nc:, :nc]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=fold_seed).split(np.zeros(nc), yc))
    cv = [np.mean([SVC(kernel='precomputed', C=C).fit(Ktr[np.ix_(a, a)], yc[a]).score(Ktr[np.ix_(b, a)], yc[b])
                   for a, b in folds]) for C in CS]
    C = CS[int(np.argmax(cv))]
    return C, SVC(kernel='precomputed', C=C).fit(Ktr, yc).score(Kte, yte)


for nm, F in [('ideal', ideal), ('hardware', hw)]:
    K = F @ F.T
    a10 = SVC(kernel='precomputed', C=10).fit(K[:nc, :nc], yc).score(K[nc:, :nc], yte)
    C0, a0 = run(F, 0)
    print(f'{nm}: C=10 acc {a10:.4f} ({round(a10*len(yte))}/{len(yte)}); CV-selected C {C0:.3g}, acc {a0:.4f} ({round(a0*len(yte))}/{len(yte)})')
diff = np.array([run(hw, s)[1] - run(ideal, s)[1] for s in range(20)])
print('hardware minus ideal over 20 fold seeds: mean %+.4f median %+.4f ties %d lower %d higher %d'
      % (diff.mean(), np.median(diff), np.sum(diff == 0), np.sum(diff < 0), np.sum(diff > 0)))
