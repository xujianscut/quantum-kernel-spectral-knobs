"""Per-kernel accuracy over 25 values of C (test, train, 5-fold CV on noisy labels) for raw and cosine kernels; writes grid_main.pkl / grid_ent.pkl.
usage: python feat2.py <grid> <n_proc>"""
import sys, os
import numpy as np
from multiprocessing import Pool
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen
from feat import PAT, NC

CS = np.logspace(-2, 4, 25)


def grid_acc(Ktr, ytr, Kte, yte, seed):
    nf = 5 if np.bincount(ytr).min() >= 5 else 3
    folds = list(StratifiedKFold(nf, shuffle=True, random_state=seed).split(np.zeros(len(ytr)), ytr))
    te, tr, cv, nsv = [], [], [], []
    for C in CS:
        clf = SVC(kernel='precomputed', C=C).fit(Ktr, ytr)
        te.append(clf.score(Kte, yte)); tr.append(clf.score(Ktr, ytr)); nsv.append(clf.n_support_.sum())
        cv.append(np.mean([SVC(kernel='precomputed', C=C).fit(Ktr[np.ix_(a, a)], ytr[a]).score(Ktr[np.ix_(b, a)], ytr[b])
                           for a, b in folds]))
    return np.array(te), np.array(tr), np.array(cv), np.array(nsv)


def one(fn):
    m = PAT.search(os.path.basename(fn))
    ds, s, tag, g = m.group(1), int(m.group(2)), m.group(3), float(m.group(4))
    d = gen.prep(ds, s); ytr, yte = d['ytr'], d['yte']
    K = np.load(fn)['K']
    out = dict(ds=ds, seed=s, ans=tag, gamma=g)
    out['raw'] = grid_acc(K[:NC, :NC], ytr, K[NC:, :NC], yte, s)
    dg = np.sqrt(np.diag(K)); Kn = K / np.outer(dg, dg)
    out['cos'] = grid_acc(Kn[:NC, :NC], ytr, Kn[NC:, :NC], yte, s)
    out['eig_raw'] = np.linalg.eigvalsh(K[:NC, :NC])[::-1]
    out['eig_cos'] = np.linalg.eigvalsh(Kn[:NC, :NC])[::-1]
    return out


if __name__ == '__main__':
    import pickle
    grid, npr = sys.argv[1], int(sys.argv[2])
    files = [gen.fname(*t) for t in gen.tasks(grid)]
    miss = [f for f in files if not os.path.exists(f)]
    assert not miss, f'{len(miss)} missing'
    with Pool(npr) as P:
        rows = P.map(one, files, chunksize=4)
    assert len(rows) == len(files) > 0
    pickle.dump(dict(CS=CS, rows=rows), open(os.path.join(gen.ROOT, f'grid_{grid}.pkl'), 'wb'))
    print('ok', len(rows))
