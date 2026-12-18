"""Per-kernel spectral descriptors and classifier variants (fixed C, cross-validated C, cosine and centered kernels, kernel ridge).
usage: python feat.py <grid> <n_proc>"""
import sys, os, glob, re
import numpy as np
from multiprocessing import Pool
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen

NC = 150
CS = np.logspace(-2, 4, 13)
ALPHAS = np.logspace(-4, 2, 13)
PAT = re.compile(r'K_(\w+?)_s(\d+)_(.+?)_g([\d.]+)\.npz$')


def spec(Ktr):
    w = np.clip(np.linalg.eigvalsh(Ktr)[::-1], 1e-12, None)
    p = w / w.sum()
    deff = 1.0 / (p ** 2).sum()
    H = -(p * np.log(p)).sum()
    k = np.arange(2, 31)
    slope = np.polyfit(np.log(k), np.log(w[k - 1]), 1)[0]
    out = dict(deff=deff, erank=np.exp(H), top1=p[0], top3=p[:3].sum(), tail10=p[10:].sum(),
               slope=slope, renyi3=1.0 / (p ** 3).sum() ** 0.5, trace=w.sum())
    for gam in (1e-3, 1e-2, 1e-1):
        lam = w / NC
        out[f'dgam{gam:g}'] = (lam / (lam + gam)).sum()
    return out, p


def align(Ktr, y, C):
    Y = np.eye(C)[y]; Y = Y - Y.mean(0); T = Y @ Y.T
    Kc = Ktr - Ktr.mean()
    return (Kc * T).sum() / (np.linalg.norm(Kc) * np.linalg.norm(T) + 1e-12)


def svc_cv(Ktr, ytr, Kte, yte, seed):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    # some classes may have <5 samples after corruption -> fall back to 3 folds
    if np.bincount(ytr).min() < 5:
        skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    sc = []
    for C in CS:
        s = 0
        for a, b in skf.split(np.zeros(len(ytr)), ytr):
            s += SVC(kernel='precomputed', C=C).fit(Ktr[np.ix_(a, a)], ytr[a]).score(Ktr[np.ix_(b, a)], ytr[b])
        sc.append(s)
    Cb = CS[int(np.argmax(sc))]
    return SVC(kernel='precomputed', C=Cb).fit(Ktr, ytr).score(Kte, yte), Cb, max(sc) / skf.get_n_splits()


def krr_cv(Ktr, ytr, Kte, yte, C, seed):
    Y = np.eye(C)[ytr]
    skf = StratifiedKFold(5 if np.bincount(ytr).min() >= 5 else 3, shuffle=True, random_state=seed)
    sc = []
    for al in ALPHAS:
        s = 0
        for a, b in skf.split(np.zeros(len(ytr)), ytr):
            A = np.linalg.solve(Ktr[np.ix_(a, a)] + al * np.eye(len(a)), Y[a])
            s += (np.argmax(Ktr[np.ix_(b, a)] @ A, 1) == ytr[b]).mean()
        sc.append(s)
    al = ALPHAS[int(np.argmax(sc))]
    A = np.linalg.solve(Ktr + al * np.eye(len(Ktr)), Y)
    return (np.argmax(Kte @ A, 1) == yte).mean(), al


def one(fn):
    m = PAT.search(os.path.basename(fn))
    ds, s, tag, g = m.group(1), int(m.group(2)), m.group(3), float(m.group(4))
    d = gen.prep(ds, s); ytr, yte, C = d['ytr'], d['yte'], int(d['C'])
    z = np.load(fn); K = z['K']
    row = dict(ds=ds, seed=s, ans=tag, gamma=g)
    if 'mw' in z: row['mw'] = float(z['mw'].mean())
    # raw
    Ktr, Kte = K[:NC, :NC], K[NC:, :NC]
    sp, _ = spec(Ktr); row.update({f'raw_{k}': v for k, v in sp.items()})
    row['A'] = align(Ktr, ytr, C); row['A_clean'] = align(Ktr, d['ytr_clean'], C)
    clf = SVC(kernel='precomputed', C=10).fit(Ktr, ytr)
    row['svc10'] = clf.score(Kte, yte); row['svc10_train'] = clf.score(Ktr, ytr)
    row['svc_cv'], row['svc_cv_C'], row['svc_cv_val'] = svc_cv(Ktr, ytr, Kte, yte, s)
    row['krr_cv'], row['krr_cv_alpha'] = krr_cv(Ktr, ytr, Kte, yte, C, s)
    # cosine normalized
    dg = np.sqrt(np.diag(K)); Kn = K / np.outer(dg, dg)
    sp, _ = spec(Kn[:NC, :NC]); row.update({f'cos_{k}': v for k, v in sp.items()})
    row['cos_cv'], row['cos_cv_C'], row['cos_cv_val'] = svc_cv(Kn[:NC, :NC], ytr, Kn[NC:, :NC], yte, s)
    row['cos10'] = SVC(kernel='precomputed', C=10).fit(Kn[:NC, :NC], ytr).score(Kn[NC:, :NC], yte)
    # centered (train mean in feature space) + cosine normalized
    Kt = Kn[:NC, :NC]; Ks = Kn[NC:, :NC]
    rm = Kt.mean(0); mm = Kt.mean()
    Ktc = Kt - rm[None, :] - rm[:, None] + mm
    Ksc = Ks - Ks.mean(1, keepdims=True) - rm[None, :] + mm
    sp, _ = spec(Ktc); row.update({f'cen_{k}': v for k, v in sp.items()})
    row['cen_cv'], row['cen_cv_C'], _ = svc_cv(Ktc, ytr, Ksc, yte, s)
    row['purity_mean'] = float(np.diag(K).mean()); row['purity_std'] = float(np.diag(K).std())
    return row


if __name__ == '__main__':
    import csv
    grid, npr = sys.argv[1], int(sys.argv[2])
    files = [gen.fname(*t) for t in gen.tasks(grid)]
    miss = [f for f in files if not os.path.exists(f)]
    assert not miss, f'{len(miss)} kernels missing, e.g. {miss[:2]}'
    with Pool(npr) as P:
        rows = P.map(one, files, chunksize=4)
    assert len(rows) == len(files) and len(rows) > 0
    keys = sorted(set().union(*[r.keys() for r in rows]))
    out = os.path.join(gen.ROOT, f'feat_{grid}.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    print('wrote', out, len(rows))
