"""Kernel cache for the extended grid: 3 datasets x 5 seeds x 8 ansatze x 14 damping rates (main) and the ZZ(phi) entangling-strength grid (ent).
usage: python gen.py <grid> <worker_id> <n_workers>   grid in {main,ent}"""
import sys, os, gzip, itertools, time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qsim

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'cache')
NQ, NL = 6, 2
GAMMAS = [0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9]
ANS_MAIN = ['product', 'chain', 'ring', 'all2all', 'star', 'brick', 'cz_ring', 'rand']
PHIS = list(np.linspace(0, np.pi / 2, 9))
G_ENT = [0.0, 0.1, 0.2, 0.3, 0.45]
NSEED = int(os.environ.get('NSEED', 20))   # independent data splits / circuit draws


def _idx(path):
    with open(path, 'rb') as f:
        b = f.read()
    if b[2] == 8 and b[3] == 3:
        n, r, c = np.frombuffer(b[4:16], '>i4'); return np.frombuffer(b[16:], np.uint8).reshape(n, r * c)
    n = np.frombuffer(b[4:8], '>i4')[0]; return np.frombuffer(b[8:], np.uint8)


def load(ds):
    if ds == 'digits':
        X, y = load_digits(return_X_y=True); return X.astype(float), y, 10
    if ds == 'fashion':
        p = os.path.join(ROOT, 'data/FashionMNIST/raw/')
        X = np.vstack([_idx(p + 'train-images-idx3-ubyte'), _idx(p + 't10k-images-idx3-ubyte')]) / 255.
        y = np.concatenate([_idx(p + 'train-labels-idx1-ubyte'), _idx(p + 't10k-labels-idx1-ubyte')])
        return X, y.astype(int), 10
    if ds == 'blood':
        d = np.load(os.path.join(ROOT, 'data/bloodmnist.npz'))
        X = d['train_images'].reshape(len(d['train_images']), -1).astype(float) / 255.
        return X, d['train_labels'].ravel().astype(int), 8
    raise ValueError(ds)


def prep(ds, seed):
    f = os.path.join(OUT, f'data_{ds}_s{seed}.npz')
    if os.path.exists(f):
        d = np.load(f); return d
    rng = np.random.default_rng(seed)
    theta = 0.5 * rng.standard_normal((NL, NQ))
    X, y, C = load(ds)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=seed, stratify=y)
    pca = PCA(NQ, random_state=seed).fit(Xtr); sc = StandardScaler().fit(pca.transform(Xtr))
    enc = lambda A: np.clip(sc.transform(pca.transform(A)), -3, 3) * 0.9
    Ztr, Zte = enc(Xtr), enc(Xte)
    itr = rng.permutation(len(Ztr))[:150]; Ztr, ytr = Ztr[itr], ytr[itr]
    ite = rng.permutation(len(Zte))[:160]; Zte, yte = Zte[ite], yte[ite]
    fl = rng.random(150) < 0.25; yn = ytr.copy(); yn[fl] = rng.integers(0, C, fl.sum())
    np.savez(f, Z=np.vstack([Ztr, Zte]), theta=theta, ytr_clean=ytr, ytr=yn, yte=yte, C=C)
    return np.load(f)


def tasks(grid):
    if grid == 'main':
        for ds, s, a, g in itertools.product(['digits', 'fashion', 'blood'], range(NSEED), ANS_MAIN, GAMMAS):
            yield (ds, s, a, None, g)
    elif grid == 'ent':
        for ds, s, a, k, g in itertools.product(['digits', 'fashion'], range(NSEED), ['zz_ring', 'zz_all2all'],
                                                range(len(PHIS)), G_ENT):
            yield (ds, s, a, k, g)


def fname(ds, s, a, k, g):
    tag = a if k is None else f'{a}_phi{k}'
    return os.path.join(OUT, f'K_{ds}_s{s}_{tag}_g{g:.3f}.npz')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    grid, wid, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    T = list(tasks(grid))
    # data prep done serially by worker 0 beforehand (see prep_all)
    for t in T[wid::nw]:
        fn = fname(*t)
        if os.path.exists(fn): continue
        ds, s, a, k, g = t
        d = prep(ds, s)
        phi = None if k is None else PHIS[k]
        rho = qsim.states(d['Z'], d['theta'], qsim.ansatz_gates(a, s, phi), g)
        K = qsim.gram(rho)
        extra = {}
        if g == 0.0:
            extra['mw'] = qsim.meyer_wallach(rho)
        np.savez(fn + '.tmp.npz', K=K, **extra)
        os.replace(fn + '.tmp.npz', fn)
