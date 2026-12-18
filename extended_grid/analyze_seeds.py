"""Extended-grid statistics with the seed as the unit of replication (paper Secs. V A, V D, V E).

The seven entangled ansatze within one seed share the data split, PCA fit and label
corruption, so they are not independent. Every interval here is a seed-cluster
bootstrap (resample seeds, keep all ansatze of a resampled seed), and every test is a
two-sided Wilcoxon signed-rank test on the per-seed means.

usage: python analyze_seeds.py grid_main.pkl grid_ent.pkl feat_main.csv feat_ent.csv
"""
import sys, csv, pickle, itertools
import numpy as np
from scipy.stats import wilcoxon, spearmanr

M = pickle.load(open(sys.argv[1], 'rb')); E = pickle.load(open(sys.argv[2], 'rb'))
FM = list(csv.DictReader(open(sys.argv[3]))) if sys.argv[3] != '-' else None
FE = list(csv.DictReader(open(sys.argv[4]))) if sys.argv[4] != '-' else None
CS = M['CS']; I10 = int(np.argmin(np.abs(CS - 10))); assert abs(CS[I10] - 10) < 1e-9
ENT = ['chain', 'ring', 'all2all', 'star', 'brick', 'cz_ring', 'rand']
DS = ['digits', 'fashion', 'blood']
SEEDS = sorted(set(r['seed'] for r in M['rows'])); NS = len(SEEDS)
G = sorted(set(r['gamma'] for r in M['rows'])); assert len(G) == 14
IDX = {(r['ds'], r['seed'], r['ans'], r['gamma']): r for r in M['rows']}
assert len(IDX) == len(M['rows']) == 3 * NS * 8 * 14, (len(IDX), NS)
rng = np.random.default_rng(0)
print(f'{NS} seeds: {SEEDS[0]}..{SEEDS[-1]}')


def deff(w):
    w = np.clip(w, 0, None); return w.sum() ** 2 / (w ** 2).sum()


def tuned(r, k='raw'):
    te, _, cv, _ = r[k]; return te[int(np.argmax(cv))]


def seed_stats(x):
    """x: (n_seeds, n_ansatze). Mean, seed-cluster bootstrap CI, Wilcoxon on seed means."""
    x = np.asarray(x, float); sm = x.mean(1)
    b = sm[rng.integers(0, len(sm), (20000, len(sm)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = wilcoxon(sm).pvalue if np.any(sm != 0) else 1.0
    return dict(mean=x.mean(), lo=lo, hi=hi, p=p, seeds_pos=int((sm > 0).sum()),
                sweeps_pos=float((x > 0).mean()), sm=sm)


def fmt(st):
    return (f"{st['mean']:+.3f} [{st['lo']:+.3f},{st['hi']:+.3f}] p={st['p']:.2g} "
            f"seeds>0 {st['seeds_pos']}/{NS} sweeps>0 {st['sweeps_pos']:.0%}")


# ---------------------------------------------------------------- Table X
print('\n== Noise vs tuned regularizer (Table X) ==')
for kern in ['raw', 'cos']:
    for ds in DS:
        Q = {k: np.zeros((NS, 7)) for k in ['n10', 'tC', 'nt', 'or']}
        for si, s in enumerate(SEEDS):
            for ai, a in enumerate(ENT):
                rs = [IDX[(ds, s, a, g)] for g in G]
                te = np.array([r[kern][0] for r in rs]); cv = np.array([r[kern][2] for r in rs])
                g10 = int(np.argmax(cv[:, I10])); c0 = int(np.argmax(cv[0]))
                gj, cj = np.unravel_index(np.argmax(cv), cv.shape)
                Q['n10'][si, ai] = te[g10, I10] - te[0, I10]
                Q['tC'][si, ai] = te[0, c0] - te[0, I10]
                Q['nt'][si, ai] = te[gj, cj] - te[0, c0]
                Q['or'][si, ai] = te.max() - te[0].max()
        print(f'{kern} {ds}')
        for k in Q:
            st = seed_stats(Q[k]); print(f'   {k:3s} {fmt(st)}')
        if kern == 'raw':
            print('   per-seed nt:', np.round(Q['nt'].mean(1), 3))

print('\nmedian test-optimal C per gamma (raw, entangled):')
for ds in DS:
    print(' ', ds, {g: float(f"{np.median([CS[int(np.argmax(IDX[(ds, s, a, g)]['raw'][0]))] for s in SEEDS for a in ENT]):.3g}")
                    for g in [0.0, 0.2, 0.9]})

# ---------------------------------------------------------------- KRR oracle gain
F = {(r['ds'], int(r['seed']), r['ans'], round(float(r['gamma']), 3)): r for r in FM} if FM else None
if F: print('\nKRR (ridge by CV): best over gamma minus gamma=0, per sweep')
for ds in DS if F else []:
    x = np.array([[max(float(F[(ds, s, a, round(g, 3))]['krr_cv']) for g in G) - float(F[(ds, s, a, 0.0)]['krr_cv'])
                   for a in ENT] for s in SEEDS])
    print(f'  {ds}: {fmt(seed_stats(x))}')

# ---------------------------------------------------------------- entanglement
print('\n== Entangled minus product, C tuned per kernel, gamma=0 ==')
for ds in DS:
    x = np.array([[tuned(IDX[(ds, s, a, 0.0)]) - tuned(IDX[(ds, s, 'product', 0.0)]) for a in ENT] for s in SEEDS])
    print(f'  {ds}: {fmt(seed_stats(x))}  sweeps>0 {int((x > 0).sum())}/{x.size}')

FEi = {(r['ds'], int(r['seed']), r['ans'], round(float(r['gamma']), 3)): r for r in FE} if FE else None
mw = lambda ds, s, a: float(FEi[(ds, s, a, 0.0)]['mw']) if FEi else float('nan')
print('\nZZ(phi) sweep, gamma=0, means over seeds: k Q deff acc_tuned')
for ds in ['digits', 'fashion']:
    for top in ['ring', 'all2all']:
        out = []
        for k in range(9):
            a = f'zz_{top}_phi{k}'
            rs = [r for r in E['rows'] if r['ds'] == ds and r['ans'] == a and r['gamma'] == 0]
            assert len(rs) == NS, (a, len(rs))
            q = np.mean([mw(ds, r['seed'], a) for r in rs])
            out.append(f"{k}:{q:.2f}/{np.mean([deff(r['eig_raw']) for r in rs]):.1f}/{np.mean([tuned(r) for r in rs]):.3f}")
        print(f'  {ds} {top}: ' + ' '.join(out))
        if top == 'ring':
            acc = np.array([[tuned(next(r for r in E['rows'] if r['ds'] == ds and r['seed'] == s and r['gamma'] == 0
                                        and r['ans'] == f'zz_{top}_phi{k}')) for k in range(9)] for s in SEEDS])
            d8 = acc[:, 8] - acc[:, 0]
            print(f'     ring k=8 minus k=0 per seed: mean {d8.mean():+.3f}, >0 in {int((d8 > 0).sum())}/{NS}, p={wilcoxon(d8).pvalue:.2g}')
        qs = [np.mean([mw(ds, s, f'zz_{top}_phi{k}') for s in SEEDS]) for k in range(9)]
        ds_ = [np.mean([deff(r['eig_raw']) for r in E['rows'] if r['ds'] == ds and r['gamma'] == 0
                        and r['ans'] == f'zz_{top}_phi{k}']) for k in range(9)]
        print(f'     Spearman(Q, deff) over k: {spearmanr(qs, ds_).correlation:+.3f}')

# ---------------------------------------------------------------- monotonicity
print('\n== Strictly decreasing deff over the 14 damping rates ==')
for ds in DS:
    nr = nc = 0; bad = set(); ups = 0
    for s in SEEDS:
        for a in ENT:
            dv = np.array([deff(IDX[(ds, s, a, g)]['eig_raw']) for g in G])
            inc = np.diff(dv) >= 0; nr += not inc.any(); ups += inc.sum()
            if inc.any(): bad.add(a)
            if F:
                cv = np.array([float(F[(ds, s, a, round(g, 3))]['cen_deff']) for g in G])
                nc += not (np.diff(cv) >= 0).any()
    print(f'  {ds}: raw {nr}/{NS * 7}, centered {nc}/{NS * 7}, upticks {ups}, non-monotone ansatze {sorted(bad)}')


# ---------------------------------------------------------------- LOAO
def loao(X, y, lab):
    pred = np.empty_like(y)
    for a in np.unique(lab):
        t = lab == a
        coef = np.linalg.lstsq(X[~t], y[~t], rcond=None)[0]; pred[t] = X[t] @ coef
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def cub(x):
    return np.stack([x, x ** 2, x ** 3], 1)


print('\n== Leave-one-ansatz-out R^2, pooled residuals within seed, mean (sd) over seeds ==')
for ds in DS:
    sc = []
    for s in SEEDS:
        rs = [IDX[(ds, s, a, g)] for a in ENT for g in G]
        lab = np.array([r['ans'] for r in rs]); w = np.array([np.clip(r['eig_raw'], 0, None) for r in rs])
        de = np.array([deff(x) for x in w]); y = np.array([r['raw'][0] for r in rs])
        ridge = (w[:, :, None] / (w[:, :, None] + 1 / CS)).sum(1)
        one = np.ones((len(rs) * len(CS), 1)); L = np.repeat(lab, len(CS))
        lr = np.log(ridge).ravel(); lc = np.tile(np.log(CS), len(rs)); ld = np.repeat(np.log(de), len(CS))
        sc.append([
            loao(np.hstack([np.ones((len(rs), 1)), cub(np.log(de))]), y[:, I10], lab),
            loao(np.hstack([one, cub(lr)]), y.ravel(), L),
            loao(np.hstack([one, cub(lc)]), y.ravel(), L),
            loao(np.hstack([one, cub(lc), cub(ld), (lc * ld)[:, None]]), y.ravel(), L)])
    sc = np.array(sc)
    print(f'  {ds}: log deff @C=10 {sc[:, 0].mean():.3f} ({sc[:, 0].std():.3f}) | log d_1/C {sc[:, 1].mean():.3f} ({sc[:, 1].std():.3f})'
          f' | log C {sc[:, 2].mean():.3f} | log C + log deff {sc[:, 3].mean():.3f}')


# ---------------------------------------------------------------- matched pairs
def shape(w):
    w = np.clip(w, 1e-12, None); p = w / w.sum(); d = 1 / (p ** 2).sum(); k = np.arange(2, 31)
    return [p[0], np.polyfit(np.log(k), np.log(w[k - 1]), 1)[0], p[10:].sum(),
            np.log(np.exp(-(p * np.log(p)).sum()) / d), np.log(1 / (p ** 3).sum() ** 0.5 / d)]


print('\n== Matched-deff pairs at C=10 (different ansatze, same dataset and seed) ==')
for ds in DS:
    md, rd, sd, nm = [], [], [], 0
    per_seed_m, per_seed_r = [], []
    allshape = np.array([shape(IDX[(ds, s, a, g)]['eig_raw']) for s in SEEDS for a in ENT for g in G])
    mu, sdv = allshape.mean(0), allshape.std(0)
    for s in SEEDS:
        rs = [IDX[(ds, s, a, g)] for a in ENT for g in G]
        ld = np.log([deff(r['eig_raw']) for r in rs]); acc = np.array([r['raw'][0][I10] for r in rs])
        sh = (np.array([shape(r['eig_raw']) for r in rs]) - mu) / sdv
        ms, rr = [], []
        for i, j in itertools.combinations(range(len(rs)), 2):
            if rs[i]['ans'] == rs[j]['ans']: continue
            da = abs(acc[i] - acc[j]); rr.append(da)
            if abs(ld[i] - ld[j]) < 0.05:
                ms.append(da); md.append(da); sd.append(np.linalg.norm(sh[i] - sh[j]))
        rd += rr; per_seed_m.append(np.mean(ms)); per_seed_r.append(np.mean(rr))
    md, sd = np.array(md), np.array(sd); t = np.quantile(sd, [1 / 3, 2 / 3])
    diff = np.array(per_seed_r) - np.array(per_seed_m)
    print(f'  {ds}: {len(md)} pairs, matched {md.mean():.3f}, all cross-ansatz {np.mean(rd):.3f}, '
          f'random minus matched > 0 in {int((diff > 0).sum())}/{NS} seeds (p={wilcoxon(diff).pvalue:.2g}); '
          f'Spearman(shape, |dacc|) {spearmanr(sd, md).correlation:+.2f}; tertiles {md[sd <= t[0]].mean():.3f} / {md[sd > t[1]].mean():.3f}')
