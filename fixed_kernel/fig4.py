"""Kernel-PCA embedding and kernel spectrum versus damping rate (Fig. 4).

Uses the NumPy simulator of extended_grid/qsim.py with the feature circuit of the
paper (all-to-all CNOTs after the first layer only, amplitude damping after each layer).
usage: python fig4.py [out.pdf]"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA, KernelPCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'extended_grid'))
from qsim import NQ, ansatz_gates, gram, states

GAMMAS = [0.0, 0.1, 0.3, 0.45, 0.6]


def data():
    rng = np.random.default_rng(0)
    theta = 0.5 * rng.standard_normal((2, NQ))
    X, y = load_digits(return_X_y=True)
    X, y = X[y < 5], y[y < 5]                      # five classes for clarity
    Xtr, Xte, _, yte = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
    pca = PCA(NQ, random_state=0).fit(Xtr)
    sc = StandardScaler().fit(pca.transform(Xtr))
    Z = np.clip(sc.transform(pca.transform(Xte)), -3, 3) * 0.9
    pick = rng.permutation(len(Z))[:200]
    return Z[pick], yte[pick], theta


def deff(K):
    return np.trace(K) ** 2 / np.sum(K * K)


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'feature_geometry.pdf'
    Z, y, theta = data()
    K = {g: gram(states(Z, theta, ansatz_gates('all2all'), g)) for g in GAMMAS}
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8.5,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
                         'pdf.fonttype': 42})
    fig, ax = plt.subplots(1, 3, figsize=(6.02, 2.15), constrained_layout=True)
    cols = ['#2a6fdb', '#e8702a', '#2ca02c', '#8c4fb0', '#7f7f7f']
    embs = {g: KernelPCA(n_components=2, kernel='precomputed').fit_transform(K[g]) for g in (0.0, 0.45)}
    lo, hi = embs[0.0].min(0) - 0.05, embs[0.0].max(0) + 0.05      # same axes in (a) and (b)
    for a, (g, emb), tag in zip(ax, embs.items(), 'ab'):
        for c in range(5):
            a.scatter(*emb[y == c].T, s=9, color=cols[c], linewidths=0, label=str(c))
        a.set_title(rf'({tag}) $\gamma={g:g}$'); a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1])
        a.set_xlabel('kernel PC 1'); a.set_ylabel('kernel PC 2' if tag == 'a' else '')
    ax[0].legend(title='digit', title_fontsize=7.5, handletextpad=0.1, borderpad=0.3, labelspacing=0.2,
                 markerscale=1.5)
    for g, c in zip(GAMMAS, plt.cm.viridis(np.linspace(0, 0.88, len(GAMMAS)))):
        w = np.sort(np.clip(np.linalg.eigvalsh(K[g]), 1e-9, None))[::-1]
        ax[2].semilogy(np.arange(1, 41), w[:40] / w.sum(), color=c, lw=1.3, label=rf'$\gamma={g:g}$')
        print(f'gamma={g:g} deff={deff(K[g]):.2f} share of eigenvalues 1, 10, 40:',
              ' '.join(f'{w[k] / w.sum():.2e}' for k in (0, 9, 39)))
    ax[2].set_title('(c) kernel spectrum'); ax[2].set_xlabel('eigenvalue index')
    ax[2].set_ylabel(r'$\lambda_i/\sum_j\lambda_j$'); ax[2].legend(handlelength=1.2, borderpad=0.3, labelspacing=0.2)
    fig.savefig(out)
