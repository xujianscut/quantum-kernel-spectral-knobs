"""Validation of qsim.py against PennyLane default.mixed and reproduction of the seed-0 collapse of the base grid."""
import sys, os, time
import numpy as np, pennylane as qml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qsim, gen
from sklearn.svm import SVC

d = gen.prep('digits', 0)
Z, theta = d['Z'], d['theta']
NQ = 6
def pl_states(edges_kind, g, Zs):
    dev = qml.device("default.mixed", wires=NQ)
    @qml.qnode(dev)
    def circ(x):
        for l in range(2):
            for i in range(NQ): qml.RY(x[i] + theta[l, i], wires=i); qml.RZ(x[i] * 0.7, wires=i)
            if l == 0:
                for (k, a, b, phi) in edges_kind:
                    if k == 'cnot': qml.CNOT(wires=[a, b])
                    elif k == 'cz': qml.CZ(wires=[a, b])
                    elif k == 'zz': qml.IsingZZ(phi, wires=[a, b])
            if g > 0:
                for i in range(NQ): qml.AmplitudeDamping(g, wires=i)
        return qml.density_matrix(wires=range(NQ))
    return np.stack([np.asarray(circ(z)) for z in Zs])

for a, phi in [('all2all', None), ('cz_ring', None), ('zz_ring', 0.7), ('rand', None), ('brick', None)]:
    for g in [0.0, 0.2]:
        gates = qsim.ansatz_gates(a, 0, phi)
        r1 = qsim.states(Z[:12], theta, gates, g); r2 = pl_states(gates, g, Z[:12])
        print(a, g, 'max|drho|=%.2e' % np.abs(r1 - r2).max(), flush=True)
t = time.time(); rho = qsim.states(Z, theta, qsim.ansatz_gates('all2all'), 0.2); print('310 states %.2fs' % (time.time() - t))
mw = qsim.meyer_wallach(qsim.states(Z[:5], theta, qsim.ansatz_gates('all2all'), 0.0)); print('MW all2all', mw)
mw = qsim.meyer_wallach(qsim.states(Z[:5], theta, [], 0.0)); print('MW product', mw)

# reproduce seeds.py seed0 collapse (COL grid, entangled 3 ansatze, C=10)
COL = [0.0, 0.1, 0.2, 0.3, 0.45]; nc = 150
rows = []
for a in ['product', 'chain', 'ring', 'all2all']:
    for g in COL:
        K = qsim.gram(qsim.states(Z, theta, qsim.ansatz_gates(a), g))
        w = np.clip(np.linalg.eigvalsh(K[:nc, :nc]), 1e-12, None); de = w.sum() ** 2 / (w ** 2).sum()
        acc = SVC(kernel='precomputed', C=10).fit(K[:nc, :nc], d['ytr']).score(K[nc:, :nc], d['yte'])
        rows.append((a, g, de, acc))
ent = np.array([r[0] != 'product' for r in rows]); de = np.array([r[2] for r in rows]); acc = np.array([r[3] for r in rows])
co = np.polyfit(np.log(de[ent]), acc[ent], 2); p = np.polyval(co, np.log(de[ent]))
print('seed0 R2 = %.3f (seeds.py: 0.86)' % (1 - ((acc[ent] - p) ** 2).sum() / ((acc[ent] - acc[ent].mean()) ** 2).sum()))
print('noiseless d_eff/test:', [(r[0], round(r[2], 1), round(r[3], 3)) for r in rows if r[1] == 0])
