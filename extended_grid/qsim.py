"""Batched NumPy density-matrix simulator of the feature circuit (all ansatze, amplitude damping, CNOT/CZ/ZZ entanglers)."""
import numpy as np

NQ = 6
D = 2 ** NQ


def _apply_1q(rho, U, q, n=NQ):
    # rho (B,d,d), U (B,2,2): rho <- U rho U^dag on qubit q
    B, d, _ = rho.shape
    a, c = 2 ** q, 2 ** (n - q - 1)
    r = rho.reshape(B, a, 2, c, d)
    r = np.einsum('bij,bajcx->baicx', U, r).reshape(B, d, d)
    r = r.reshape(B, d, a, 2, c)
    r = np.einsum('bxajc,bij->bxaic', r, U.conj()).reshape(B, d, d)
    return r


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    U = np.zeros((len(t), 2, 2), complex)
    U[:, 0, 0] = c; U[:, 0, 1] = -s; U[:, 1, 0] = s; U[:, 1, 1] = c
    return U


def _rz(t):
    U = np.zeros((len(t), 2, 2), complex)
    U[:, 0, 0] = np.exp(-0.5j * t); U[:, 1, 1] = np.exp(0.5j * t)
    return U


def _bits(n=NQ):
    idx = np.arange(2 ** n)
    return np.stack([(idx >> (n - 1 - q)) & 1 for q in range(n)])  # (n,d)


BITS = _bits()


def _apply_perm(rho, perm):
    # unitary permutation P|k> = |perm[k]| ; rho <- P rho P^T
    inv = np.argsort(perm)
    return rho[:, inv][:, :, inv]


def _cnot_perm(a, b):
    idx = np.arange(D)
    flip = BITS[a] == 1
    out = idx.copy()
    out[flip] = idx[flip] ^ (1 << (NQ - 1 - b))
    return out


def _apply_diag(rho, phase):
    return rho * phase[None, :, None] * phase.conj()[None, None, :]


def _ad(rho, g, q):
    B, d, _ = rho.shape
    E0 = np.array([[1, 0], [0, np.sqrt(1 - g)]], complex)
    E1 = np.array([[0, np.sqrt(g)], [0, 0]], complex)
    out = 0
    for E in (E0, E1):
        out = out + _apply_1q(rho, np.broadcast_to(E, (B, 2, 2)), q)
    return out


def states(Z, theta, gates, gamma, NL=2):
    """Z (B,NQ) encoded inputs. gates: list of (kind, a, b, phi) applied in layer 0.
    kind in {'cnot','cz','zz'}. Returns rho (B,D,D)."""
    B = len(Z)
    rho = np.zeros((B, D, D), complex); rho[:, 0, 0] = 1
    for l in range(NL):
        for i in range(NQ):
            rho = _apply_1q(rho, _ry(Z[:, i] + theta[l, i]), i)
            rho = _apply_1q(rho, _rz(0.7 * Z[:, i]), i)
        if l == 0:
            for (kind, a, b, phi) in gates:
                if kind == 'cnot':
                    rho = _apply_perm(rho, _cnot_perm(a, b))
                elif kind == 'cz':
                    ph = np.where((BITS[a] & BITS[b]) == 1, -1.0, 1.0).astype(complex)
                    rho = _apply_diag(rho, ph)
                elif kind == 'zz':  # IsingZZ(phi)=exp(-i phi/2 Z_a Z_b)
                    zz = (1 - 2 * BITS[a]) * (1 - 2 * BITS[b])
                    rho = _apply_diag(rho, np.exp(-0.5j * phi * zz))
        if gamma > 0:
            for i in range(NQ):
                rho = _ad(rho, gamma, i)
    return rho


def gram(rho):
    V = rho.reshape(len(rho), -1)
    return np.real(V @ V.conj().T)


def meyer_wallach(rho):
    # for pure states: Q = 2(1 - mean_q Tr rho_q^2)
    B = len(rho); pur = []
    for q in range(NQ):
        a, c = 2 ** q, 2 ** (NQ - q - 1)
        r = rho.reshape(B, a, 2, c, a, 2, c)
        rq = np.einsum('bxiyxjy->bij', r)
        pur.append(np.real(np.einsum('bij,bji->b', rq, rq)))
    return 2 * (1 - np.mean(pur, axis=0))


def ansatz_gates(name, seed=0, phi=None):
    ring = [(i, (i + 1) % NQ) for i in range(NQ)]
    a2a = [(i, j) for i in range(NQ) for j in range(i + 1, NQ)]
    if name == 'product': return []
    if name == 'chain': return [('cnot', i, i + 1, 0) for i in range(NQ - 1)]
    if name == 'ring': return [('cnot', a, b, 0) for a, b in ring]
    if name == 'all2all': return [('cnot', a, b, 0) for a, b in a2a]
    if name == 'star': return [('cnot', 0, j, 0) for j in range(1, NQ)]
    if name == 'brick':
        return [('cnot', i, i + 1, 0) for i in range(0, NQ - 1, 2)] + \
               [('cnot', i, i + 1, 0) for i in range(1, NQ - 1, 2)]
    if name == 'cz_ring': return [('cz', a, b, 0) for a, b in ring]
    if name == 'rand':
        r = np.random.default_rng(1000 + seed)
        pick = r.choice(len(a2a), 6, replace=False)
        out = []
        for k in pick:
            a, b = a2a[k]
            if r.random() < 0.5: a, b = b, a
            out.append(('cnot', a, b, 0))
        return out
    if name == 'zz_ring': return [('zz', a, b, phi) for a, b in ring]
    if name == 'zz_all2all': return [('zz', a, b, phi) for a, b in a2a]
    raise ValueError(name)
