"""Centered versus raw deff along the damping sweep and the collapse grid; depolarizing null on the centered kernel (Secs. V D, V F)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr

def deff_raw(K):
    w=np.clip(np.linalg.eigvalsh(K),1e-12,None)
    return (w.sum()**2)/(w**2).sum()

def deff_centered(K):
    n=K.shape[0]
    H=np.eye(n)-np.ones((n,n))/n
    Kc=H@K@H
    w=np.clip(np.linalg.eigvalsh(Kc),0,None)
    w=w[w>1e-10*w.max()]  # drop numerical near-zero noise
    return (w.sum()**2)/(w**2).sum()

# ---------- Part 0: algebraic sanity check on global depolarizing ----------
rng0=np.random.default_rng(0)
n0=30; D0=64
A=rng0.standard_normal((n0,D0))+1j*rng0.standard_normal((n0,D0))
K0=np.real(A@A.conj().T)  # some PSD-ish Gram-like matrix (not physical, just algebra check)
K0=(K0+K0.T)/2
w0=np.clip(np.linalg.eigvalsh(K0),1e-9,None); K0=K0*0+K0  # keep as is (already symmetric)
print("=== Part 0: depolarizing centered-d_eff invariance (synthetic K) ===")
for p in [0.0,0.1,0.3,0.5,0.7,0.9,0.99]:
    s=(1-p)**2; b=p*(2-p)/D0
    Kp=s*K0+b*np.ones((n0,n0))
    print(f"  p={p:.2f}  raw d_eff={deff_raw(Kp):8.3f}  centered d_eff={deff_centered(Kp):8.4f}")

# ---------- Part 1: amplitude-damping noise sweep (qspec3-style protocol) ----------
np.random.seed(0); rng=np.random.default_rng(0)
NQ=6; NL=2; theta=0.5*rng.standard_normal((NL,NQ))
X,y=load_digits(return_X_y=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Ztr,Zte=enc(Xtr),enc(Xte)
itr=rng.permutation(len(Ztr))[:150]; Ztr,ytr=Ztr[itr],ytr[itr]
ite=rng.permutation(len(Zte))[:250]; Zte,yte=Zte[ite],yte[ite]
ymask=rng.random(len(ytr))<0.25; ytr=ytr.copy(); ytr[ymask]=rng.integers(0,10,ymask.sum())
Zall=np.vstack([Ztr,Zte]); nc=len(Ztr)
edges_ring=[[(i,(i+1)%NQ) for i in range(NQ)]]
edges_a2a=[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]]
def kmat(edges,noise):
    dev=qml.device("default.mixed",wires=NQ)
    @qml.qnode(dev)
    def circ(x):
        for l in range(NL):
            for i in range(NQ): qml.RY(x[i]+theta[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
            if l<len(edges):
                for (a,b) in edges[l]: qml.CNOT(wires=[a,b])
            if noise>0:
                for i in range(NQ): qml.AmplitudeDamping(noise,wires=i)
        return qml.density_matrix(wires=range(NQ))
    V=np.stack([np.asarray(circ(z)).reshape(-1) for z in Zall])
    return np.real(V@V.conj().T)

print("\n=== Part 1: amplitude-damping noise sweep, all-to-all ansatz ===")
rows=[]
for p in [0.0,0.03,0.06,0.10,0.15,0.20,0.30,0.45]:
    K=kmat(edges_a2a,p)
    Ktr=K[:nc,:nc]
    dr=deff_raw(Ktr); dc=deff_centered(Ktr)
    clf=SVC(kernel='precomputed',C=10).fit(Ktr,ytr)
    acc=clf.score(K[nc:,:nc],yte)
    rows.append((p,dr,dc,acc))
    print(f"  p={p:.2f}  d_eff_raw={dr:7.2f}  d_eff_centered={dc:7.3f}  test_acc={acc:.3f}")
ps=np.array([r[0] for r in rows]); drs=np.array([r[1] for r in rows]); dcs=np.array([r[2] for r in rows]); accs=np.array([r[3] for r in rows])
print(f"  Spearman(raw d_eff, acc)      = {spearmanr(drs,accs).correlation:+.3f}")
print(f"  Spearman(centered d_eff, acc) = {spearmanr(dcs,accs).correlation:+.3f}")
print(f"  Spearman(raw d_eff, centered d_eff) = {spearmanr(drs,dcs).correlation:+.3f}")

# ---------- Part 2: cross-ansatz collapse grid (co_unify-style protocol) ----------
print("\n=== Part 2: cross-ansatz collapse grid (4 ansatze x 6 noise rates) ===")
ANS={'product':[], 'chain':[[(i,i+1) for i in range(NQ-1)]],
 'ring':edges_ring, 'all2all':edges_a2a}
NOISES=[0.0,0.05,0.1,0.2,0.3,0.45]
rows2=[]
for name,ed in ANS.items():
    for nz in NOISES:
        K=kmat(ed,nz); Ktr=K[:nc,:nc]
        dr=deff_raw(Ktr); dc=deff_centered(Ktr)
        clf=SVC(kernel='precomputed',C=10).fit(Ktr,ytr)
        acc=clf.score(K[nc:,:nc],yte)
        rows2.append((name,nz,dr,dc,acc))
        print(f"  {name:>8} p={nz:.2f}  d_eff_raw={dr:7.2f} d_eff_centered={dc:7.3f} acc={acc:.3f}")

names=np.array([r[0] for r in rows2]); dr2=np.array([r[2] for r in rows2]); dc2=np.array([r[3] for r in rows2]); ac2=np.array([r[4] for r in rows2])
ent=names!='product'
print(f"\n  Spearman(raw d_eff, acc), entangled      = {spearmanr(dr2[ent],ac2[ent]).correlation:+.3f}")
print(f"  Spearman(centered d_eff, acc), entangled = {spearmanr(dc2[ent],ac2[ent]).correlation:+.3f}")
ld=np.log(dr2[ent]); co=np.polyfit(ld,ac2[ent],2); pr=np.polyval(co,ld)
R2raw=1-((ac2[ent]-pr)**2).sum()/((ac2[ent]-ac2[ent].mean())**2).sum()
ldc=np.log(np.clip(dc2[ent],1e-6,None)); coc=np.polyfit(ldc,ac2[ent],2); prc=np.polyval(coc,ldc)
R2c=1-((ac2[ent]-prc)**2).sum()/((ac2[ent]-ac2[ent].mean())**2).sum()
print(f"  Global R2 (raw d_eff, quad fit), entangled      = {R2raw:.3f}")
print(f"  Global R2 (centered d_eff, quad fit), entangled = {R2c:.3f}")
print(f"  product mean centered d_eff = {dc2[~ent].mean():.3f}  mean raw d_eff = {dr2[~ent].mean():.3f}")
