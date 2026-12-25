"""Noise injection versus a C sweep versus explicit spectral shrinkage K -> U diag(lambda^alpha) U^T on one Digits configuration (Sec. V E)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
np.random.seed(0); rng=np.random.default_rng(0); NQ=6; NL=2; theta=0.5*rng.standard_normal((NL,NQ))
X,y=load_digits(return_X_y=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Ztr,Zte=enc(Xtr),enc(Xte)
itr=rng.permutation(len(Ztr))[:150]; Ztr,ytr=Ztr[itr],ytr[itr]
ite=rng.permutation(len(Zte))[:160]; Zte,yte=Zte[ite],yte[ite]
nc=len(Ztr); Zall=np.vstack([Ztr,Zte]); yc=ytr.copy(); fl=rng.random(nc)<0.25; yc[fl]=rng.integers(0,10,fl.sum())
edges=[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]]
def Kfull(nz):
    dev=qml.device("default.mixed",wires=NQ)
    @qml.qnode(dev)
    def c(x):
        for l in range(NL):
            for i in range(NQ): qml.RY(x[i]+theta[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
            if l==0:
                for (a,b) in edges[0]: qml.CNOT(wires=[a,b])
            if nz>0:
                for i in range(NQ): qml.AmplitudeDamping(nz,wires=i)
        return qml.density_matrix(wires=range(NQ))
    V=np.stack([np.asarray(c(z)).reshape(-1) for z in Zall]); return np.real(V@V.conj().T)
def deff(Ktr): w=np.clip(np.linalg.eigvalsh(Ktr),1e-12,None); return (w.sum()**2)/(w**2).sum()
def bestC(K):
    best=0
    for C in [0.1,0.3,1,3,10,30,100]:
        s=SVC(kernel='precomputed',C=C).fit(K[:nc,:nc],yc).score(K[nc:,:nc],yte); best=max(best,s)
    return best
print("=== (A) NOISE INJECTION frontier (best over C) ===",flush=True)
K0=Kfull(0.0)
for nz in [0.0,0.1,0.2,0.3,0.45,0.6]:
    K=Kfull(nz); print(f"p={nz:.2f} d_eff={deff(K[:nc,:nc]):.2f} best_test={bestC(K):.3f}",flush=True)
print("\n=== (B) ordinary tuning: NOISELESS kernel, sweep C only ===",flush=True)
print(f"noiseless d_eff={deff(K0[:nc,:nc]):.2f} best_test_over_C={bestC(K0):.3f}",flush=True)
print("\n=== (C) explicit spectral shrinkage of noiseless kernel: K=U diag(λ^α)Uᵀ ===",flush=True)
w,U=np.linalg.eigh(K0); w=np.clip(w,1e-12,None)
for al in [1.0,1.5,2.0,3.0,5.0]:
    Ka=(U*(w**al))@U.T; print(f"alpha={al:.1f} d_eff={deff(Ka[:nc,:nc]):.2f} best_test={bestC(Ka):.3f}",flush=True)
print("\n=> if (A) reaches accuracy that (B) cannot, and tracks (C)'s d_eff-accuracy frontier, noise injection is spectral regularization (not a weak C-knob).",flush=True)
