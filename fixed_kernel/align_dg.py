"""Alignment per ansatz and the deff / d_eta rank correlation along a damping sweep (Sec. V D)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr
np.random.seed(0); rng=np.random.default_rng(0); NQ=6; NL=2; theta=0.5*rng.standard_normal((NL,NQ))
X,y=load_digits(return_X_y=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Ztr=enc(Xtr); itr=rng.permutation(len(Ztr))[:150]; Ztr,ytr=Ztr[itr],ytr[itr]; nc=len(Ztr)
ycl=ytr.copy(); fl=rng.random(nc)<0.25; ycl[fl]=rng.integers(0,10,fl.sum())
Yc=np.eye(10)[ycl]; Yc=Yc-Yc.mean(0); T=Yc@Yc.T
ANS={'product':[], 'chain':[[(i,i+1) for i in range(NQ-1)]],
 'ring':[[(i,(i+1)%NQ) for i in range(NQ)]],'all2all':[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]]}
def K_of(edges,nz):
    dev=qml.device("default.mixed",wires=NQ)
    @qml.qnode(dev)
    def c(x):
        for l in range(NL):
            for i in range(NQ): qml.RY(x[i]+theta[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
            if l<len(edges):
                for (a,b) in edges[l]: qml.CNOT(wires=[a,b])
            if nz>0:
                for i in range(NQ): qml.AmplitudeDamping(nz,wires=i)
        return qml.density_matrix(wires=range(NQ))
    V=np.stack([np.asarray(c(z)).reshape(-1) for z in Ztr]); return np.real(V@V.conj().T)
def metrics(K):
    w=np.clip(np.linalg.eigvalsh(K),1e-12,None); deff=(w.sum()**2)/(w**2).sum()
    Kc=K-K.mean(); A=(Kc*T).sum()/(np.linalg.norm(Kc)*np.linalg.norm(T)+1e-12)
    dg={g:float((w/(w+g)).sum()) for g in [0.01,0.1,1.0]}
    return deff,A,dg
print("=== alignment A(K) and d_eff per ansatz (noiseless) ===",flush=True)
print(f"{'ansatz':>8} {'A(K)':>7} {'d_eff':>7}",flush=True)
for nm,ed in ANS.items():
    de,A,dg=metrics(K_of(ed,0.0)); print(f"{nm:>8} {A:>7.3f} {de:>7.2f}",flush=True)
print("\n=== d_eff vs d_gamma bridge across all2all noise sweep ===",flush=True)
des=[];dgs=[]
for nz in [0.0,0.1,0.2,0.3,0.45,0.6]:
    de,A,dg=metrics(K_of(ANS['all2all'],nz)); des.append(de); dgs.append(dg[0.1])
    print(f"p={nz:.2f} d_eff={de:.2f} d_gamma(0.1)={dg[0.1]:.2f}",flush=True)
print(f"corr(d_eff,d_gamma) over noise sweep = {np.corrcoef(des,dgs)[0,1]:.3f}, Spearman={spearmanr(des,dgs).correlation:.3f}",flush=True)
