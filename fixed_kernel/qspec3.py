"""Amplitude-damping sweep at fixed C=10 on Digits (6 qubits, 25% label noise): deff, train and test accuracy per damping rate (Table V)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr

np.random.seed(0); rng=np.random.default_rng(0)
NQ=6
X,y=load_digits(return_X_y=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Ztr,Zte=enc(Xtr),enc(Xte)
itr=rng.permutation(len(Ztr))[:150]; Ztr,ytr=Ztr[itr],ytr[itr]
ite=rng.permutation(len(Zte))[:250]; Zte,yte=Zte[ite],yte[ite]
ytr_clean=ytr.copy()
flip=rng.random(len(ytr))<0.25; ytr=ytr.copy(); ytr[flip]=rng.integers(0,10,flip.sum())
Zall=np.vstack([Ztr,Zte]); ntr=len(Ztr)
print(f"ntr={ntr} nte={len(Zte)} NQ={NQ} label_noise flipped {flip.sum()}",flush=True)
NL=2; theta=0.5*rng.standard_normal((NL,NQ))
EDGES={'product':[], 'chain':[[(i,i+1) for i in range(NQ-1)]],
 'ring':[[(i,(i+1)%NQ) for i in range(NQ)]],
 'all2all':[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]]}
def make(noise):
    dev=qml.device("default.mixed",wires=NQ)
    @qml.qnode(dev)
    def circ(x,edges):
        for l in range(NL):
            for i in range(NQ): qml.RY(x[i]+theta[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
            if l<len(edges):
                for (a,b) in edges[l]: qml.CNOT(wires=[a,b])
            if noise>0:
                for i in range(NQ): qml.AmplitudeDamping(noise,wires=i)
        return qml.density_matrix(wires=range(NQ))
    return circ
def kspec(edges,noise):
    circ=make(noise)
    V=np.stack([np.asarray(circ(z,edges)).reshape(-1) for z in Zall])  # (N,d^2) complex
    K=np.real(V@V.conj().T)                                            # BLAS, fast
    Ktr=K[:ntr,:ntr]; w=np.clip(np.linalg.eigvalsh(Ktr),1e-12,None)
    d_eff=(w.sum()**2)/(w**2).sum(); p=w/w.sum(); H=-(p*np.log(p)).sum()
    Yc=np.eye(10)[ytr_clean]; Yc=Yc-Yc.mean(0); T=Yc@Yc.T
    Kc=Ktr-Ktr.mean(); KTA=(Kc*T).sum()/(np.linalg.norm(Kc)*np.linalg.norm(T)+1e-12)
    return K,d_eff,H,KTA
def acc(K):
    clf=SVC(kernel='precomputed',C=10).fit(K[:ntr,:ntr],ytr)
    return clf.score(K[:ntr,:ntr],ytr), clf.score(K[ntr:,:ntr],yte)
print("\n=== (a) entanglement profiles (noiseless, noisy labels) ===",flush=True)
print(f"{'profile':>8} | {'d_eff':>6} | {'Hspec':>6} | {'KTA':>6} | {'train':>6} | {'test':>6}",flush=True)
rows=[]
for name,ed in EDGES.items():
    K,de,H,kta=kspec(ed,0.0); tr,te=acc(K); rows.append((name,de,H,kta,tr,te))
    print(f"{name:>8} | {de:>6.2f} | {H:>6.3f} | {kta:>6.3f} | {tr:>6.3f} | {te:>6.3f}",flush=True)
A=np.array([[r[1],r[2],r[3],r[5]] for r in rows])
for j,nm in enumerate(['d_eff','Hspec','KTA']):
    print(f"Spearman({nm:>5}, test) = {spearmanr(A[:,j],A[:,3]).correlation:+.3f}",flush=True)
print("\n=== (b) amplitude-damping sweep (SWEET SPOT?) ===",flush=True)
for ans in ['ring','all2all']:
    print(f"\n-- ansatz={ans} --",flush=True)
    print(f"{'noise':>6} | {'d_eff':>6} | {'KTA':>6} | {'train':>6} | {'test':>6}",flush=True)
    base=None; best=(-1,None)
    for nz in [0.0,0.03,0.06,0.1,0.15,0.2,0.3,0.45]:
        K,de,H,kta=kspec(EDGES[ans],nz); tr,te=acc(K)
        if base is None: base=te
        if te>best[0]: best=(te,nz)
        d=te-base; tag=" <-noiseless" if nz==0 else (f" (+{d:.3f})" if d>=0 else f" ({d:.3f})")
        print(f"{nz:>6.2f} | {de:>6.2f} | {kta:>6.3f} | {tr:>6.3f} | {te:>6.3f}{tag}",flush=True)
    print(f"  best test={best[0]:.3f} @ noise={best[1]} (vs noiseless {best[0]-base:+.3f})",flush=True)
