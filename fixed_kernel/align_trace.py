"""Kernel-target alignment per ansatz and the alignment axis K_t=(1-t)K_product+t K_all2all (Sec. V D)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr
NQ=6; NL=2
ANS={'product':[], 'chain':[[(i,i+1) for i in range(NQ-1)]],'ring':[[(i,(i+1)%NQ) for i in range(NQ)]],
 'all2all':[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]]}
def seed_run(seed):
    rng=np.random.default_rng(seed); np.random.seed(seed); theta=0.5*rng.standard_normal((NL,NQ))
    X,y=load_digits(return_X_y=True)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=seed,stratify=y)
    pca=PCA(NQ,random_state=seed).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
    enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
    Ztr,Zte=enc(Xtr),enc(Xte)
    itr=rng.permutation(len(Ztr))[:150]; Ztr,ytr=Ztr[itr],ytr[itr]
    ite=rng.permutation(len(Zte))[:160]; Zte,yte=Zte[ite],yte[ite]
    nc=len(Ztr); Zall=np.vstack([Ztr,Zte])
    ycl=ytr.copy(); fl=rng.random(nc)<0.25; ycln=ycl.copy(); ycln[fl]=rng.integers(0,10,fl.sum())
    Yc=np.eye(10)[ycln]; Yc=Yc-Yc.mean(0); T=Yc@Yc.T
    def Kfull(ed,nz):
        dev=qml.device("default.mixed",wires=NQ)
        @qml.qnode(dev)
        def c(x):
            for l in range(NL):
                for i in range(NQ): qml.RY(x[i]+theta[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
                if l<len(ed):
                    for (a,b) in ed[l]: qml.CNOT(wires=[a,b])
                if nz>0:
                    for i in range(NQ): qml.AmplitudeDamping(nz,wires=i)
            return qml.density_matrix(wires=range(NQ))
        V=np.stack([np.asarray(c(z)).reshape(-1) for z in Zall]); return np.real(V@V.conj().T)
    def metr(K):
        Ktr=K[:nc,:nc]; w=np.clip(np.linalg.eigvalsh(Ktr),1e-12,None); deff=(w.sum()**2)/(w**2).sum()
        Kc=Ktr-Ktr.mean(); A=(Kc*T).sum()/(np.linalg.norm(Kc)*np.linalg.norm(T)+1e-12)
        clf=SVC(kernel='precomputed',C=10).fit(Ktr,ycln); return deff,A,clf.score(K[nc:,:nc],yte)
    # A(K) per ansatz (noiseless)
    Ak={nm:metr(Kfull(ed,0.0))[1] for nm,ed in ANS.items()}
    # entangled collapse curve from all2all noise sweep
    Ka2a={nz:Kfull(ANS['all2all'],nz) for nz in [0.0,0.1,0.2,0.3,0.45]}
    de=[];te=[]
    for nz,K in Ka2a.items(): d,_,t=metr(K); de.append(d); te.append(t)
    co=np.polyfit(np.log(de),te,2); fcol=lambda d:np.polyval(co,np.log(d))
    # interpolate product<->all2all, trace alignment axis
    Kp=Kfull(ANS['product'],0.0); Ka=Ka2a[0.0]
    trace=[]
    for t in [0,0.25,0.5,0.75,1.0]:
        Kt=(1-t)*Kp+t*Ka; d,A,acc=metr(Kt); trace.append((t,d,A,acc-fcol(d)))
    spr=spearmanr([r[2] for r in trace],[r[3] for r in trace]).correlation
    return Ak,trace,spr
res=[seed_run(s) for s in range(5)]
print("=== A(K) per ansatz (mean+-std, 5 seeds) ===",flush=True)
for nm in ANS:
    v=[r[0][nm] for r in res]; print(f"  {nm:8s} A(K)={np.mean(v):.3f}+-{np.std(v):.3f}",flush=True)
print("\n=== alignment-axis trace (product->all2all interpolation, mean over seeds) ===",flush=True)
print(f"{'t':>5} {'d_eff':>7} {'A(K)':>7} {'resid_from_collapse':>19}",flush=True)
for k in range(5):
    ds=[r[1][k][1] for r in res]; As=[r[1][k][2] for r in res]; rs=[r[1][k][3] for r in res]; t=res[0][1][k][0]
    print(f"{t:>5.2f} {np.mean(ds):>7.2f} {np.mean(As):>7.3f} {np.mean(rs):>+19.3f}",flush=True)
sprs=[r[2] for r in res]
print(f"\nSpearman(A(K), residual-from-collapse) across trace = {np.mean(sprs):+.2f}+-{np.std(sprs):.2f}  (positive => alignment is a real axis)",flush=True)
