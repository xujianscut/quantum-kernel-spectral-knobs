"""Depth L in {1,..,4} and width n_q in {6,8} (Sec. V G)."""
import sys, numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr
np.random.seed(0); rng=np.random.default_rng(0)
COL=[0.0,0.1,0.2,0.3,0.45]
def collapse(NQ,NL):
    theta=0.5*rng.standard_normal((NL,NQ))
    X,y=load_digits(return_X_y=True)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
    pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
    enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
    Ztr,Zte=enc(Xtr),enc(Xte)
    itr=rng.permutation(len(Ztr))[:150]; Ztr,ytr=Ztr[itr],ytr[itr]
    ite=rng.permutation(len(Zte))[:160]; Zte,yte=Zte[ite],yte[ite]
    nc=len(Ztr); Zall=np.vstack([Ztr,Zte])
    yc=ytr.copy(); fl=rng.random(nc)<0.25; yc[fl]=rng.integers(0,10,fl.sum())
    ANS={'product':[], 'chain':[[(i,i+1) for i in range(NQ-1)]],
     'ring':[[(i,(i+1)%NQ) for i in range(NQ)]],
     'all2all':[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]]}
    def kern(edges,nz):
        dev=qml.device("default.mixed",wires=NQ)
        @qml.qnode(dev)
        def circ(x):
            for l in range(NL):
                for i in range(NQ): qml.RY(x[i]+theta[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
                if l<len(edges):
                    for (a,b) in edges[l]: qml.CNOT(wires=[a,b])
                if nz>0:
                    for i in range(NQ): qml.AmplitudeDamping(nz,wires=i)
            return qml.density_matrix(wires=range(NQ))
        V=np.stack([np.asarray(circ(z)).reshape(-1) for z in Zall])
        K=np.real(V@V.conj().T); w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-12,None)
        clf=SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],yc)
        return (w.sum()**2)/(w**2).sum(), clf.score(K[nc:,:nc],yte)
    rows=[]; a2a=[]
    for name,ed in ANS.items():
        for nz in COL:
            de,te=kern(ed,nz); rows.append((name,de,te))
            if name=='all2all': a2a.append(te)
    d=np.array([r[1] for r in rows]); a=np.array([r[2] for r in rows]); ld=np.log(d)
    ent=np.array([r[0]!='product' for r in rows])
    co=np.polyfit(ld[ent],a[ent],2); p=np.polyval(co,ld)
    R2=1-((a[ent]-p[ent])**2).sum()/((a[ent]-a[ent].mean())**2).sum()
    return spearmanr(d[ent],a[ent]).correlation, R2, max(a2a)-a2a[0]
print(f"{'NQ':>3} {'L':>2} | {'spearman_ent':>12} {'R2_ent':>7} {'gain_a2a':>8}",flush=True)
for NQ,NL in [(6,1),(6,2),(6,3),(6,4),(8,2)]:
    sp,R2,g=collapse(NQ,NL)
    print(f"{NQ:>3} {NL:>2} | {sp:>12.3f} {R2:>7.3f} {g:>+8.3f}",flush=True)
