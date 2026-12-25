"""Sign flip between an overfitting and an underfitting regime (Table VII)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr
rng=np.random.default_rng(0); np.random.seed(0); NQ=6
X,y=load_digits(return_X_y=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Ztr,Zte=enc(Xtr),enc(Xte)
itr=rng.permutation(len(Ztr))[:150]; Ztr,ytr=Ztr[itr],ytr[itr]
ite=rng.permutation(len(Zte))[:160]; Zte,yte=Zte[ite],yte[ite]
nc=len(Ztr); Zall=np.vstack([Ztr,Zte])
edges_all=[(i,j) for i in range(NQ) for j in range(i+1,NQ)]
def kern(NL,theta,nz):
    dev=qml.device("default.mixed",wires=NQ)
    @qml.qnode(dev)
    def circ(x):
        for l in range(NL):
            for i in range(NQ): qml.RY(x[i]+theta[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
            if l==0:
                for (a,b) in edges_all: qml.CNOT(wires=[a,b])
            if nz>0:
                for i in range(NQ): qml.AmplitudeDamping(nz,wires=i)
        return qml.density_matrix(wires=range(NQ))
    V=np.stack([np.asarray(circ(z)).reshape(-1) for z in Zall])
    K=np.real(V@V.conj().T); w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-12,None)
    return K,(w.sum()**2)/(w**2).sum()
P=[0.0,0.05,0.1,0.2,0.3,0.45,0.6]
def regime(name,NL,corrupt):
    theta=0.5*rng.standard_normal((NL,NQ))
    yc=ytr.copy()
    if corrupt>0:
        fl=rng.random(nc)<corrupt; yc[fl]=rng.integers(0,10,fl.sum())
    print(f"\n=== {name}: L={NL} label_corruption={corrupt} ===",flush=True)
    print(f"{'noise':>6} {'d_eff':>7} {'train':>6} {'test':>6}",flush=True)
    des=[]; tes=[]
    for nz in P:
        K,de=kern(NL,theta,nz)
        clf=SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],yc)
        tr=clf.score(K[:nc,:nc],yc); te=clf.score(K[nc:,:nc],yte)
        des.append(de); tes.append(te)
        print(f"{nz:>6.2f} {de:>7.2f} {tr:>6.3f} {te:>6.3f}",flush=True)
    sp=spearmanr(des,tes).correlation
    print(f"  Spearman(d_eff,test)={sp:+.3f}  best_p={P[int(np.argmax(tes))]:.2f}  gain={max(tes)-tes[0]:+.3f}",flush=True)
    return sp
sp_over=regime("OVERFIT (noisy labels, expressive)",2,0.25)
sp_under=regime("UNDERFIT (clean labels, low-expressivity L=1)",1,0.0)
print(f"\n=> SIGN FLIP: overfit Spearman(d_eff,test)={sp_over:+.2f} (lower d_eff helps); underfit={sp_under:+.2f} (lower d_eff hurts)",flush=True)
