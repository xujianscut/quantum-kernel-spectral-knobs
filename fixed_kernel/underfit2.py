"""Underfitting regime with a low-capacity 3-qubit product map and clean labels (Table VII, Fig. 5)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr
np.random.seed(0); rng=np.random.default_rng(0)
P=[0.0,0.05,0.1,0.2,0.3,0.45,0.6]
def run(NQ,kind,ntr):
    NL=1; theta=0.5*rng.standard_normal((NL,NQ))
    X,y=load_digits(return_X_y=True)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
    pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
    enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
    Ztr,Zte=enc(Xtr),enc(Xte)
    itr=rng.permutation(len(Ztr))[:ntr]; Ztr,ytr=Ztr[itr],ytr[itr]
    ite=rng.permutation(len(Zte))[:200]; Zte,yte=Zte[ite],yte[ite]
    nc=len(Ztr); Zall=np.vstack([Ztr,Zte])
    edges=[] if kind=="product" else [(i,(i+1)%NQ) for i in range(NQ)]
    def kern(nz):
        dev=qml.device("default.mixed",wires=NQ)
        @qml.qnode(dev)
        def circ(x):
            for l in range(NL):
                for i in range(NQ): qml.RY(x[i]+theta[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
                for (a,b) in edges: qml.CNOT(wires=[a,b])
                if nz>0:
                    for i in range(NQ): qml.AmplitudeDamping(nz,wires=i)
            return qml.density_matrix(wires=range(NQ))
        V=np.stack([np.asarray(circ(z)).reshape(-1) for z in Zall])
        K=np.real(V@V.conj().T); w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-12,None)
        clf=SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],ytr)
        return (w.sum()**2)/(w**2).sum(),clf.score(K[:nc,:nc],ytr),clf.score(K[nc:,:nc],yte)
    des=[];tes=[]
    print(f"\n=== NQ={NQ} {kind} ntr={nc} (clean,10-class) ===",flush=True)
    print(f"{'noise':>6} {'d_eff':>6} {'train':>6} {'test':>6}",flush=True)
    for nz in P:
        de,tr,te=kern(nz); des.append(de); tes.append(te)
        print(f"{nz:>6.2f} {de:>6.2f} {tr:>6.3f} {te:>6.3f}",flush=True)
    print(f"  Spearman(d_eff,test)={spearmanr(des,tes).correlation:+.3f} best_p={P[int(np.argmax(tes))]:.2f} gain={max(tes)-tes[0]:+.3f}",flush=True)
run(3,"product",300)
run(4,"product",300)
run(3,"ring",300)
