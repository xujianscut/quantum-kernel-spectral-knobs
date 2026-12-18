"""BloodMNIST collapse versus class count and training-set size (Sec. V G)."""
import numpy as np, pennylane as qml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr
NQ=6; NL=2
ANS={'product':[], 'chain':[[(i,i+1) for i in range(NQ-1)]],'ring':[[(i,(i+1)%NQ) for i in range(NQ)]],
 'all2all':[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]]}
COL=[0.0,0.1,0.2,0.45]
def load(ds):
    if ds.startswith("digits"):
        from sklearn.datasets import load_digits; X,y=load_digits(return_X_y=True); return X,y
    if ds.startswith("fashion"):
        from torchvision import datasets
        a=datasets.FashionMNIST('data',train=True,download=True)
        b=datasets.FashionMNIST('data',train=False,download=True)
        X=np.vstack([a.data.numpy().reshape(len(a),-1),b.data.numpy().reshape(len(b),-1)])/255.
        return X,np.concatenate([a.targets.numpy(),b.targets.numpy()])
    if ds.startswith("blood"):
        from medmnist import BloodMNIST
        t=BloodMNIST(split='train',download=True,size=28,root='data')
        return t.imgs.reshape(len(t.imgs),-1).astype(float)/255., t.labels.ravel()
def collapse(ds,C,ntr):
    rng=np.random.default_rng(0); np.random.seed(0); theta=0.5*rng.standard_normal((NL,NQ))
    X,y=load(ds); m=y<C; X,y=X[m],y[m]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
    pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
    enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
    Ztr,Zte=enc(Xtr),enc(Xte)
    itr=rng.permutation(len(Ztr))[:ntr]; Ztr,ytr=Ztr[itr],ytr[itr]
    ite=rng.permutation(len(Zte))[:200]; Zte,yte=Zte[ite],yte[ite]
    nc=len(Ztr); Zall=np.vstack([Ztr,Zte]); yc=ytr.copy(); fl=rng.random(nc)<0.25; yc[fl]=rng.integers(0,C,fl.sum())
    def kern(ed,nz):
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
        V=np.stack([np.asarray(c(z)).reshape(-1) for z in Zall]); K=np.real(V@V.conj().T)
        w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-12,None)
        clf=SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],yc); return (w.sum()**2)/(w**2).sum(),clf.score(K[nc:,:nc],yte)
    rows=[]
    for nm,ed in ANS.items():
        for nz in COL: rows.append((nm,)+kern(ed,nz))
    d=np.array([r[1] for r in rows]); a=np.array([r[2] for r in rows]); ent=np.array([r[0]!='product' for r in rows])
    ld=np.log(d); co=np.polyfit(ld[ent],a[ent],2); pr=np.polyval(co,ld)
    R2=1-((a[ent]-pr[ent])**2).sum()/((a[ent]-a[ent].mean())**2).sum()
    return spearmanr(d[ent],a[ent]).correlation,R2
print(f"{'dataset':>10} {'C':>3} {'ntr':>4} | {'Spearman_ent':>12} {'R2_ent':>7}",flush=True)
for ds,C,ntr in [("digits",10,150),("digits",4,150),("fashion",10,150),("fashion",4,150),
                 ("blood",4,150),("blood",8,150),("blood",4,300)]:
    sp,R2=collapse(ds,C,ntr); print(f"{ds:>10} {C:>3} {ntr:>4} | {sp:>12.3f} {R2:>7.3f}",flush=True)
