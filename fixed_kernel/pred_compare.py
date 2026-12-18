"""deff against other scalar summaries (spectral entropy, top-eigenvalue share, training accuracy) on the collapse grid (Sec. V I)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr
NQ=6; NL=2; COL=[0.0,0.1,0.2,0.3,0.45]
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
    nc=len(Ztr); Zall=np.vstack([Ztr,Zte]); yc=ytr.copy(); fl=rng.random(nc)<0.25; yc[fl]=rng.integers(0,10,fl.sum())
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
        w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-12,None); p=w/w.sum()
        deff=(w.sum()**2)/(w**2).sum(); Hs=-(p*np.log(p)).sum(); top=w.max()/w.sum()
        clf=SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],yc)
        return deff,Hs,top,clf.score(K[:nc,:nc],yc),clf.score(K[nc:,:nc],yte)
    rows=[]
    for nm,ed in ANS.items():
        for nz in COL:
            if nm=='product': continue   # informative = entangled only
            rows.append(kern(ed,nz))
    R=np.array(rows)  # cols: deff,Hs,top,train,test
    te=R[:,4]
    out={}
    for j,name in [(0,'d_eff'),(1,'H_spec'),(2,'top_share'),(3,'train_acc')]:
        x=R[:,j]; sp=spearmanr(x,te).correlation
        # quad R^2 of te ~ f(x) (use log for d_eff/H, raw for others)
        xx=np.log(x+1e-9) if name in ('d_eff','H_spec') else x
        co=np.polyfit(xx,te,2); pr=np.polyval(co,xx); R2=1-((te-pr)**2).sum()/((te-te.mean())**2).sum()
        out[name]=(sp,R2)
    return out
res=[seed_run(s) for s in range(5)]
print("predictor        Spearman(|.|)        quad-R^2",flush=True)
for name in ['d_eff','H_spec','top_share','train_acc']:
    sps=[abs(r[name][0]) for r in res]; r2s=[r[name][1] for r in res]
    print(f"{name:10s}   {np.mean(sps):.3f}+-{np.std(sps):.3f}     {np.mean(r2s):.3f}+-{np.std(r2s):.3f}",flush=True)
