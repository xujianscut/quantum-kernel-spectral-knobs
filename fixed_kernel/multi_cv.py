"""Collapse grid and clean-validation selection on further datasets (Table XI, Sec. V H)."""
import sys, numpy as np, pennylane as qml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr
ds=sys.argv[1]; np.random.seed(0); rng=np.random.default_rng(0)
NQ=6; NL=2; theta=0.5*rng.standard_normal((NL,NQ))
def load():
    if ds=="digits":
        from sklearn.datasets import load_digits; X,y=load_digits(return_X_y=True); return X,y,10
    if ds=="fashion":
        from torchvision import datasets
        a=datasets.FashionMNIST('data',train=True,download=True)
        b=datasets.FashionMNIST('data',train=False,download=True)
        X=np.vstack([a.data.numpy().reshape(len(a),-1),b.data.numpy().reshape(len(b),-1)])/255.
        y=np.concatenate([a.targets.numpy(),b.targets.numpy()]); return X,y,10
    if ds=="cifar2":
        from torchvision import datasets
        a=datasets.CIFAR10('data',train=True,download=True)
        X=a.data.mean(3).reshape(len(a),-1)/255.; y=np.array(a.targets)
        m=(y==0)|(y==1); return X[m],y[m],2
    if ds=="blood":
        from medmnist import BloodMNIST
        tr=BloodMNIST(split='train',download=True,size=28,root='data')
        X=tr.imgs.reshape(len(tr.imgs),-1).astype(float)/255.; y=tr.labels.ravel()
        m=y<4; return X[m],y[m],4
X,y,C=load()
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Ztr,Zte=enc(Xtr),enc(Xte)
itr=rng.permutation(len(Ztr))[:180]; Ztr,ytr=Ztr[itr],ytr[itr]
ite=rng.permutation(len(Zte))[:160]; Zte,yte=Zte[ite],yte[ite]
ncore=100; nv=60
Zcore,yc0=Ztr[:ncore],ytr[:ncore]; Zval,yval=Ztr[ncore:ncore+nv],ytr[ncore:ncore+nv]
Zall=np.vstack([Zcore,Zval,Zte]); nc=len(Zcore)
print(f"[{ds}] C={C} ncore={nc} nval(clean)={nv} ntest={len(Zte)}",flush=True)
ANS={'product':[], 'chain':[[(i,i+1) for i in range(NQ-1)]],
 'ring':[[(i,(i+1)%NQ) for i in range(NQ)]],
 'all2all':[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]]}
def kernel(edges,noise):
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
    K=np.real(V@V.conj().T); w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-12,None)
    return K,(w.sum()**2)/(w**2).sum()
def corrupt(yy,r): z=yy.copy(); m=rng.random(len(z))<r; z[m]=rng.integers(0,C,m.sum()); return z
def evalK(K,yc):
    clf=SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],yc)
    return clf.score(K[nc:nc+nv,:nc],yval), clf.score(K[nc+nv:,:nc],yte)
# ---- collapse (label noise 25%) ----
COL=[0.0,0.1,0.2,0.3,0.45]; rows=[]; allK={}
yc25=corrupt(yc0,0.25)
print("collapse grid...",flush=True)
for name,ed in ANS.items():
    for nz in COL:
        K,de=kernel(ed,nz); allK[(name,nz)]=K; _,te=evalK(K,yc25); rows.append((name,de,te))
d=np.array([r[1] for r in rows]); a=np.array([r[2] for r in rows])
ent=np.array([r[0]!='product' for r in rows]); ld=np.log(d)
co=np.polyfit(ld[ent],a[ent],2); p=np.polyval(co,ld)
R2=1-((a[ent]-p[ent])**2).sum()/((a[ent]-a[ent].mean())**2).sum()
print(f"RESULT_COLLAPSE {ds} spearman_all={spearmanr(d,a).correlation:.3f} spearman_ent={spearmanr(d[ent],a[ent]).correlation:.3f} R2_ent={R2:.3f} prod_resid={np.abs(a[~ent]-p[~ent]).mean():.3f}",flush=True)
# ---- prediction protocol (all2all, clean-val predicts top-2 p) ----
P=[0.0,0.05,0.1,0.2,0.3,0.45,0.6,0.75,0.9]
Kp={nz:(allK[('all2all',nz)] if ('all2all',nz) in allK else kernel(ANS['all2all'],nz)[0]) for nz in P}
print("prediction protocol...",flush=True)
hits1=hits2=0; locerr=[]; gaps=[]; n=0
for ell in [0.10,0.25,0.40]:
    yc=corrupt(yc0,ell); vals=[]; tsts=[]
    for nz in P:
        v,t=evalK(Kp[nz],yc); vals.append(v); tsts.append(t)
    vals=np.array(vals); tsts=np.array(tsts)
    order=np.argsort(-vals); top2=[P[order[0]],P[order[1]]]
    ptrue=P[int(np.argmax(tsts))]
    h1=ptrue==top2[0]; h2=ptrue in top2
    hits1+=h1; hits2+=h2; n+=1; locerr.append(abs(top2[0]-ptrue))
    acc_pred=max(tsts[P.index(top2[0])],tsts[P.index(top2[1])]); acc_oracle=tsts.max()
    gaps.append(acc_oracle-acc_pred)
    print(f"  ell={ell:.2f} pred_top2={top2} true={ptrue:.2f} hit1={h1} hit2={h2} acc@pred={acc_pred:.3f} acc@oracle={acc_oracle:.3f} acc@p0={tsts[0]:.3f}",flush=True)
print(f"RESULT_PREDICT {ds} top1={hits1}/{n} top2={hits2}/{n} mean_locerr={np.mean(locerr):.3f} mean_acc_gap={np.mean(gaps):.3f} search_reduction={len(P)/2:.1f}x",flush=True)
