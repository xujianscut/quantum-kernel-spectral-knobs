"""Collapse and sign flip with a kernel ridge classifier in place of the SVM (Sec. V G)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr

def krr_acc(K,ytr,yte,nc,alpha,ncls=10):
    Y=np.zeros((nc,ncls)); Y[np.arange(nc),ytr]=1.0
    A=np.linalg.solve(K[:nc,:nc]+alpha*np.eye(nc),Y)
    return (np.argmax(K[nc:,:nc]@A,1)==yte).mean()

# ---------------- (i) collapse grid, same protocol as co_unify.py ----------------
np.random.seed(0); rng=np.random.default_rng(0)
NQ=6; NL=2; theta=0.5*rng.standard_normal((NL,NQ))
X,y=load_digits(return_X_y=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Ztr,Zte=enc(Xtr),enc(Xte)
itr=rng.permutation(len(Ztr))[:160]; Ztr,ytr=Ztr[itr],ytr[itr]
ite=rng.permutation(len(Zte))[:220]; Zte,yte=Zte[ite],yte[ite]
ymask=rng.random(len(ytr))<0.25; ytr=ytr.copy(); ytr[ymask]=rng.integers(0,10,ymask.sum())
Zall=np.vstack([Ztr,Zte]); nc=len(Ztr)
ANS={'product':[], 'chain':[[(i,i+1) for i in range(NQ-1)]],
 'ring':[[(i,(i+1)%NQ) for i in range(NQ)]],
 'all2all':[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]]}
NOISES=[0.0,0.05,0.1,0.2,0.3,0.45]
ALPHAS=[0.01,0.1,1.0]
def kmat(edges,noise,Zs,nl=NL,th=None):
    th=theta if th is None else th
    dev=qml.device("default.mixed",wires=NQ)
    @qml.qnode(dev)
    def circ(x):
        for l in range(nl):
            for i in range(NQ): qml.RY(x[i]+th[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
            if l<len(edges) or len(edges)==0:
                for (a,b) in (edges[l] if l<len(edges) else []): qml.CNOT(wires=[a,b])
            if noise>0:
                for i in range(NQ): qml.AmplitudeDamping(noise,wires=i)
        return qml.density_matrix(wires=range(NQ))
    V=np.stack([np.asarray(circ(z)).reshape(-1) for z in Zs])
    return np.real(V@V.conj().T)

rows=[]
print(f"{'ansatz':>8} {'noise':>5} {'d_eff':>6} {'SVM':>6} "+" ".join(f"KRR{a:g}".rjust(8) for a in ALPHAS),flush=True)
for name,ed in ANS.items():
    for nz in NOISES:
        K=kmat(ed,nz,Zall)
        w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-12,None); de=(w.sum()**2)/(w**2).sum()
        asvm=SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],ytr).score(K[nc:,:nc],yte)
        ak=[krr_acc(K,ytr,yte,nc,a) for a in ALPHAS]
        rows.append((name,nz,de,asvm,*ak))
        print(f"{name:>8} {nz:>5.2f} {de:>6.2f} {asvm:>6.3f} "+" ".join(f"{v:8.3f}" for v in ak),flush=True)

deff=np.array([r[2] for r in rows]); ld=np.log(deff)
ent=np.array([r[0]!='product' for r in rows])
def report(acc,tag):
    sp_ent=spearmanr(deff[ent],acc[ent]).correlation
    co=np.polyfit(ld[ent],acc[ent],2); pr=np.polyval(co,ld)
    ss=((acc[ent]-pr[ent])**2).sum(); st=((acc[ent]-acc[ent].mean())**2).sum()
    mfit=np.array([r[0]=='all2all' for r in rows])
    co2=np.polyfit(ld[mfit],acc[mfit],2); pr2=np.polyval(co2,ld)
    othr=ent&~mfit
    ssr=((acc[othr]-pr2[othr])**2).sum(); sst=((acc[othr]-acc[othr].mean())**2).sum()
    prod=~ent
    print(f"[{tag}] Spearman_ent={sp_ent:+.3f}  global R2_ent={1-ss/st:.3f}  "
          f"collapse R2(all2all->other ent)={1-ssr/sst:.3f}  "
          f"mean|res| ent={np.abs(acc[ent]-pr[ent]).mean():.3f} product={np.abs(acc[prod]-pr[prod]).mean():.3f}",flush=True)
report(np.array([r[3] for r in rows]),"SVM  ")
for i,a in enumerate(ALPHAS): report(np.array([r[4+i] for r in rows]),f"KRR a={a:g}")

# ---------------- (ii) sign flip with KRR on the kernels of Table VII (underfit.py, underfit2.py) ----------------
print("\n=== sign flip (KRR) ===",flush=True)
X2,y2=load_digits(return_X_y=True)
Xtr2,Xte2,ytr2,yte2=train_test_split(X2,y2,test_size=0.5,random_state=0,stratify=y2)
for tag,NQ,NL2,ntr,nte,corrupt in [("overfitting (6-qubit all-to-all, 25% noisy labels)",6,2,150,160,0.25),
                                   ("underfitting (3-qubit product, clean)",3,1,300,200,0.0)]:
    pca2=PCA(NQ,random_state=0).fit(Xtr2); sc2=StandardScaler().fit(pca2.transform(Xtr2))
    e2=lambda A:np.clip(sc2.transform(pca2.transform(A)),-3,3)*0.9
    r=np.random.default_rng(0)
    if corrupt==0: th=0.5*r.standard_normal((NL2,NQ))      # same draw order as underfit2.py
    it=r.permutation(len(Xtr2))[:ntr]; ie=r.permutation(len(Xte2))[:nte]
    if corrupt>0: th=0.5*r.standard_normal((NL2,NQ))       # same draw order as underfit.py
    Za=np.vstack([e2(Xtr2[it]),e2(Xte2[ie])]); yc=ytr2[it].copy(); ys=yte2[ie]
    if corrupt>0:
        fl=r.random(ntr)<corrupt; yc[fl]=r.integers(0,10,fl.sum())
    ed=[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]] if corrupt>0 else []
    PS=[0.0,0.05,0.1,0.2,0.3,0.45,0.6]; des=[]; accs=[]
    for p in PS:
        K=kmat(ed,p,Za,nl=NL2,th=th)
        w=np.clip(np.linalg.eigvalsh(K[:ntr,:ntr]),1e-12,None); des.append((w.sum()**2)/(w**2).sum())
        accs.append(krr_acc(K,yc,ys,ntr,0.1))
        print(f"  {tag[:12]:>12} gamma={p:.2f} d_eff={des[-1]:7.2f} KRR_acc={accs[-1]:.3f}",flush=True)
    print(f"  => {tag}: Spearman(d_eff,test)={spearmanr(des,accs).correlation:+.2f} best gamma={PS[int(np.argmax(accs))]:.2f} gain={max(accs)-accs[0]:+.3f}",flush=True)
