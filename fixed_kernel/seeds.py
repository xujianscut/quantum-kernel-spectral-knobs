"""Five-seed version of the collapse grid (R2 and Spearman mean+-std), noiseless ansatz comparison (Table III) and the label-free sqrt(n) rule (Sec. V H)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr
NQ=6; NL=2
ANS={'product':[], 'chain':[[(i,i+1) for i in range(NQ-1)]],
 'ring':[[(i,(i+1)%NQ) for i in range(NQ)]],
 'all2all':[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]]}
COL=[0.0,0.1,0.2,0.3,0.45]; FINE=[0.0,0.05,0.1,0.2,0.3,0.45,0.6,0.75,0.9]
def run_seed(seed):
    rng=np.random.default_rng(seed); np.random.seed(seed)
    theta=0.5*rng.standard_normal((NL,NQ))
    X,y=load_digits(return_X_y=True)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=seed,stratify=y)
    pca=PCA(NQ,random_state=seed).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
    enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
    Ztr,Zte=enc(Xtr),enc(Xte)
    itr=rng.permutation(len(Ztr))[:150]; Ztr,ytr=Ztr[itr],ytr[itr]
    ite=rng.permutation(len(Zte))[:160]; Zte,yte=Zte[ite],yte[ite]
    nc=len(Ztr); Zall=np.vstack([Ztr,Zte])
    ycl=ytr.copy(); fl=rng.random(nc)<0.25; ycln=ycl.copy(); ycln[fl]=rng.integers(0,10,fl.sum())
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
        return K,(w.sum()**2)/(w**2).sum()
    def acc(K):
        clf=SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],ycln); return clf.score(K[nc:,:nc],yte)
    # Table1 + collapse grid
    rows=[]; allK={}
    for name,ed in ANS.items():
        for nz in COL:
            K,de=kern(ed,nz); allK[(name,nz)]=K
            rows.append((name,nz,de,acc(K)))
    t1={name:(allK[(name,0.0)],) for name in ANS}
    # Table1 noiseless: d_eff,test per ansatz
    t1d={name:[r[2] for r in rows if r[0]==name and r[1]==0.0][0] for name in ANS}
    t1t={name:[r[3] for r in rows if r[0]==name and r[1]==0.0][0] for name in ANS}
    sp1=spearmanr([t1d[n] for n in ANS],[t1t[n] for n in ANS]).correlation
    # collapse (entangled)
    d=np.array([r[2] for r in rows]); a=np.array([r[3] for r in rows]); ld=np.log(d)
    ent=np.array([r[0]!='product' for r in rows])
    co=np.polyfit(ld[ent],a[ent],2); p=np.polyval(co,ld)
    R2=1-((a[ent]-p[ent])**2).sum()/((a[ent]-a[ent].mean())**2).sum()
    sp_ent=spearmanr(d[ent],a[ent]).correlation
    # Table2 noise gain (ring, all2all) over COL
    gain={}
    for nm in ['ring','all2all']:
        ts=[acc(allK[(nm,nz)]) for nz in COL]; gain[nm]=max(ts)-ts[0]
    # label-free selection on all2all: fine sweep, d_eff on TRAIN, pick p ~ sqrt(nc)
    de_f=[]; te_f=[]
    for nz in FINE:
        K = allK[('all2all',nz)] if ('all2all',nz) in allK else kern(ANS['all2all'],nz)[0]
        w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-12,None); de_f.append((w.sum()**2)/(w**2).sum())
        te_f.append(acc(K))
    de_f=np.array(de_f); te_f=np.array(te_f); target=np.sqrt(nc)
    p_lf=FINE[int(np.argmin(np.abs(de_f-target)))]      # label-free: d_eff ~ sqrt(n)
    p_or=FINE[int(np.argmax(te_f))]
    lf_acc=te_f[FINE.index(p_lf)]; or_acc=te_f.max()
    return dict(t1d=t1d,t1t=t1t,sp1=sp1,R2=R2,sp_ent=sp_ent,gain=gain,
                p_lf=p_lf,p_or=p_or,lf_acc=lf_acc,or_acc=or_acc,acc0=te_f[0])
S=range(5); res=[]
for s in S:
    r=run_seed(s); res.append(r)
    print(f"seed{s}: sp1={r['sp1']:+.2f} R2={r['R2']:.2f} sp_ent={r['sp_ent']:+.2f} gain_a2a={r['gain']['all2all']:+.3f} lf_p={r['p_lf']:.2f}(acc{r['lf_acc']:.3f}) or_p={r['p_or']:.2f}(acc{r['or_acc']:.3f})",flush=True)
def ms(v): import numpy as np; return f"{np.mean(v):.3f}+-{np.std(v):.3f}"
print("\n===== AGG (mean+-std over 5 seeds) =====",flush=True)
for nm in ANS:
    print(f"T1 {nm:8s}: d_eff={ms([r['t1d'][nm] for r in res])} test={ms([r['t1t'][nm] for r in res])}",flush=True)
print(f"Spearman(d_eff,test) noiseless 4-ansatz: {ms([r['sp1'] for r in res])}",flush=True)
print(f"Collapse R2 (entangled): {ms([r['R2'] for r in res])}",flush=True)
print(f"Collapse Spearman (entangled): {ms([r['sp_ent'] for r in res])}",flush=True)
print(f"Noise gain ring: {ms([r['gain']['ring'] for r in res])}  all2all: {ms([r['gain']['all2all'] for r in res])}",flush=True)
print(f"Label-free sel acc: {ms([r['lf_acc'] for r in res])}  oracle acc: {ms([r['or_acc'] for r in res])}  gap: {ms([r['or_acc']-r['lf_acc'] for r in res])}  noiseless: {ms([r['acc0'] for r in res])}",flush=True)
hit2=np.mean([abs(FINE.index(r['p_lf'])-FINE.index(r['p_or']))<=1 for r in res])
print(f"label-free p within 1 grid step of oracle: {hit2:.2f}",flush=True)
