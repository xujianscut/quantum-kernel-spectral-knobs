"""Float64 recomputation of the collapse statistics of Table VIII (one-ansatz-to-others collapse R2 and residuals)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr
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
def kspec(edges,noise):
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
    de=(w.sum()**2)/(w**2).sum()
    clf=SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],ytr)
    return de,clf.score(K[nc:,:nc],yte)
rows=[]
for name,ed in ANS.items():
    for nz in NOISES:
        de,te=kspec(ed,nz); rows.append((name,nz,de,te))
        print(f"{name:>8} {nz:>5.2f} {de:>10.6f} {te:>10.6f}",flush=True)

deff=np.array([r[2] for r in rows]); acc=np.array([r[3] for r in rows]); ld=np.log(deff)
names=np.array([r[0] for r in rows])
ent=names!='product'

# (A) global quad fit on ALL entangled points, evaluate residuals on entangled and on product
co_g=np.polyfit(ld[ent],acc[ent],2)
pred_g=np.polyval(co_g,ld)
ss=((acc[ent]-pred_g[ent])**2).sum(); st=((acc[ent]-acc[ent].mean())**2).sum()
print(f"\n(A) global entangled quad fit: R2={1-ss/st:.4f} Spearman={spearmanr(deff[ent],acc[ent]).correlation:+.4f}")
print(f"    mean|res| entangled (vs global fit) = {np.abs(acc[ent]-pred_g[ent]).mean():.4f}")
print(f"    mean|res| product   (vs global fit) = {np.abs(acc[~ent]-pred_g[~ent]).mean():.4f}")

# (B) fit on all2all only, predict {chain,ring}
m_a2a = names=='all2all'
co_b=np.polyfit(ld[m_a2a],acc[m_a2a],2)
m_other = ent & ~m_a2a
pred_b=np.polyval(co_b,ld)
ssb=((acc[m_other]-pred_b[m_other])**2).sum(); stb=((acc[m_other]-acc[m_other].mean())**2).sum()
print(f"\n(B) fit on all2all only -> predict {{chain,ring}}: R2={1-ssb/stb:.4f} mean|res|={np.abs(acc[m_other]-pred_b[m_other]).mean():.4f}")

# (C) pooled leave-one-ansatz-out across the 3 entangled ansatze
ents=['chain','ring','all2all']
allres=[]; allacc=[]
for held in ents:
    fit_mask=np.array([(n in ents and n!=held) for n in names])
    test_mask=names==held
    co=np.polyfit(ld[fit_mask],acc[fit_mask],2)
    pred=np.polyval(co,ld[test_mask])
    r2_single=1-((acc[test_mask]-pred)**2).sum()/((acc[test_mask]-acc[test_mask].mean())**2).sum()
    print(f"    LOO fit-on-others -> predict {held}: R2={r2_single:.4f} mean|res|={np.abs(acc[test_mask]-pred).mean():.4f}")
    allres.append(acc[test_mask]-pred); allacc.append(acc[test_mask])
allres=np.concatenate(allres); allacc=np.concatenate(allacc)
ssc=(allres**2).sum(); stc=((allacc-allacc.mean())**2).sum()
print(f"(C) pooled LOO across 3 entangled ansatze: R2={1-ssc/stc:.4f} mean|res|={np.abs(allres).mean():.4f}")
