"""Cross-ansatz collapse at fixed C=10: 4 ansatze x 6 damping rates, accuracy against deff (Table VIII)."""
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
print(f"{'ansatz':>8} {'noise':>5} {'d_eff':>6} {'test':>6}",flush=True)
for name,ed in ANS.items():
    for nz in NOISES:
        de,te=kspec(ed,nz); rows.append((name,nz,de,te))
        print(f"{name:>8} {nz:>5.2f} {de:>6.2f} {te:>6.3f}",flush=True)
import numpy as np
deff=np.array([r[2] for r in rows]); acc=np.array([r[3] for r in rows])
ld=np.log(deff)
print(f"\nN configs={len(rows)}  Spearman(d_eff, acc) ALL = {spearmanr(deff,acc).correlation:+.3f}",flush=True)
# collapse: fit acc=f(log d_eff) (quad) on NOISE-varied points of all2all only, predict the rest
mask_fit=np.array([r[0]=='all2all' for r in rows])
co=np.polyfit(ld[mask_fit],acc[mask_fit],2)
pred=np.polyval(co,ld)
ss_res=((acc[~mask_fit]-pred[~mask_fit])**2).sum(); ss_tot=((acc[~mask_fit]-acc[~mask_fit].mean())**2).sum()
print(f"collapse R^2 (all2all-noise curve predicts OTHER ansatze from d_eff): {1-ss_res/ss_tot:.3f}",flush=True)
# global quad fit R^2
co2=np.polyfit(ld,acc,2); pr2=np.polyval(co2,ld)
print(f"global R^2 (acc ~ quad(log d_eff), all configs): {1-((acc-pr2)**2).sum()/((acc-acc.mean())**2).sum():.3f}",flush=True)
# mean abs residual of entanglement points from the noise-only curve
print(f"mean |residual| of non-all2all configs from noise curve: {np.abs(acc[~mask_fit]-pred[~mask_fit]).mean():.3f}",flush=True)
