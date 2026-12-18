"""Collapse grid on Fashion-MNIST (Table XI)."""
import numpy as np, pennylane as qml, torch
from torchvision import datasets, transforms
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.stats import spearmanr
np.random.seed(0); rng=np.random.default_rng(0)
NQ=6; NL=2; theta=0.5*rng.standard_normal((NL,NQ))
tf=transforms.Compose([transforms.ToTensor()])
tr=datasets.FashionMNIST('data',train=True,download=True,transform=tf)
te=datasets.FashionMNIST('data',train=False,download=True,transform=tf)
Xtr=tr.data.numpy().reshape(len(tr),-1)/255.; ytr=tr.targets.numpy()
Xte=te.data.numpy().reshape(len(te),-1)/255.; yte=te.targets.numpy()
itr=rng.permutation(len(Xtr))[:160]; Xtr,ytr=Xtr[itr],ytr[itr]
ite=rng.permutation(len(Xte))[:220]; Xte,yte=Xte[ite],yte[ite]
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Ztr,Zte=enc(Xtr),enc(Xte)
fl=rng.random(len(ytr))<0.25; ytr=ytr.copy(); ytr[fl]=rng.integers(0,10,fl.sum())
Zall=np.vstack([Ztr,Zte]); nc=len(Ztr)
print(f"FashionMNIST ntr={nc} nte={len(Zte)} NQ={NQ}",flush=True)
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
        de,t=kspec(ed,nz); rows.append((name,nz,de,t))
        print(f"{name:>8} {nz:>5.2f} {de:>6.2f} {t:>6.3f}",flush=True)
d=np.array([r[2] for r in rows]); a=np.array([r[3] for r in rows]); ld=np.log(d)
ent=np.array([r[0]!='product' for r in rows])
print(f"\nSpearman(d_eff,acc) ALL={spearmanr(d,a).correlation:+.3f}  ENTANGLED={spearmanr(d[ent],a[ent]).correlation:+.3f}",flush=True)
co=np.polyfit(ld[ent],a[ent],2); p=np.polyval(co,ld)
print(f"entangled global R^2={1-((a[ent]-p[ent])**2).sum()/((a[ent]-a[ent].mean())**2).sum():.3f}",flush=True)
print(f"product mean|resid| from entangled curve={np.abs(a[~ent]-p[~ent]).mean():.3f}",flush=True)
