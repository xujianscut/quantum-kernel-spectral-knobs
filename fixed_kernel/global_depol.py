"""Global depolarizing family: check of Eq. (4) against density-matrix simulation and the exact family at 8, 10 and 12 qubits (Sec. V F)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from scipy.stats import spearmanr
np.random.seed(0); rng=np.random.default_rng(0)
def state_kernel(NQ,NL,edges,Z):  # K0[i,j]=|<psi_i|psi_j>|^2 via statevectors
    theta=0.5*rng.standard_normal((NL,NQ))
    dev=qml.device("default.qubit",wires=NQ)
    @qml.qnode(dev)
    def c(x):
        for l in range(NL):
            for i in range(NQ): qml.RY(x[i]+theta[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
            for (a,b) in edges: qml.CNOT(wires=[a,b])
        return qml.state()
    S=np.stack([np.asarray(c(z)) for z in Z])          # (N, 2^NQ) complex
    return np.abs(S.conj()@S.T)**2                      # fidelity kernel
def deff(Ktr): w=np.clip(np.linalg.eigvalsh(Ktr),1e-12,None); return (w.sum()**2)/(w**2).sum()
# ---- (1) verify eq.(4) exactly at n_q=4 (statevector vs density-matrix depol) ----
NQ=4; X,y=load_digits(return_X_y=True)
Xtr,_,ytr,_=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
Z=np.clip(sc.transform(pca.transform(Xtr[:30])),-3,3)*0.9
ed=[(i,j) for i in range(NQ) for j in range(i+1,NQ)]
K0=state_kernel(NQ,2,ed,Z); D=2**NQ; p=0.3
Kp_analytic=(1-p)**2*K0+p*(2-p)/D*np.ones_like(K0)
dev=qml.device("default.mixed",wires=NQ); th=0.5*rng.standard_normal((2,NQ))
@qml.qnode(dev)
def cm(x):
    for l in range(2):
        for i in range(NQ): qml.RY(x[i]+th[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
        for (a,b) in ed: qml.CNOT(wires=[a,b])
    return qml.density_matrix(wires=range(NQ))
# global depolarizing applied once at end: rho_p=(1-p)rho+p I/D
R=[np.asarray(cm(z)) for z in Z]
Rp=[(1-p)*r+p*np.eye(D)/D for r in R]
Vp=np.stack([r.reshape(-1) for r in Rp]); Kp_sim=np.real(Vp@Vp.conj().T)
# note: statevector th differs from cm th; rebuild K0 with same th for fair check
@qml.qnode(qml.device("default.qubit",wires=NQ))
def cs(x):
    for l in range(2):
        for i in range(NQ): qml.RY(x[i]+th[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
        for (a,b) in ed: qml.CNOT(wires=[a,b])
    return qml.state()
S=np.stack([np.asarray(cs(z)) for z in Z]); K0b=np.abs(S.conj()@S.T)**2
Kp_an2=(1-p)**2*K0b+p*(2-p)/D*np.ones_like(K0b)
print(f"[eq.4 check n_q=4,p=0.3] max|Kp_sim - analytic| = {np.abs(Kp_sim-Kp_an2).max():.2e}",flush=True)
# ---- (2) EXACT depolarizing collapse at scale ----
P=[0.0,0.1,0.2,0.3,0.45,0.6,0.8]
for NQ in [8,10,12]:
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
    pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
    enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
    Ztr,Zte=enc(Xtr),enc(Xte)
    itr=rng.permutation(len(Ztr))[:160]; Ztr,ytr2=Ztr[itr],ytr[itr]
    ite=rng.permutation(len(Zte))[:200]; Zte,yte2=Zte[ite],yte[ite]
    nc=len(Ztr); yc=ytr2.copy(); fl=rng.random(nc)<0.25; yc[fl]=rng.integers(0,10,fl.sum())
    ed=[(i,j) for i in range(NQ) for j in range(i+1,NQ)]
    K0=state_kernel(NQ,2,ed,np.vstack([Ztr,Zte])); D=2**NQ
    des=[];acc=[]
    for p in P:
        Kp=(1-p)**2*K0+p*(2-p)/D*np.ones_like(K0)
        des.append(deff(Kp[:nc,:nc]))
        clf=SVC(kernel='precomputed',C=10).fit(Kp[:nc,:nc],yc); acc.append(clf.score(Kp[nc:,:nc],yte2))
    ld=np.log(des); co=np.polyfit(ld,acc,2); pr=np.polyval(co,ld)
    R2=1-((np.array(acc)-pr)**2).sum()/((np.array(acc)-np.mean(acc))**2).sum()
    mono=all(des[i]>des[i+1] for i in range(len(des)-1))
    print(f"[n_q={NQ}] EXACT depol collapse: Spearman(d_eff,acc)={spearmanr(des,acc).correlation:.3f} R2={R2:.3f} d_eff_strictly_decreasing={mono} gain={max(acc)-acc[0]:+.3f}",flush=True)
