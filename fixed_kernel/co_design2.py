"""Sweet spot versus label-noise level ell at fixed C=10, all-to-all ansatz (Table VI), and clean-validation selection of the damping rate (Sec. V H)."""
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
np.random.seed(0); rng=np.random.default_rng(0)
NQ=6
X,y=load_digits(return_X_y=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Ztr,Zte=enc(Xtr),enc(Xte)
itr=rng.permutation(len(Ztr))[:200]; Ztr,ytr=Ztr[itr],ytr[itr]
ite=rng.permutation(len(Zte))[:250]; Zte,yte=Zte[ite],yte[ite]
ncore=150; Zcore,ycore0=Ztr[:ncore],ytr[:ncore]; Zval,yval=Ztr[ncore:],ytr[ncore:]  # val CLEAN
Zall=np.vstack([Zcore,Zval,Zte]); nc=len(Zcore); nv=len(Zval); nt=len(Zte)
print(f"ncore={nc} nval(CLEAN)={nv} ntest={nt} NQ={NQ}",flush=True)
NL=2; theta=0.5*rng.standard_normal((NL,NQ))
EDGE=[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]]
NOISES=[0.0,0.05,0.1,0.2,0.3,0.45,0.6,0.75,0.9]
def make(noise):
    dev=qml.device("default.mixed",wires=NQ)
    @qml.qnode(dev)
    def circ(x):
        for l in range(NL):
            for i in range(NQ): qml.RY(x[i]+theta[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
            if l<len(EDGE):
                for (a,b) in EDGE[l]: qml.CNOT(wires=[a,b])
            if noise>0:
                for i in range(NQ): qml.AmplitudeDamping(noise,wires=i)
        return qml.density_matrix(wires=range(NQ))
    return circ
def kernel(noise):
    circ=make(noise); V=np.stack([np.asarray(circ(z)).reshape(-1) for z in Zall])
    K=np.real(V@V.conj().T); w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-12,None)
    return K,(w.sum()**2)/(w**2).sum()
print("kernels...",flush=True); KER={};DEFF={}
for nz in NOISES:
    K,de=kernel(nz); KER[nz]=K; DEFF[nz]=de; print(f"  p={nz:.2f} d_eff={de:.2f}",flush=True)
def corrupt(yc,rate):
    yy=yc.copy(); m=rng.random(len(yy))<rate; yy[m]=rng.integers(0,10,m.sum()); return yy
def fe(K,ycore):
    clf=SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],ycore)
    return clf.score(K[nc:nc+nv,:nc],yval), clf.score(K[nc+nv:,:nc],yte)
print("\n=== co-design v2 (clean val) ===",flush=True)
print(f"{'lblN':>5} || "+" ".join(f"{nz:>5.2f}" for nz in NOISES)+" || pred/true",flush=True)
summ=[]
for ln in [0.0,0.10,0.25,0.40]:
    ycore=corrupt(ycore0,ln); vals=[];tsts=[]
    for nz in NOISES:
        v,t=fe(KER[nz],ycore); vals.append(v); tsts.append(t)
    vals=np.array(vals);tsts=np.array(tsts)
    jp=int(np.argmax(vals)); jt=int(np.argmax(tsts))
    summ.append((ln,NOISES[jp],NOISES[jt],tsts[jt],DEFF[NOISES[jt]],tsts[0]))
    print(f"{ln:>5.2f} || "+" ".join(f"{t:>5.3f}" for t in tsts)+f" || pred {NOISES[jp]:.2f}/true {NOISES[jt]:.2f} acc{tsts[jt]:.3f} deff{DEFF[NOISES[jt]]:.1f}",flush=True)
print("\n--- summary ---",flush=True)
print(f"{'lblnoise':>9}|{'p*true':>7}|{'p*pred':>7}|{'deff*':>6}|{'gain':>7}",flush=True)
for ln,pp,pt,acc,de,a0 in summ:
    print(f"{ln:>9.2f}|{pt:>7.2f}|{pp:>7.2f}|{de:>6.1f}|{acc-a0:>+7.3f}",flush=True)
pts=[s[2] for s in summ]
print(f"\np*_true monotone-nondecreasing in label noise: {all(pts[i]<=pts[i+1] for i in range(len(pts)-1))}",flush=True)
print(f"clean-val prediction matches true optimum: {sum(abs(s[1]-s[2])<1e-9 for s in summ)}/{len(summ)}",flush=True)
print(f"clean-val within one grid step of true: {sum(abs(NOISES.index(s[1])-NOISES.index(s[2]))<=1 for s in summ)}/{len(summ)}",flush=True)
