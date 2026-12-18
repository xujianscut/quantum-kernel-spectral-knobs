"""QCNN-like trained map (two brick layers of 2-qubit convolutions, full readout), overfitting regime, noise on/off (Table XII)."""
import numpy as np, pennylane as qml, pennylane.numpy as pnp
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
np.random.seed(0); rng=np.random.default_rng(0); NQ=6; C=10
X,y=load_digits(return_X_y=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Xtr,Xte=enc(Xtr),enc(Xte)
itr=rng.permutation(len(Xtr))[:60]; Xtr,ytr=Xtr[itr],ytr[itr]
ite=rng.permutation(len(Xte))[:150]; Xte,yte=Xte[ite],yte[ite]
fl=rng.random(len(ytr))<0.30; ytr=ytr.copy(); ytr[fl]=rng.integers(0,10,fl.sum())
def conv(w,a,b):
    qml.RY(w[0],wires=a); qml.RY(w[1],wires=b); qml.CNOT(wires=[a,b])
    qml.RZ(w[2],wires=a); qml.RZ(w[3],wires=b); qml.CNOT(wires=[b,a])
def make(noise):
    dev=qml.device("default.mixed" if noise>0 else "default.qubit",wires=NQ)
    @qml.qnode(dev,diff_method="backprop")
    def qn(x,w):
        for i in range(NQ): qml.RY(x[i],wires=i); qml.RZ(x[i]*0.7,wires=i)
        for L in range(2):  # two convolution layers (brick), no pooling -> full readout
            for k,(a,b) in enumerate([(0,1),(2,3),(4,5)]): conv(w[L,0,k],a,b)
            for k,(a,b) in enumerate([(1,2),(3,4),(5,0)]): conv(w[L,1,k],a,b)
            if noise>0:
                for i in range(NQ): qml.AmplitudeDamping(noise,wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(NQ)]
    return qn
def feats(qn,w,Xs): return pnp.stack([pnp.stack(qn(x,w)) for x in Xs])
def softmax(z): z=z-pnp.max(z,1,keepdims=True); e=pnp.exp(z); return e/pnp.sum(e,1,keepdims=True)
def deff(F): K=np.array(F)@np.array(F).T; w=np.clip(np.linalg.eigvalsh(K),1e-9,None); return (w.sum()**2)/(w**2).sum()
def train(noise,ep=50):
    qn=make(noise); w=pnp.array(0.1*rng.standard_normal((2,2,3,4)),requires_grad=True)
    Wh=pnp.array(0.1*rng.standard_normal((C,NQ)),requires_grad=True); bh=pnp.array(np.zeros(C),requires_grad=True)
    opt=qml.AdamOptimizer(0.05)
    def loss(w,Wh,bh):
        F=feats(qn,w,Xtr); p=softmax(F@Wh.T+bh); return -pnp.mean(pnp.log(p[np.arange(len(ytr)),ytr]+1e-9))
    for e in range(ep): (w,Wh,bh),_=opt.step_and_cost(loss,w,Wh,bh)
    Ftr=np.array(feats(qn,w,Xtr)); Fte=np.array(feats(qn,w,Xte))
    tr=(np.argmax(Ftr@np.array(Wh).T+np.array(bh),1)==ytr).mean()
    te=(np.argmax(Fte@np.array(Wh).T+np.array(bh),1)==yte).mean()
    return tr,te,deff(Fte),tr-te
r0=train(0.0); r1=train(0.15)
print(f"QCNN no-noise:  test={r0[1]:.3f} d_eff={r0[2]:.2f} gap={r0[3]:.3f}",flush=True)
print(f"QCNN inj-noise: test={r1[1]:.3f} d_eff={r1[2]:.2f} gap={r1[3]:.3f}",flush=True)
print(f"=> dd_eff={r1[2]-r0[2]:+.2f} dtest={r1[1]-r0[1]:+.3f} dgap={r1[3]-r0[3]:+.3f}",flush=True)
