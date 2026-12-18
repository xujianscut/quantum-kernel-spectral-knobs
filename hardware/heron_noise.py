"""Feature circuit transpiled to Heron native gates under the FakeTorino noise model at L=2 (Sec. V J)."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeTorino
np.random.seed(0); rng=np.random.default_rng(0)
NQ=6; NL=2; theta=0.5*rng.standard_normal((NL,NQ))
X,y=load_digits(return_X_y=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Ztr,Zte=enc(Xtr),enc(Xte)
itr=rng.permutation(len(Ztr))[:120]; Ztr,ytr=Ztr[itr],ytr[itr]
ite=rng.permutation(len(Zte))[:150]; Zte,yte=Zte[ite],yte[ite]
fl=rng.random(len(ytr))<0.25; ytr=ytr.copy(); ytr[fl]=rng.integers(0,10,fl.sum())
Zall=np.vstack([Ztr,Zte]); nc=len(Ztr)
edges=[(i,j) for i in range(NQ) for j in range(i+1,NQ)]
def feat_circ(x):
    qc=QuantumCircuit(NQ)
    for l in range(NL):
        for i in range(NQ): qc.ry(float(x[i]+theta[l,i]),i); qc.rz(float(x[i]*0.7),i)
        for (a,b) in edges: qc.cx(a,b)
    return qc
heron=FakeTorino(); nm=NoiseModel.from_backend(heron)
NATIVE=['sx','rz','cz','x','id']
print("Heron:",heron.name,"native gates for transpile:",NATIVE,flush=True)
sim_clean=AerSimulator(method="density_matrix")
sim_heron=AerSimulator(method="density_matrix",noise_model=nm)
def kernel(sim,noisy):
    Rs=[]
    for z in Zall:
        qc=transpile(feat_circ(z),basis_gates=NATIVE,optimization_level=1,seed_transpiler=0)
        qc.save_density_matrix()
        Rs.append(np.asarray(sim.run(qc).result().data(0)['density_matrix']).reshape(-1))
    V=np.stack(Rs); K=np.real(V@V.conj().T)
    w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-12,None); de=(w.sum()**2)/(w**2).sum()
    clf=SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],ytr)
    return de,clf.score(K[nc:,:nc],yte)
print("noiseless...",flush=True); de0,te0=kernel(sim_clean,False)
print(f"  noiseless: d_eff={de0:.2f} test={te0:.3f}",flush=True)
print("Heron noise model...",flush=True); deh,teh=kernel(sim_heron,True)
print(f"  Heron:     d_eff={deh:.2f} test={teh:.3f}  (delta {teh-te0:+.3f})",flush=True)
print(f"\n=> Heron noise contracts d_eff {de0:.1f}->{deh:.1f}, test {te0:.3f}->{teh:.3f}",flush=True)
