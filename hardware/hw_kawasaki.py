"""IBM Heron (ibm_kawasaki) run without label noise at larger depth, the non-overfitting run mentioned in Sec. V J. Needs IBM_TOKEN in the environment."""
import os, numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.primitives import StatevectorEstimator
from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2
np.random.seed(0); rng=np.random.default_rng(0)
NQ=6; NL=5; theta=0.5*rng.standard_normal((NL,NQ))      # DEEPER: 5 layers
X,y=load_digits(return_X_y=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Ztr,Zte=enc(Xtr),enc(Xte)
itr=rng.permutation(len(Ztr))[:40]; Ztr,ytr=Ztr[itr],ytr[itr]
ite=rng.permutation(len(Zte))[:30]; Zte,yte=Zte[ite],yte[ite]
yc=ytr.copy(); fl=rng.random(len(yc))<0.25; yc[fl]=rng.integers(0,10,fl.sum())
edges=[(i,j) for i in range(NQ) for j in range(i+1,NQ)]
samples=np.vstack([Ztr,Zte]); nc=len(Ztr)
def feat(x):
    qc=QuantumCircuit(NQ)
    for l in range(NL):
        for i in range(NQ): qc.ry(float(x[i]+theta[l,i]),i); qc.rz(float(x[i]*0.7),i)
        for (a,b) in edges: qc.cx(a,b)
    return qc
# observables: 6 single-Z + 6 ZZ (ring) = 12 features
obs=[SparsePauliOp.from_sparse_list([("Z",[q],1.0)],num_qubits=NQ) for q in range(NQ)]
obs+=[SparsePauliOp.from_sparse_list([("ZZ",[q,(q+1)%NQ],1.0)],num_qubits=NQ) for q in range(NQ)]
circs=[feat(x) for x in samples]
# ideal
est0=StatevectorEstimator()
ideal=np.array([est0.run([(c,obs)]).result()[0].data.evs for c in circs])
def deff(F): K=F@F.T; w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-9,None); return (w.sum()**2)/(w**2).sum()
def acc(F):
    K=F@F.T; clf=SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],yc); return clf.score(K[nc:,:nc],yte)
print(f"ideal: d_eff={deff(ideal):.2f} acc={acc(ideal):.3f}  mean|feat|={np.abs(ideal).mean():.3f}",flush=True)
# hardware on dedicated kawasaki
svc=QiskitRuntimeService(channel="ibm_quantum_platform",token=os.environ["IBM_TOKEN"],instance="Riken internal-dedicated")
backend=svc.backend("ibm_kawasaki"); print("backend:",backend.name,"pending:",backend.status().pending_jobs,flush=True)
pm=generate_preset_pass_manager(optimization_level=1,backend=backend,seed_transpiler=0)
tcs=[pm.run(c) for c in circs]
pubs=[(tc,[o.apply_layout(tc.layout) for o in obs]) for tc in tcs]
est=EstimatorV2(mode=backend); est.options.default_shots=4096
job=est.run(pubs); print("JOB ID:",job.job_id(),"status:",job.status(),flush=True)
res=job.result()
hw=np.array([res[i].data.evs for i in range(len(circs))])
print(f"hardware: d_eff={deff(hw):.2f} acc={acc(hw):.3f}  mean|feat|={np.abs(hw).mean():.3f}",flush=True)
print(f"=> Heron contracts d_eff {deff(ideal):.2f}->{deff(hw):.2f} ({deff(hw)/deff(ideal):.2f}x), feat magnitude {np.abs(hw).mean()/np.abs(ideal).mean():.2f}x, acc {acc(ideal):.3f}->{acc(hw):.3f}",flush=True)
np.savez("hw_kawasaki.npz",ideal=ideal,hw=hw,jobid=job.job_id())
