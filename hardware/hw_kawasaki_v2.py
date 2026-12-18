"""IBM Heron (ibm_kawasaki) run of Sec. V J: binary Digits, L=3, 21 Pauli features, 30% label flips; ideal versus hardware deff and accuracy. Needs IBM_TOKEN in the environment."""
import os, numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.primitives import StatevectorEstimator
from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2
np.random.seed(0); rng=np.random.default_rng(0)
NQ=6; NL=3; theta=0.5*rng.standard_normal((NL,NQ))
X,y=load_digits(return_X_y=True); m=y<2; X,y=X[m],y[m]            # binary
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Ztr,Zte=enc(Xtr),enc(Xte)
itr=rng.permutation(len(Ztr))[:50]; Ztr,ytr=Ztr[itr],ytr[itr]
ite=rng.permutation(len(Zte))[:80]; Zte,yte=Zte[ite],yte[ite]
yc=ytr.copy(); fl=rng.random(len(yc))<0.30; yc[fl]=1-yc[fl]        # 30% label flip (binary)
edges=[(i,j) for i in range(NQ) for j in range(i+1,NQ)]
samples=np.vstack([Ztr,Zte]); nc=len(Ztr)
def feat(x):
    qc=QuantumCircuit(NQ)
    for l in range(NL):
        for i in range(NQ): qc.ry(float(x[i]+theta[l,i]),i); qc.rz(float(x[i]*0.7),i)
        for (a,b) in edges: qc.cx(a,b)
    return qc
obs=[SparsePauliOp.from_sparse_list([("Z",[q],1.0)],num_qubits=NQ) for q in range(NQ)]
obs+=[SparsePauliOp.from_sparse_list([("ZZ",[a,b],1.0)],num_qubits=NQ) for (a,b) in edges]   # 6+15=21
circs=[feat(x) for x in samples]
est0=StatevectorEstimator()
ideal=np.array([est0.run([(c,obs)]).result()[0].data.evs for c in circs])
def deff(F): K=F@F.T; w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-9,None); return (w.sum()**2)/(w**2).sum()
def acc(F): K=F@F.T; return SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],yc).score(K[nc:,:nc],yte)
print(f"IDEAL (noiseless): d_eff={deff(ideal):.2f} test_acc={acc(ideal):.3f}",flush=True)
svc=QiskitRuntimeService(channel="ibm_quantum_platform",token=os.environ["IBM_TOKEN"],instance="Riken internal-dedicated")
backend=svc.backend("ibm_kawasaki"); print("backend:",backend.name,"pending:",backend.status().pending_jobs,flush=True)
pm=generate_preset_pass_manager(optimization_level=1,backend=backend,seed_transpiler=0)
tcs=[pm.run(c) for c in circs]
pubs=[(tc,[o.apply_layout(tc.layout) for o in obs]) for tc in tcs]
est=EstimatorV2(mode=backend); est.options.default_shots=4096
job=est.run(pubs); print("JOB ID:",job.job_id(),"status:",job.status(),flush=True)
res=job.result(); hw=np.array([res[i].data.evs for i in range(len(circs))])
print(f"HARDWARE (real Heron): d_eff={deff(hw):.2f} test_acc={acc(hw):.3f}",flush=True)
print(f"=> Heron contracts d_eff {deff(ideal):.2f}->{deff(hw):.2f}, test {acc(ideal):.3f}->{acc(hw):.3f} (delta {acc(hw)-acc(ideal):+.3f})",flush=True)
np.savez("hw_kawasaki_v2.npz",ideal=ideal,hw=hw,yc=yc,yte=yte,jobid=job.job_id())
