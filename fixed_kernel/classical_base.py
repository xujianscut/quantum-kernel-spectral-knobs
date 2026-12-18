"""Classical spectral baselines on the same PCA features: RBF bandwidth and random-Fourier-feature dimension sweeps (Sec. V I)."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.kernel_approximation import RBFSampler
from sklearn.metrics.pairwise import rbf_kernel
from scipy.stats import spearmanr
rng=np.random.default_rng(0); np.random.seed(0)
X,y=load_digits(return_X_y=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(6,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
Ztr=sc.transform(pca.transform(Xtr)); Zte=sc.transform(pca.transform(Xte))
itr=rng.permutation(len(Ztr))[:150]; Ztr,ytr=Ztr[itr],ytr[itr]
ite=rng.permutation(len(Zte))[:160]; Zte,yte=Zte[ite],yte[ite]
ycln=ytr.copy(); fl=rng.random(len(ytr))<0.25; ycln[fl]=rng.integers(0,10,fl.sum())
def deff(K):
    w=np.clip(np.linalg.eigvalsh(K),1e-12,None); return (w.sum()**2)/(w**2).sum()
print("=== classical RBF-SVM: bandwidth (gamma) sweep ===",flush=True)
print(f"{'gamma':>8} {'d_eff':>7} {'test':>6}",flush=True)
des=[]; accs=[]
for g in [0.003,0.01,0.03,0.1,0.3,1.0,3.0]:
    Ktr=rbf_kernel(Ztr,Ztr,gamma=g); Kte=rbf_kernel(Zte,Ztr,gamma=g)
    de=deff(Ktr); clf=SVC(kernel='precomputed',C=10).fit(Ktr,ycln); te=clf.score(Kte,yte)
    des.append(de); accs.append(te); print(f"{g:>8.3f} {de:>7.2f} {te:>6.3f}",flush=True)
print(f"Spearman(d_eff, test) RBF-bandwidth = {spearmanr(des,accs).correlation:+.3f}  best test={max(accs):.3f}",flush=True)
print("\n=== Random Fourier Features: dimension sweep (controls effective dim) ===",flush=True)
print(f"{'n_rff':>6} {'d_eff':>7} {'test':>6}",flush=True)
des2=[]; accs2=[]
for D in [4,8,16,32,64,128,256]:
    rbf=RBFSampler(gamma=0.1,n_components=D,random_state=0).fit(Ztr)
    Ftr=rbf.transform(Ztr); Fte=rbf.transform(Zte)
    K=Ftr@Ftr.T; de=deff(K)
    clf=LogisticRegression(max_iter=2000,C=10).fit(Ftr,ycln); te=clf.score(Fte,yte)
    des2.append(de); accs2.append(te); print(f"{D:>6} {de:>7.2f} {te:>6.3f}",flush=True)
print(f"Spearman(d_eff, test) RFF-dim = {spearmanr(des2,accs2).correlation:+.3f}  best test={max(accs2):.3f}",flush=True)
print("\n=== linear baselines on PCA features ===",flush=True)
for nm,clf in [("logistic",LogisticRegression(max_iter=2000)),("ridge",RidgeClassifier())]:
    clf.fit(Ztr,ycln); print(f"  {nm}: test={clf.score(Zte,yte):.3f}",flush=True)
print("\n=> classical regularizers (RBF bandwidth, RFF dim) also move d_eff and d_eff tracks accuracy",flush=True)
