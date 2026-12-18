"""Dataset examples (Fig. 3) and kernel-PCA embedding plus spectrum versus damping rate (Fig. 4)."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import numpy as np, pennylane as qml
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA, KernelPCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
np.random.seed(0); rng=np.random.default_rng(0); NQ=6; NL=2; theta=0.5*rng.standard_normal((NL,NQ))
# ---- (1) dataset sample images ----
dig=load_digits()
from torchvision import datasets as TD
fm=TD.FashionMNIST('data',train=True,download=True)
try:
    from medmnist import BloodMNIST; bl=BloodMNIST(split='train',download=True,size=28,root='data'); has_bl=True
except Exception as e: has_bl=False; print("blood load fail",e)
fig,axes=plt.subplots(3,8,figsize=(8,3.2))
for j in range(8):
    axes[0,j].imshow(dig.images[dig.target==j%10][j%5],cmap='gray'); 
    axes[1,j].imshow(fm.data[fm.targets==j][0].numpy(),cmap='gray')
    if has_bl: axes[2,j].imshow(bl.imgs[bl.labels.ravel()==j%8][0])
for a in axes.ravel(): a.axis('off')
axes[0,0].set_ylabel('Digits',rotation=0,labelpad=25); 
for r,nm in zip(range(3),['Digits','Fashion','Blood']): axes[r,0].text(-0.6,0.5,nm,transform=axes[r,0].transAxes,fontsize=9,va='center',ha='right')
plt.suptitle('Benchmark datasets (reduced to 6 PCA features)',fontsize=10); plt.tight_layout()
plt.savefig('datasets.pdf',bbox_inches='tight'); print('saved datasets.pdf',flush=True)
# ---- (2,3) quantum kernel-PCA embedding + spectrum vs noise (digits) ----
X,y=load_digits(return_X_y=True); m=y<5; X,y=X[m],y[m]   # 5 classes for clarity
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,random_state=0,stratify=y)
pca=PCA(NQ,random_state=0).fit(Xtr); sc=StandardScaler().fit(pca.transform(Xtr))
enc=lambda A:np.clip(sc.transform(pca.transform(A)),-3,3)*0.9
Zte=enc(Xte); ite=rng.permutation(len(Zte))[:200]; Zte,yte=Zte[ite],yte[ite]
edges=[[(i,j) for i in range(NQ) for j in range(i+1,NQ)]]
def Kfull(nz):
    dev=qml.device("default.mixed",wires=NQ)
    @qml.qnode(dev)
    def c(x):
        for l in range(NL):
            for i in range(NQ): qml.RY(x[i]+theta[l,i],wires=i); qml.RZ(x[i]*0.7,wires=i)
            for (a,b) in edges[0]: qml.CNOT(wires=[a,b])
            if nz>0:
                for i in range(NQ): qml.AmplitudeDamping(nz,wires=i)
        return qml.density_matrix(wires=range(NQ))
    V=np.stack([np.asarray(c(z)).reshape(-1) for z in Zte]); return np.real(V@V.conj().T)
fig,ax=plt.subplots(1,3,figsize=(9.5,3.1))
for k,nz in enumerate([0.0,0.45]):
    K=Kfull(nz); emb=KernelPCA(n_components=2,kernel='precomputed').fit_transform(K)
    sca=ax[k].scatter(emb[:,0],emb[:,1],c=yte,cmap='tab10',s=14)
    ax[k].set_title(f'quantum kernel-PCA, noise p={nz}',fontsize=9); ax[k].set_xticks([]); ax[k].set_yticks([])
# spectrum decay
ax[2].set_title('kernel spectrum vs noise',fontsize=9)
for nz in [0.0,0.1,0.3,0.45,0.6]:
    w=np.sort(np.clip(np.linalg.eigvalsh(Kfull(nz)),1e-9,None))[::-1]
    ax[2].semilogy(w[:40]/w.sum(),label=f'p={nz}',lw=1.3)
ax[2].set_xlabel('eigenvalue index'); ax[2].set_ylabel('normalized $\\lambda_i$'); ax[2].legend(fontsize=6)
plt.tight_layout(); plt.savefig('feature_geometry.pdf',bbox_inches='tight'); print('saved feature_geometry.pdf',flush=True)
