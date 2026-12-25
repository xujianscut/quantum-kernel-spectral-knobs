"""Dataset examples (Fig. 3)."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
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
