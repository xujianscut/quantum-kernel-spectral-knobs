"""Paired bootstrap interval and McNemar test for the hardware accuracy change, from the saved expectation values."""
import numpy as np
from sklearn.svm import SVC
d=np.load("hw_kawasaki_v2.npz")
ideal,hw,yc,yte=d["ideal"],d["hw"],d["yc"],d["yte"]
nc=len(yc); nte=len(yte)
print("n_train =",nc," n_test =",nte," n_features =",ideal.shape[1]," job:",d["jobid"])
def deff(F):
    K=F@F.T; w=np.clip(np.linalg.eigvalsh(K[:nc,:nc]),1e-9,None)
    return (w.sum()**2)/(w**2).sum()
def preds(F):
    K=F@F.T
    return SVC(kernel='precomputed',C=10).fit(K[:nc,:nc],yc).predict(K[nc:,:nc])
pi,ph=preds(ideal),preds(hw)
ci,ch=(pi==yte),(ph==yte)
ai,ah=ci.mean(),ch.mean()
print(f"d_eff ideal={deff(ideal):.2f} hw={deff(hw):.2f}")
print(f"acc ideal={ai:.4f} hw={ah:.4f} delta={ah-ai:+.4f}")
# paired bootstrap over test points
rng=np.random.default_rng(0); B=20000
idx=rng.integers(0,nte,(B,nte))
dboot=ch[idx].mean(1)-ci[idx].mean(1)
lo,hi=np.percentile(dboot,[2.5,97.5])
print(f"paired bootstrap 95% CI for delta: [{lo:+.4f}, {hi:+.4f}]  P(delta>0)={(dboot>0).mean():.3f}")
ai_lo,ai_hi=np.percentile(ci[idx].mean(1),[2.5,97.5]); ah_lo,ah_hi=np.percentile(ch[idx].mean(1),[2.5,97.5])
print(f"acc ideal 95% CI [{ai_lo:.3f},{ai_hi:.3f}]   acc hw 95% CI [{ah_lo:.3f},{ah_hi:.3f}]")
# McNemar
b=int((ci&~ch).sum()); c=int((~ci&ch).sum())
print(f"McNemar discordant: ideal-only-correct b={b}, hw-only-correct c={c}")
from scipy.stats import binomtest
print("exact McNemar two-sided p =",f"{binomtest(c,b+c,0.5).pvalue:.4f}" if b+c>0 else "n/a")
