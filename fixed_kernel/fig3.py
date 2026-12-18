"""Plot of the sign flip (Fig. 5)."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import numpy as np
# overfit (expressive, 25% noisy labels): d_eff, test
ov_d=[38.22,30.92,23.12,11.17,5.43,2.46,1.56]; ov_t=[0.637,0.662,0.688,0.775,0.781,0.794,0.744]
# underfit (3-qubit product, clean): d_eff, test
un_d=[3.73,3.46,3.21,2.76,2.37,1.91,1.56]; un_t=[0.775,0.775,0.775,0.775,0.765,0.755,0.730]
fig,ax=plt.subplots(1,2,figsize=(7.4,3.1))
ax[0].plot(ov_d,ov_t,'o-',c='C3',lw=1.6); ax[0].set_xscale('log')
ax[0].set_title(r'Overfitting: lower $d_\mathrm{eff}$ helps',fontsize=10)
ax[0].set_xlabel(r'$d_\mathrm{eff}$ (log)'); ax[0].set_ylabel('test accuracy')
ax[0].annotate('noise $\\uparrow$',xy=(3,0.79),xytext=(12,0.66),arrowprops=dict(arrowstyle='->',color='gray'),fontsize=8,color='gray')
ax[0].text(0.05,0.92,r'$\rho=-0.79$',transform=ax[0].transAxes,fontsize=9)
ax[0].grid(alpha=.25)
ax[1].plot(un_d,un_t,'s-',c='C0',lw=1.6); ax[1].set_xscale('log')
ax[1].set_title(r'Underfitting: lower $d_\mathrm{eff}$ hurts',fontsize=10)
ax[1].set_xlabel(r'$d_\mathrm{eff}$ (log)')
ax[1].annotate('noise $\\uparrow$',xy=(1.7,0.73),xytext=(3.2,0.745),arrowprops=dict(arrowstyle='->',color='gray'),fontsize=8,color='gray')
ax[1].text(0.05,0.92,r'$\rho=+0.91$',transform=ax[1].transAxes,fontsize=9)
ax[1].grid(alpha=.25)
plt.tight_layout(); plt.savefig('sign_flip.pdf'); print('saved sign_flip.pdf')
