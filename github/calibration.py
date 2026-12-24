"""Recompute the exact allocation-loss decomposition figure and audit summary."""
from pathlib import Path
import sys,pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#99a9b1','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'paa13'})
root,dst=map(Path,sys.argv[1:3]);dst.mkdir(exist_ok=True)
v=pd.read_csv(root/'decomposition.csv').query("models==4")
assert len(v)==160
assert np.allclose(v.weighted-v.oracle,v.price+v.estimation+v.reweight,rtol=0,atol=2e-15)
assert min(v.price.min(),v.estimation.min())>=-1e-12
fig,ax=plt.subplots(1,2,figsize=(9,3.25),layout="constrained")
c=['#147581','#c95d2b','#4b416e']
for j,m in enumerate([2,3,5]):
 q=v[v.mult==m]
 x=np.sqrt(q.wide)*1000
 for a,y in zip(ax,[q.oracle_after,q.weighted]):
  a.scatter(x,np.sqrt(y)*1000,color=c[j],s=21,marker='os^'[j],alpha=.74,edgecolor='none',label=f'{m}H')
lim=max(np.sqrt(v[['wide','oracle_after','weighted']].max()))*1060
for a,t,lab in zip(ax,['a    Oracle after paying for the pilot','b    Learned schedule with the same charge'],['Oracle RMSE','Weighted pilot RMSE']):
 a.plot([0,lim],[0,lim],lw=1,color='#57697a',ls='--')
 a.set(xlabel='Wide RMSE (× 1,000)',ylabel=lab+' (× 1,000)',xlim=(0,lim),ylim=(0,lim));a.grid(alpha=.2)
 a.set_title(t,loc='left',fontsize=10,weight='bold')
 a.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.24))
for t in ['pdf','png','svg']:
 fig.savefig(dst/('Fig3_Calibration.'+t),dpi=320,bbox_inches='tight',metadata={'Date':None} if t=='svg' else {'CreationDate':None,'ModDate':None} if t=='pdf' else None)
plt.close(fig)

