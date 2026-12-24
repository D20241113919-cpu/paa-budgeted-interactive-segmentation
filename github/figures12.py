import sys,os
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import combinations
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#99a9b1','axes.labelcolor':'#162c3c','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'paa12'})
D=['original_coco','reserved_coco','davis','berkeley','grabcut']
M=['sam2-tiny','sam2-small','simpleclick','ritm']
labels=['Tiny','Small','SimpleClick','RITM']
methods=['wide','deep','uniform_balanced','unequal_balanced','neyman_cost','pilot_paired_variance','pilot_model_selection','oracle_variance']
short=['Wide','Deep','Balanced','Unequal','Neyman','Equal pilot','Weighted pilot','Oracle']
ds=['COCO original','COCO reserved','DAVIS','Berkeley','GrabCut']
clr=['#176e85','#cb5b23','#382c67','#508044']
base=Path(sys.argv[1]);dst=Path(sys.argv[2]);dst.mkdir(exist_ok=True)
A,B,F,R=[pd.read_csv(base/(n+'.csv')) for n in ['means','differences','seeds','plans']]
assert [len(x) for x in (A,B,F,R)]==[300,450,1100,5400]
R=R[R.models==4].copy()
def save(fig,f):
 for ext in ['pdf','png','svg']:
  fig.savefig(dst/(f+'.'+ext),dpi=320,bbox_inches='tight',metadata={'Date':None} if ext=='svg' else {'CreationDate':None,'ModDate':None} if ext=='pdf' else None)
 plt.close(fig)
fig,ax=plt.subplots(3,5,figsize=(10,5.7),sharex=True,sharey=True)
for j,p in enumerate(['P1','P2','P3']):
 for i,d in enumerate(D):
  a=ax[j,i];a.grid(axis='y',alpha=.22)
  for h,m in enumerate(M):
   q=A.query('panel==@d and model==@m and policy==@p').sort_values('click')
   a.plot(range(5),q.iou,marker='o^sD'[h],markersize=3,lw=1.45,color=clr[h],ls=['-','--','-.',':'][h],label=labels[h])
  if not j:a.set_title(ds[i],weight='bold',fontsize=10)
  if not i:a.set_ylabel(p+'    IoU')
  a.set_xticks(range(5),[1,2,3,5,10]);a.set_ylim(np.floor(A.iou.min()*10)/10,1.004)
fig.legend(*ax[0,0].get_legend_handles_labels(),ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.51,1.015))
fig.supxlabel('Nominal click count',fontsize=10,y=.018);fig.subplots_adjust(wspace=.14,hspace=.17)
save(fig,'Fig1_IoU')
C=R.query("kind=='trajectories'").copy()
keys=['panel','policy','click','mult']
C['common']=C.groupby(keys).feasible.transform('min')
common=C[C.common==1]
summary=common.groupby(['method','mult'])[['gap_rmse','error','regret','practical','paths','records','pilot']].mean()
summary.to_csv(base/'common.csv')
fig,ax=plt.subplots(1,3,figsize=(10,3.7),sharey=True)
for a,(x,name,fac) in zip(ax,[('gap_rmse','Pairwise gap RMSE',1),('error','Wrong choice (%)',100),('regret','Mean regret (× 1,000)',1000)]):
 for j,b in enumerate([2,3,5]):
  v=summary.xs(b,level=1).reindex(methods)[x]*fac
  a.scatter(v,np.arange(8)+(j-1)*.18,c=clr[j],s=24,marker='os^'[j],label=str(b)+'H',zorder=4)
 a.set_yticks(range(8),short);a.set_title(name,weight='bold',fontsize=10)
 a.axhline(6.5,ls='--',lw=.7,color='gray');a.grid(axis='x',alpha=.22);a.set_xlim(left=0)
ax[0].invert_yaxis();fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.105),frameon=False,ncol=3)
fig.subplots_adjust(wspace=.2)
save(fig,'Fig2_Schedules')
T=R.query("kind=='seconds'").copy()
for c in ['correct','wrong_attempt','completion']:T[c]=T[c].fillna(0)
T['late']=T.feasible-T.completion;T['infeasible']=1-T.feasible
cols=['correct','wrong_attempt','late','infeasible']
Z=T.groupby(['method','mult'])[cols].mean();Z.to_csv(base/'deadlines.csv')
fig,ax=plt.subplots(1,3,figsize=(10,3.8),sharey=True)
for a,b in zip(ax,[2,3,5]):
 left=np.zeros(8)
 for c,label,color in zip(cols,['Correct','Wrong','Late','Infeasible'],['#107581','#c4592c','#a6b8c2','#e3e8eb']):
  v=100*Z.xs(b,level=1).reindex(methods)[c].to_numpy()
  a.barh(range(8),v,left=left,color=color,height=.69,label=label);left+=v
 assert np.allclose(left,100)
 a.set_title('Budget factor '+str(b),weight='bold',fontsize=10)
 a.set_xlim(0,100);a.set_yticks(range(8),short);a.set_xticks([0,25,50,75,100]);a.axhline(6.5,ls='--',color='gray',lw=.7)
ax[0].invert_yaxis();fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.11),ncol=4,frameon=False)
fig.supxlabel('Share of all scheduled attempts (%)',fontsize=10,y=-.02)
save(fig,'Fig4_Deadline')
print('All common',len(common)//8)
print(summary.round(5).to_string())
print('Timing',T.groupby('method')[cols].mean().round(5))
print(A.groupby(['model','click']).iou.mean().unstack().round(6))
print(A[A.winner==1].groupby(['click','model']).size())
print(B.groupby('click')[['between','within','stochastic']].mean())

