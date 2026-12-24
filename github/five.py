"""Bounded engineering example. The 5-record example has no trained allocation."""
import sys,numpy as np,pandas as pd
from pathlib import Path
from paaeval.allocation import components,replay,Stratum
from itertools import combinations
folder=Path(sys.argv[1])
A=np.load(folder/'pilot5.npy');assert A.shape==(5,5,11,10,4)
res=[]
for p,l in [('P1',slice(0,1)),('P2',slice(1,6)),('P3',slice(6,11))]:
 for k in [1,2,3,5,10]:
  y=A[:,:,l,k-1,:];spec=Stratum('diagnostic',5,5,1.,0)
  for name,r in [('spread',(1,1,1,1,1)),('concentrate',(5,)),('mixed',(2,2,1)),('all_starts',(5,5,5,5,5))]:
   q=replay([spec],[y],dict(allocations=[r],pilot_cost=0,predicted_consumption=sum(r),budget=sum(r)))
   res.append([p,k,name,sum(r),*q['truth'],np.mean(np.square(q['rmse_gaps']))**.5,q['wrong_rate'],q['practical_wrong_rate'],q['regret'],*q['choice_counts']])
f=pd.DataFrame(res,columns='policy click design count tiny small simple ritm gap_rmse wrong practical regret selected_tiny selected_small selected_simple selected_ritm'.split())
f.to_csv(folder/'diagnostic.csv',index=False);print(f.groupby('design')[['gap_rmse','wrong','practical','regret']].mean())
