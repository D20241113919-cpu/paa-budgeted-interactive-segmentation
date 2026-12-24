import validate_run as a
from validate_run import np,models,rows,v,Path
import pandas as pd
out=a.out
tabs=[pd.read_csv(out/(m+'.csv')) for m in models]
for tab in tabs:
 assert list(tab.key)==list(map(v.key,rows))
 assert (tab.area==tabs[0].area).all()
 assert tab.max_error.max()<=1e-12
print(pd.concat(tabs).groupby(['model','python','origin']).agg({'key':'count','masks':'sum','max_error':'max','case_seconds':'sum'}))
arr=np.stack([np.load(out/(m+'.npy')) for m in models],-1)
setup=np.stack([x.setup.to_numpy() for x in tabs],-1)
domain=np.array([v.DOMAINS.index(r['dataset']) for r in rows])
group=np.array([r['dataset']+'/'+r['stratum'] for r in rows])
rgb=[r['rgb_sha256'] for r in rows]
image=np.unique(rgb,return_inverse=True)[1]
outside=np.zeros((467,5),int)
for i,r in enumerate(rows):
 for j in r['outside_gt_recorded_starts']:outside[i,j]=1
print('outside',outside.sum(),'RGB',len(set(rgb)), 'n groups',len(set(group)))
assert outside.sum()==2
np.savez_compressed(out/'panel.npz',area=tabs[0].area.to_numpy(),setup=setup,data=arr,domain=domain,group=group,image=image,outside=outside)

