from pathlib import Path
import pandas as pd,sys
dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True)
for k in ['means','seeds','differences','plans','decomposition','contrasts']:
 chunks=[Path(sys.argv[2]+str(i))/(k+'.csv') for i in range(5)]
 lines=[p.read_text().splitlines() for p in chunks]
 if len({a[0] for a in lines})==1:
  (dest/(k+'.csv')).write_text('\n'.join([lines[0][0]]+[r for a in lines for r in a[1:]])+'\n')
 else:
  pd.concat([pd.read_csv(p) for p in chunks],ignore_index=True).to_csv(dest/(k+'.csv'),index=False,float_format='%.14g')

