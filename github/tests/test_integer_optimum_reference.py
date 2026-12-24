"""Independent exhaustive toy reference for the declared integer optimizer.

No fixture below is a scientific segmentation result or a runtime observation.
"""
import itertools,math,unittest
import numpy as np
from paaeval.allocation import Pilot,Stratum,plan,oracle_plan
from paaeval.allocation import METHODS

NONTRIVIAL=('neyman_cost','pilot_paired_variance','pilot_model_selection','oracle_variance')
def legal(spec,mode):
    for size in range(1,spec.images+1):
        for part in itertools.combinations_with_replacement(range(1,spec.starts+1),size):
            if mode=='neyman_cost' and len(set(part))!=1:continue
            yield part

def target_loss(part,spec,components,mode,mu,se):
    a=np.array(part,float);n=len(a)
    if mode=='neyman_cost':
        return spec.weight**2 * np.mean(components.sum(0)) / sum(part)
    f=(1/n-1/spec.images)*components[0]
    f+=((1/a).sum()-n/spec.starts)/n**2*components[1]
    f+=(1/a).sum()/n**2*components[2]
    if mode=='pilot_model_selection':
        all_weights=1/(mu**2+se**2+.01**2)
        all_weights=np.clip(all_weights,0,20*np.min(all_weights))
        return spec.weight**2*(f*all_weights).sum()/all_weights.sum()
    return spec.weight**2*np.mean(f)

def ticks(spec,part,unit,quantum):
    if unit=='trajectories':return sum(part)
    return math.ceil((spec.encode*len(part)+spec.rollover*sum(part))/quantum-1e-12)

def brute(specs,mode,pilot,target,kind,budget,quantum):
    divisor=quantum if kind=='seconds' else 1
    pilot_bill=0.0 if mode=='oracle_variance' else (pilot.pilot_seconds if kind=='seconds' else pilot.pilot_trajectories)
    max_after=math.floor(budget/divisor+1e-12)-math.ceil(pilot_bill/divisor-1e-12)
    values=[]
    for combination in itertools.product(*(list(legal(spec,mode)) for spec in specs)):
        cost=sum(ticks(spec,r,kind,divisor) for spec,r in zip(specs,combination,strict=True))
        if cost<=max_after:
            values.append(sum(target_loss(r,s,(target[i] if mode=='oracle_variance' else pilot.paired_components[s.tier]),
                          mode,pilot.means,pilot.errors) for i,(s,r) in enumerate(zip(specs,combination,strict=True))))
    return min(values,default=np.inf),max_after

class ExactIntegerReference(unittest.TestCase):
    def test_integer_choices_match_independent_cartesian_search(self):
        comps=np.array([[[.0031,.0054,.0068],[.019,.011,.005],[.002,.003,.001]],
                        [[.035,.013,.009],[.002,.011,.004],[.003,.001,.001]],
                        [[.025,.020,.010],[.006,.012,.022],[.002,.004,.005]]])
        expected=[comps[0][::-1],comps[1][::-1],comps[2][::-1]]
        specs=[Stratum('a',3,3,.2,0,.71,.4),Stratum('b',3,2,.3,1,.18,.53),Stratum('c',2,3,.5,2,.55,.22)]
        pilot=Pilot(comps,np.array([.002,.02,.09]),np.array([.013,.015,.003]),4,1.17,('external-source',),
                    ((0,1),(0,2),(1,2)))
        q=.05
        for mode in NONTRIVIAL:
            for kind,caps in [('trajectories',(4,8,10,16)),('seconds',(1.,4.,5.,8.))]:
                for budget in caps:
                    with self.subTest(mode=mode,kind=kind,budget=budget):
                        best,cap=brute(specs,mode,pilot,expected,kind,budget,q)
                        declared=oracle_plan(specs,budget,kind,expected,q) if mode=='oracle_variance' else plan(specs,mode,budget,kind,pilot,q)
                        self.assertEqual(np.isfinite(best),'allocations' in declared)
                        if not np.isfinite(best):continue
                        self.assertAlmostEqual(float(best),float(declared['objective']),places=12)
                        cost=sum(ticks(s,r,kind,q) for s,r in zip(specs,declared['allocations'],strict=True))
                        self.assertLessEqual(cost,cap)
    def test_declared_baseline_set_is_not_shortened(self):
        self.assertTrue(set(NONTRIVIAL) <= set(METHODS))
        self.assertTrue({'wide','deep','uniform_balanced','unequal_balanced'}<=set(METHODS))

if __name__=='__main__':unittest.main()
