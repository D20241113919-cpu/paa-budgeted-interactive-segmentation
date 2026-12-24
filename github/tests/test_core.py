import itertools,unittest
import numpy as np
from paaeval.common import calc_iou,pick_corrective
from paaeval.allocation import Stratum,components,var_design,plan,pilot_fit,oracle_plan,replay

class Core(unittest.TestCase):
    def test_same_sign_and_valid_no_repeat(self):
        a=np.zeros((10,10),dtype=bool); b=a.copy(); a[3:8,2:8]=True; b[0,0]=True
        valid=np.ones_like(a);valid[7,7]=False
        prev=[(5,5,1)]
        rng={}
        for p in ("P1","P2","P3"):
            c,re=pick_corrective(a,b,valid,prev,p,1)
            x,y,s=c
            self.assertEqual(s,1);self.assertIsNone(re);self.assertNotEqual((x,y),(5,5))
            self.assertEqual(c,pick_corrective(a,b,valid,prev,p,1)[0])
            self.assertTrue(a[y,x] and valid[y,x] and not b[y,x])
        # Exhaustively sample seeded P3 over the tiny 2-pixel valid error set.
        a=np.eye(2,dtype=bool);b=np.zeros((2,2),dtype=bool);v=np.ones_like(a)
        c=np.bincount([pick_corrective(a,b,v,[],"P3",i)[0][0] for i in range(800)])
        self.assertEqual(len(c),2);self.assertLess(abs(float(c[0]-c[1])),90)
        self.assertEqual(pick_corrective(a,a,v,[],"P3",0)[1],"perfect_on_valid_pixels")
    def test_variance_exact(self):
        x=np.arange(30.).reshape(3,5,2,1)/30.
        c=components(x);s=Stratum("A",3,5,1,0)
        # Exhaustive unequal two-image design; randomize allocation order.
        means=[]
        for i,j in itertools.permutations(range(3),2):
            for p,q in itertools.combinations(range(5),2):
                for r in range(5):
                    for u,v,w in itertools.product(range(2),repeat=3):
                        means.append((.5*(x[i,p,u,0]+x[i,q,v,0])+x[j,r,w,0])*.5)
        self.assertAlmostEqual(np.var(means),float(var_design(c,s,(2,1))[0]))
        self.assertAlmostEqual(np.mean(means),float(x.mean()))
    def test_budget_and_leak_boundary(self):
        s=tuple(Stratum(k,3,5,.25,0,.40,.30) for k in "abcd")
        rr=np.random.default_rng(0)
        x=[rr.random((3,5,2,3)) for _ in s]
        p=pilot_fit([("outside",0,x[0])],3,["a"])
        b=plan(s,"pilot_model_selection",18,pilot=p)
        self.assertLessEqual(b["predicted_consumption"],18)
        self.assertEqual(p.pilot_trajectories,8)
        self.assertIn("reason",plan(s,"pilot_model_selection",10,pilot=p))
        self.assertRaises(ValueError,pilot_fit,[("a",0,x[0])],3,["a"])
        self.assertRaises(ValueError,plan,s,"oracle_variance",10)
        v=[components(np.stack([y[...,1]-y[...,0],y[...,2]-y[...,0],y[...,2]-y[...,1]],-1)) for y in x]
        qm=oracle_plan(s,18,"trajectories",v)
        self.assertLessEqual(qm["predicted_consumption"],18)
        self.assertLessEqual(plan(s,"wide",6.2,"seconds")["predicted_consumption"],6.2)
        out=replay(s,x,b,draws=100)
        self.assertEqual(len(out["regret_samples"]),100)
        self.assertTrue((out["regret_samples"]>=0).all())
if __name__=="__main__":unittest.main()

