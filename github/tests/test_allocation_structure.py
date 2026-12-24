"""Independent exact checks of the structural argument, not empirical data."""
import unittest
from fractions import Fraction
from collections import defaultdict
from itertools import combinations_with_replacement

class WithinStratum(unittest.TestCase):
    def test_balanced_representatives_are_exact_optima(self):
        for k in range(2,8):
            for m in range(1,7):
                objective={}; minimizers=defaultdict(set)
                for r in combinations_with_replacement(range(1,k+1),m):
                    n=sum(r);x=sum(Fraction(1,i) for i in r)
                    if n not in objective or x<objective[n]:
                        objective[n]=x;minimizers[n]={r}
                    elif x==objective[n]:minimizers[n].add(r)
                for n,x in objective.items():
                    q,extra=divmod(n,m)
                    v=tuple([q]*(m-extra)+[q+1]*extra)
                    self.assertEqual(minimizers[n],{v})
                    self.assertEqual(x,sum(Fraction(1,i) for i in v))

if __name__=='__main__':unittest.main()
