import unittest
from optimize import run
from reschedule import repair,allowed_options,valid
class MajorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c,cls.plan,_=run(size=6,generations=4,restarts=1,iterations=10)
    def test_unchanged(self):
        p,r=repair(self.c,self.plan,{})
        self.assertEqual(r["status"],"OPTIMAL");self.assertEqual(r["changed_sessions"],0)
    def test_room_closure(self):
        k=next(iter(self.plan));old=self.plan[k]
        rules={"room_closures":[{"room":old.room,"slots":[old.slot]}]}
        p,r=repair(self.c,self.plan,rules,time_limit=5)
        self.assertIsNotNone(p);self.assertTrue(valid(self.c,p,allowed_options(self.c,rules)))
        self.assertNotEqual(p[k],old);self.assertGreaterEqual(r["changed_sessions"],1)
    def test_conflicting_pin(self):
        k=next(iter(self.plan));g=self.plan[k]
        rules={"room_closures":[{"room":g.room,"slots":[g.slot]}],"pinned":[{"session_id":k,"room":g.room,"slot":g.slot}]}
        p,r=repair(self.c,self.plan,rules)
        self.assertIsNone(p);self.assertEqual(r["status"],"INFEASIBLE")

    def test_exact_solver_infeasible_pins(self):
        from itertools import combinations
        for a,b in combinations(self.c.events,2):
            common=set(self.c.options[a])&set(self.c.options[b])
            if common:
                g=min(common,key=lambda x:(x.slot,x.room))
                break
        else:self.fail("No shared legal placement in fixture")
        rules={"pinned":[{"session_id":k,"room":g.room,"slot":g.slot} for k in (a,b)]}
        p,r=repair(self.c,self.plan,rules,time_limit=10)
        self.assertIsNone(p);self.assertEqual(r["status"],"INFEASIBLE")
