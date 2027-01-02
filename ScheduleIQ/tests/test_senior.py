import unittest
from optimize import run
from src.constraints import assess
from src.export import schedule_frame
class SeniorTest(unittest.TestCase):
    def test_refinement(self):
        c,p,r=run(size=6,generations=4,restarts=1,iterations=40)
        self.assertEqual(r["status"],"FEASIBLE")
        self.assertLessEqual(r["soft_after_refinement"],r["soft_before_refinement"])
        self.assertFalse(assess(c,p)[0])
        self.assertEqual(len(schedule_frame(c,p)),len(c.events))
