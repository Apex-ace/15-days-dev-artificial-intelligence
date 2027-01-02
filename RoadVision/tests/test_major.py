import unittest,numpy as np
from src.selective import fit_policy,policy_predict,evaluate_policy
class MajorTest(unittest.TestCase):
    def test_calibration_acceptance_and_abstention(self):
        p=np.array([[.99,.01],[.01,.99],[.55,.45],[.45,.55]])
        y=np.array([0,1,1,0])
        r=fit_policy(p,y,max_error=0,min_accepted=2)
        z,a=policy_predict(p,r)
        self.assertEqual(int(a.sum()),2)
        self.assertAlmostEqual(evaluate_policy(p,y,r)["accepted_accuracy"],1)
        self.assertFalse(policy_predict(p,fit_policy(p,y,max_error=0,min_accepted=4))[1].any())
