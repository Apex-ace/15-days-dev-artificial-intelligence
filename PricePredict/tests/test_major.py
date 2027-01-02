import unittest
from src.valuation import train,scenarios
from src.full_model import ALL_FEATURES
from src.load_data import load_data
class MajorTest(unittest.TestCase):
    def test_interval_and_scenario(self):
        m,r=train()
        base=load_data()[ALL_FEATURES].iloc[0].to_dict()
        result=scenarios(m,r,base,[{"parking":2},{"unknown":1}])
        lo,hi=result["base"]["interval"]
        self.assertLessEqual(lo,result["base"]["estimate"]);self.assertGreaterEqual(hi,result["base"]["estimate"])
        self.assertAlmostEqual(result["scenarios"][0]["difference"],result["scenarios"][0]["estimate"]-result["base"]["estimate"])
        self.assertEqual(result["scenarios"][1]["status"],"invalid")
