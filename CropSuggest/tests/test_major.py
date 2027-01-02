import unittest
from src.conformal import cutoff,prediction_sets
class MajorTest(unittest.TestCase):
    def test_prediction_set(self):
        self.assertAlmostEqual(cutoff([.1,.2,.3,.4],.25),.4)
        self.assertEqual(prediction_sets([[.46,.46,.08]],["a","b","c"],.6),[["a","b"]])
        with self.assertRaises(ValueError):cutoff([], .1)
