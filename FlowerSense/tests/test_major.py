import unittest,numpy as np
from src.conformal import cutoff,prediction_sets,train,predict
from src.load_data import load_data,select_data
class MajorTest(unittest.TestCase):
    def test_calibration_and_review(self):
        self.assertEqual(cutoff([.1,.2,.3],.1),1.0)
        self.assertEqual(prediction_sets([[.6,.4]],["A","B"],.5),[["A"]])
        model,report=train()
        x,_=select_data(load_data())
        out=predict(model,report,[x.iloc[0].to_dict(),{"bad":1}])
        self.assertIn(out[0]["status"],["candidate","review"])
        self.assertEqual(out[1]["status"],"invalid")
