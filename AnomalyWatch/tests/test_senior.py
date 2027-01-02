import unittest,tempfile
from src.data_loader import load,FEATURES,FILE
from src.preprocessing import split_three
from src.experiment import run
from src.artifact import save_artifact
from src.infer import infer
class SeniorTest(unittest.TestCase):
    def test_calibration_and_inference(self):
        a,b,c=split_three(load());self.assertLess(a.index.max(),b.index.min());self.assertLess(b.index.max(),c.index.min())
        model,report=run(n_estimators=20)
        self.assertLessEqual(report["calibration_alert_rate"],report["alert_budget"]+1e-9)
        with tempfile.TemporaryDirectory() as tmp:
            save_artifact(model,report,tmp,FILE,FEATURES)
            result=infer(tmp,c.iloc[0][FEATURES].to_dict())
            self.assertEqual(result["alert"],result["score"]>result["threshold"])
