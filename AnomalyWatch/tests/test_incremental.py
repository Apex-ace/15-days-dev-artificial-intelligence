import unittest
from src.data_loader import load, FEATURES
from src.preprocessing import split
from src.anomaly_detector import fit
from src.prediction import score, inspect

class IncrementalTest(unittest.TestCase):
    def test_threshold(self):
        train, test = split(load())
        model = fit(train, n_estimators=20)
        baseline = score(model, test)
        strict = score(model, test, threshold=0.1)
        self.assertLessEqual(strict.flag.sum(), baseline.flag.sum())
        values = test.iloc[0][FEATURES].tolist()
        self.assertEqual(inspect(model, values).flag.iloc[0], baseline.flag.iloc[0])
if __name__ == "__main__":
    unittest.main()
