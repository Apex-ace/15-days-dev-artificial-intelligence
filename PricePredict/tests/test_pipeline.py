import unittest
import math
from src.load_data import load_data, select_data, FEATURES
from src.train import split_data, make_model, evaluate
from src.predict import predict

class PipelineTest(unittest.TestCase):
    def test_pipeline(self):
        X, y = select_data(load_data())
        a,b,c,d = split_data(X,y)
        model = make_model()
        model.fit(a,c)
        self.assertTrue(math.isfinite(evaluate(model,b,d)))
        self.assertIsNotNone(predict(model,b.iloc[0].tolist()))
        with self.assertRaises(ValueError):
            predict(model,[float("nan")]*len(FEATURES))

if __name__ == "__main__":
    unittest.main()
