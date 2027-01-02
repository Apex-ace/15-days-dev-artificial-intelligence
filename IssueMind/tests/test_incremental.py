import unittest
from src.data_loader import load
from src.similarity import search
from src.evaluation import evaluate
class IncrementalTest(unittest.TestCase):
    def test_rank_and_eval(self):
        frame, pairs = load()
        row = frame.iloc[0]
        self.assertEqual(search(frame, row.title + " " + row.description, top_k=1).index[0], frame.index[0])
        metrics, cm, scores = evaluate(frame,pairs,top_k=3)
        self.assertIn("Recall@3",metrics)
        self.assertEqual(cm.sum(),len(pairs))
if __name__ == "__main__":
    unittest.main()
