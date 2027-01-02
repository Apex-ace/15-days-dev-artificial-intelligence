import unittest
from src.data_loader import load
from src.splitting import query_split
from src.experiment import run
class SeniorTest(unittest.TestCase):
    def test_separate_queries(self):
        f,p=load(); pool,c,t,cp,tp=query_split(f,p)
        self.assertFalse(set(c.index)&set(t.index))
        self.assertFalse(set(pool.index)&(set(c.index)|set(t.index)))
        self.assertFalse((set(c.duplicate_group)-{""})&(set(t.duplicate_group)-{""}))
        r=run(); self.assertGreaterEqual(r["threshold"],0)
        self.assertEqual(sum(map(sum,r["held_out"]["confusion_matrix"])),len(tp))
