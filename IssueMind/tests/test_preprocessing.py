import tempfile
import unittest
from pathlib import Path
import pandas as pd
from src.preprocessing import clean,normalize_query
from src.data_loader import load,split,full_pairs

class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.issues,cls.pairs=load()
    def test_case(self):
        self.assertEqual(clean(" HéLLo, A! "),"héllo a")
    def test_missing(self):
        self.assertEqual(clean(None,float("nan"),"yes"),"yes")
    def test_empty(self):
        with self.assertRaises(ValueError):
            normalize_query("","")
    def test_schema(self):
        with tempfile.TemporaryDirectory() as td:
            for name in ("issues","duplicate_pairs"):
                (Path(td)/(name+".csv")).write_text("x\n1")
            with self.assertRaises(ValueError):
                load(td)
    def test_original_data(self):
        self.assertEqual((len(self.issues),len(self.pairs)),(500,600))
        self.assertFalse(set(self.pairs.issue_a)&set(self.pairs.issue_b))
    def test_repository_split(self):
        parts=split(self.issues,self.pairs)
        repo_sets=[set(f.repository) for f,p in parts.values()]
        self.assertEqual([len(x) for x in repo_sets],[6,2,2])
        for i in range(3):
            for j in range(i):
                self.assertFalse(repo_sets[i]&repo_sets[j])
    def test_full_candidates(self):
        f,p=split(self.issues,self.pairs)["test"]
        full=full_pairs(f,p)
        self.assertEqual(len(full),980)
        self.assertFalse((full.issue_a==full.issue_b).any())
        self.assertEqual(int(full.is_duplicate.sum()),60)
        self.assertTrue((full.groupby("issue_a").size()==49).all())
