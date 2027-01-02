import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.data_loader import load,split,full_pairs
from src.artifacts import load_model,save_model
from src.similarity import search,score_pairs,score_labeled
from src.embeddings import pair_features,FEATURE_NAMES
from src.evaluation import evaluate,choose_threshold
from src.config import DATA

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.issues,cls.pairs=load()
        cls.model,cls.meta=load_model()
        cls.parts=split(cls.issues,cls.pairs,cls.model.config)
    def test_features(self):
        l=self.issues.loc[[1,2]]
        r=self.issues.loc[[2,3]]
        a=pair_features(self.model.encoder,l,r)
        b=pair_features(self.model.encoder,r,l)
        self.assertEqual(list(a),FEATURE_NAMES)
        np.testing.assert_allclose(a,b)
    def test_metadata_not_input(self):
        a=self.issues.loc[[1,4]].copy()
        b=self.issues.loc[[2,7]].copy()
        expected=score_pairs(self.model,a,b)
        a["category"]="changed";a["duplicate_group"]="not used";a["repository"]="fake"
        np.testing.assert_allclose(score_pairs(self.model,a,b),expected)
    def test_threshold(self):
        f,p=self.parts["validation"]
        full=full_pairs(f,p)
        score=score_labeled(self.model,f,full)
        self.assertAlmostEqual(choose_threshold(full.is_duplicate,score,self.model.config.beta),self.model.threshold)
    def test_evaluation(self):
        f,p=self.parts["test"]
        self.assertEqual(evaluate(self.model,f,p,full_pairs(f,p)),self.meta["test"])
    def test_search_parity(self):
        row=self.issues.loc[4]
        out=search(self.model,self.issues,row.title,row.description,row.repository,exclude=4,top_k=5,include_below=True)
        self.assertNotIn(4,out.index)
        self.assertTrue((out.repository==row.repository).all())
        self.assertTrue(out.score.is_monotonic_decreasing)
        left=self.issues.loc[[4]*len(out)]
        expected=score_pairs(self.model,left,self.issues.loc[out.index])
        np.testing.assert_allclose(out.score,expected)
        self.assertTrue((out.duplicate_flag==(out.score>=self.model.threshold)).all())
    def test_search_threshold(self):
        row=self.issues.loc[4]
        out=search(self.model,self.issues,row.title,row.description,row.repository,exclude=4)
        self.assertTrue(out.duplicate_flag.all())
    def test_invalid_repo(self):
        with self.assertRaises(ValueError):
            search(self.model,self.issues,"some bug",repository="not found")
    def test_empty(self):
        with self.assertRaises(ValueError):
            search(self.model,self.issues,"",repository="demo/invoice-editor")
    def test_model_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"m.joblib"
            save_model(self.model,self.meta,p)
            m,_=load_model(p)
            np.testing.assert_allclose(score_pairs(self.model,self.issues.loc[[1]],self.issues.loc[[2]]),
                                       score_pairs(m,self.issues.loc[[1]],self.issues.loc[[2]]))
    def test_stale_source(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            for name in ("issues.csv","duplicate_pairs.csv"):
                (p/name).write_bytes((DATA/name).read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                load_model(data=p)
