import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import DATA,FEATURES,Config
from src.load_data import load_data,validate_inputs,select_data
from src.preprocessing import split_data
from src.artifacts import load_model,save_model
from src.predict import predict,predict_batch
from src.evaluation import evaluate

class CropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=load_data()
        cls.model,cls.meta=load_model()
        cls.X,cls.y=select_data(cls.data)
        cls.train,cls.test,cls.y_train,cls.y_test=split_data(cls.X,cls.y,cls.model.config)

    def test_schema(self):
        self.assertEqual(self.data.shape,(2200,8))
        self.assertEqual(self.y.nunique(),22)
        self.assertEqual(list(self.X.columns),FEATURES)

    def test_missing(self):
        with self.assertRaises(ValueError):
            validate_inputs(self.X.drop(columns=["N"]))

    def test_bad_values(self):
        for key,value in [("N",-1),("P",np.nan),("K",np.inf),("temperature",-274),("humidity",101),("ph",15),("rainfall",-1)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_inputs(self.X.head(1).assign(**{key:value}))

    def test_split(self):
        self.assertEqual((len(self.train),len(self.test)),(1760,440))
        self.assertFalse(set(self.train.index)&set(self.test.index))
        self.assertTrue((self.y_test.value_counts()==20).all())
        self.assertEqual(self.test.index.tolist(),self.meta["test_indices"])

    def test_model_selection(self):
        expected=max(self.meta["comparison"],key=lambda r:(r["cv_macro_f1"],r["cv_accuracy"]))
        self.assertEqual(expected["name"],self.model.name)

    def test_rank_order(self):
        r=predict_batch(self.model,self.test)
        self.assertTrue((r.score_1>=r.score_2).all())
        self.assertTrue((r.score_2>=r.score_3).all())
        self.assertTrue(r.crop_1.isin(self.y.unique()).all())
        self.assertTrue((r.crop_1!=r.crop_2).all())

    def test_single_batch_parity(self):
        a=predict(self.model,self.test.iloc[0].tolist())
        b=predict_batch(self.model,self.test.head(1)).iloc[0]
        self.assertEqual(a.crop_1,b.crop_1)
        self.assertAlmostEqual(a.score_1,b.score_1)

    def test_named_input(self):
        row=self.test.iloc[0]
        self.assertEqual(predict(self.model,row.to_dict()).crop_1,predict(self.model,row.tolist()).crop_1)

    def test_range_warning(self):
        out=predict(self.model,dict(self.test.iloc[0].to_dict(),N=10000))
        self.assertTrue(out.outside_training_range)
        self.assertTrue(out.review_required)
        self.assertIn("N",out.out_of_range_features)

    def test_evaluation_matches(self):
        r=evaluate(self.model.estimator,self.test,self.y_test)
        self.assertEqual(r,self.meta["test"])
        out=predict_batch(self.model,self.test)
        self.assertAlmostEqual((out.crop_1==self.y_test).mean(),r["accuracy"])

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"copy.joblib"
            save_model(self.model,self.meta,p)
            other,_=load_model(p)
            np.testing.assert_allclose(predict_batch(other,self.test.head()).score_1,
                                       predict_batch(self.model,self.test.head()).score_1)

    def test_stale_data(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"changed.csv"
            p.write_bytes(DATA.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                load_model(data=p)

    def test_wrong_length(self):
        with self.assertRaises(ValueError):
            predict(self.model,[1,2])

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            Config(test_size=.95)
