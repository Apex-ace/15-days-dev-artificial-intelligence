import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import DATA,FEATURES,DERIVED,Config
from src.load_data import load_data,validate_inputs,select_data
from src.preprocessing import split_data,engineer
from src.artifacts import load_model,save_model
from src.predict import predict,predict_batch
from src.evaluation import evaluate

class FlowerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=load_data()
        cls.model,cls.meta=load_model()
        cls.X,cls.y=select_data(cls.data)
        cls.train,cls.test,cls.y_train,cls.y_test=split_data(cls.X,cls.y,cls.model.config)

    def test_schema(self):
        self.assertEqual(self.data.shape,(149,5))
        self.assertEqual(self.y.nunique(),3)
        self.assertEqual(list(self.X.columns),FEATURES)

    def test_missing(self):
        with self.assertRaises(ValueError):
            validate_inputs(self.X.drop(columns=["sepal_length"]))

    def test_bad_values(self):
        for key,value in [("sepal_length",-1),("sepal_width",np.nan),("petal_length",np.inf),("petal_width",0)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_inputs(self.X.head(1).assign(**{key:value}))

    def test_split(self):
        self.assertEqual((len(self.train),len(self.test)),(119,30))
        self.assertFalse(set(self.train.index)&set(self.test.index))
        self.assertTrue((self.y_test.value_counts()==10).all())
        self.assertEqual(self.test.index.tolist(),self.meta["test_indices"])

    def test_model_selection(self):
        expected=max(self.meta["comparison"],key=lambda r:(r["cv_macro_f1"],r["cv_accuracy"]))
        self.assertEqual(expected["name"],self.model.name)

    def test_rank_order(self):
        r=predict_batch(self.model,self.test)
        self.assertTrue((r.score_1>=r.score_2).all())
        self.assertTrue((r.score_2>=r.score_3).all())
        self.assertTrue(r.species_1.isin(self.y.unique()).all())
        self.assertTrue((r.species_1!=r.species_2).all())

    def test_single_batch_parity(self):
        a=predict(self.model,self.test.iloc[0].tolist())
        b=predict_batch(self.model,self.test.head(1)).iloc[0]
        self.assertEqual(a.species_1,b.species_1)
        self.assertAlmostEqual(a.score_1,b.score_1)

    def test_named_input(self):
        row=self.test.iloc[0]
        self.assertEqual(predict(self.model,row.to_dict()).species_1,predict(self.model,row.tolist()).species_1)

    def test_range_warning(self):
        out=predict(self.model,dict(self.test.iloc[0].to_dict(),sepal_length=10000))
        self.assertTrue(out.outside_training_range)
        self.assertTrue(out.review_required)
        self.assertIn("sepal_length",out.out_of_range_features)

    def test_evaluation_matches(self):
        r=evaluate(self.model.estimator,self.test,self.y_test)
        self.assertEqual(r,self.meta["test"])
        out=predict_batch(self.model,self.test)
        self.assertAlmostEqual((out.species_1==self.y_test).mean(),r["accuracy"])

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

    def test_duplicate_leakage(self):
        raw=pd.read_csv(DATA)
        self.assertEqual(len(raw),150)
        self.assertEqual(len(self.data),149)
        self.assertEqual(self.meta["duplicate_rows_removed"],1)
        self.assertFalse(set(map(tuple,self.train.to_numpy())) & set(map(tuple,self.test.to_numpy())))

    def test_derived_features(self):
        x=engineer(pd.DataFrame([[5.0,2.5,1.5,.3]],columns=FEATURES))
        self.assertAlmostEqual(x[DERIVED[0]].iloc[0],12.5)
        self.assertAlmostEqual(x[DERIVED[1]].iloc[0],.45)
        self.assertAlmostEqual(x[DERIVED[2]].iloc[0],2)
        self.assertAlmostEqual(x[DERIVED[3]].iloc[0],5)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            Config(test_size=.95)
