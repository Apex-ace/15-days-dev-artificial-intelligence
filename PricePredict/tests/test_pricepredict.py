import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import DATA,MANIFEST,FEATURES,NUMERIC,BINARY,Config,TARGET
from src.load_data import load_data,validate_inputs,select_data
from src.preprocessing import split,feature_groups,engineer
from src.evaluation import evaluate,calibrate,bands,positive_prediction
from src.predict import predict,predict_batch
from src.artifacts import load_model,save_model

class PriceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=load_data()
        cls.model,cls.meta=load_model()
        cls.parts=split(cls.df,cls.model.config,MANIFEST)
        cls.x,cls.y=select_data(cls.parts["test"])
    def test_schema(self):
        self.assertEqual(self.df.shape,(545,13))
        self.assertEqual(list(self.x),FEATURES)
        self.assertNotIn(TARGET,self.x)
    def test_bad_values(self):
        for field,value in [("area",0),("bedrooms",1.5),("bathrooms",np.nan),("stories",0),("parking",-1),("airconditioning","maybe"),("furnishingstatus","unknown")]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_inputs(self.x.head(1).assign(**{field:value}))
    def test_missing(self):
        with self.assertRaises(ValueError):
            validate_inputs(self.x.drop(columns=["mainroad"]))
    def test_split(self):
        self.assertEqual([len(f) for f in self.parts.values()],[325,112,108])
        groups=[set(feature_groups(f)) for f in self.parts.values()]
        for i in range(3):
            for j in range(i):
                self.assertFalse(groups[i]&groups[j])
        self.assertEqual(self.parts["test"].index.tolist(),self.meta["partitions"]["test"]["indices"])
    def test_manifest_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"m.csv"
            m=pd.read_csv(MANIFEST);m.loc[0,"price"]=1;m.to_csv(p,index=False)
            with self.assertRaises(ValueError):
                split(self.df,self.model.config,p)
    def test_features(self):
        row=self.x.head(1)
        e=engineer(row).iloc[0]
        self.assertAlmostEqual(e.area_per_bedroom,e.area/e.bedrooms)
        self.assertAlmostEqual(e.bathrooms_per_bedroom,e.bathrooms/e.bedrooms)
        self.assertEqual(e.amenity_count,sum(e[b]=="yes" for b in BINARY))
    def test_selection(self):
        candidates=[r for r in self.meta["comparison"] if "baseline" not in r["model"].lower()]
        self.assertEqual(min(candidates,key=lambda r:r["cv_mae"])["model"],self.model.name)
    def test_calibration(self):
        x,y=select_data(self.parts["calibration"])
        r,n=calibrate(y,positive_prediction(self.model.estimator,x),feature_groups(x),self.model.config.coverage)
        self.assertAlmostEqual(r,self.model.interval_radius)
        self.assertEqual(n,self.meta["calibration_groups"])
    def test_eval(self):
        pred=predict_batch(self.model,self.x)
        m=evaluate(self.y,pred.estimated_price.to_numpy(),self.model.interval_radius,self.model.band_cutoffs)
        self.assertEqual(m,self.meta["test"])
    def test_consistent_outputs(self):
        r=predict_batch(self.model,self.x)
        self.assertTrue((r.interval_lower<=r.estimated_price).all())
        self.assertTrue((r.interval_upper>=r.estimated_price).all())
        self.assertTrue((r.price_band==bands(r.estimated_price,self.model.band_cutoffs)).all())
    def test_single_batch_parity(self):
        row=self.x.iloc[0]
        a=predict(self.model,row.to_dict())
        b=predict_batch(self.model,self.x.head(1)).iloc[0]
        self.assertAlmostEqual(a.estimated_price,b.estimated_price)
        self.assertEqual(a.price_band,b.price_band)
    def test_all_fields_influence(self):
        row=self.x.head(1).copy()
        a=predict_batch(self.model,row).estimated_price.iloc[0]
        row["airconditioning"]="no" if row.airconditioning.iloc[0]=="yes" else "yes"
        b=predict_batch(self.model,row).estimated_price.iloc[0]
        self.assertNotEqual(a,b)
    def test_range(self):
        row=self.x.iloc[0].to_dict();row["area"]=20000
        result=predict(self.model,row)
        self.assertTrue(result.outside_training_range)
        self.assertIn("area",result.out_of_range_features)
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"m.joblib"
            save_model(self.model,self.meta,p)
            m,_=load_model(p)
            np.testing.assert_allclose(predict_batch(m,self.x.head()).estimated_price,predict_batch(self.model,self.x.head()).estimated_price)
    def test_stale(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"data.csv";p.write_bytes(DATA.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                load_model(data=p)
    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            Config(coverage=1)
