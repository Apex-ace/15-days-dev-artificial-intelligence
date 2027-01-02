import unittest
import numpy as np
import pandas as pd
from src.config import Config, INPUTS, FLAGS, FEATURES, DERIVED, MODEL_INPUTS
from src.data_loader import load, validate_inputs
from src.preprocessing import features, split

class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load()

    def test_dataset(self):
        self.assertEqual(self.df.shape, (10000,14))
        self.assertEqual(int(self.df["Machine failure"].sum()),339)

    def test_schema(self):
        with self.assertRaises(ValueError):
            validate_inputs(pd.DataFrame({"bad":[1]}))

    def test_bad_values(self):
        for col, value in [(FEATURES[0],0),(FEATURES[1],np.nan),(FEATURES[2],-1),
                           (FEATURES[3],np.inf),(FEATURES[4],-1),("Type","X")]:
            x = self.df[INPUTS].head(1).copy()
            x[col] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                validate_inputs(x)

    def test_power_and_wear(self):
        x = features(self.df.head(1)).iloc[0]
        self.assertAlmostEqual(x[DERIVED[0]],x[FEATURES[1]]-x[FEATURES[0]])
        self.assertAlmostEqual(x[DERIVED[1]],x[FEATURES[2]]*2*np.pi/60*x[FEATURES[3]])
        self.assertAlmostEqual(x[DERIVED[2]],x[FEATURES[3]]*x[FEATURES[4]])

    def test_no_label_leakage(self):
        self.assertEqual(list(features(self.df).columns), MODEL_INPUTS)
        self.assertFalse(set(FLAGS+["UDI","Product ID"]) & set(MODEL_INPUTS))

    def test_chronological_split(self):
        a,b,c = split(self.df)
        self.assertEqual([len(a),len(b),len(c)],[6000,2000,2000])
        self.assertLess(a.UDI.max(),b.UDI.min())
        self.assertLess(b.UDI.max(),c.UDI.min())

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            Config(train_fraction=.9,validation_fraction=.2)
