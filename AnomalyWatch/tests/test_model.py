import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import INPUTS, FEATURES, TARGET, OUTPUT_DIR
from src.data_loader import load
from src.preprocessing import split
from src.artifacts import load_model, save, sha256
from src.config import DATA_PATH
from src.prediction import score, inspect
from src.evaluation import evaluate
from src.anomaly_detector import select_threshold

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.meta = load_model()
        cls.df = load()
        _, cls.val, cls.test = split(cls.df, cls.model.config)
        cls.out = score(cls.model, cls.test)

    def test_artifact_identity(self):
        self.assertEqual(self.meta["dataset_sha256"],sha256(DATA_PATH))
        self.assertEqual(self.model.classifier_name,self.meta["classifier"])
        self.assertEqual(self.model.failure_threshold,self.meta["failure_threshold"])

    def test_thresholds(self):
        self.assertTrue((self.out.failure_flag == (self.out.failure_score >= self.model.failure_threshold)).all())
        self.assertTrue((self.out.anomaly_flag == (self.out.anomaly_score > self.model.anomaly_threshold)).all())
        self.assertTrue((self.out.review_flag == (self.out.failure_flag | self.out.anomaly_flag)).all())

    def test_validation_threshold(self):
        val = score(self.model,self.val)
        t,_ = select_threshold(val[TARGET],val.failure_score,self.model.config.beta)
        self.assertAlmostEqual(t,self.model.failure_threshold)
        expected = np.quantile(val.loc[val[TARGET]==0,"anomaly_score"],1-self.model.config.anomaly_normal_alert_rate)
        self.assertAlmostEqual(expected,self.model.anomaly_threshold)

    def test_single_batch_parity(self):
        row = self.test.iloc[10]
        one = inspect(self.model,row[FEATURES].tolist(),row["Type"]).iloc[0]
        batch = self.out.iloc[10]
        for key in ("failure_score","anomaly_score"):
            self.assertAlmostEqual(one[key],batch[key])
        self.assertEqual(one.status,batch.status)

    def test_inference_without_labels(self):
        clean = score(self.model,self.test[INPUTS])
        np.testing.assert_allclose(clean.failure_score,self.out.failure_score)
        np.testing.assert_allclose(clean.anomaly_score,self.out.anomaly_score)

    def test_labels_not_used(self):
        changed = self.test.copy()
        changed[TARGET] = 1-changed[TARGET]
        np.testing.assert_allclose(score(self.model,changed).failure_score,self.out.failure_score)

    def test_artifact_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"model.joblib"
            save(self.model,self.meta,path)
            other,_ = load_model(path)
            np.testing.assert_allclose(score(other,self.test.head()).failure_score,self.out.head().failure_score)

    def test_outputs(self):
        csv = pd.read_csv(OUTPUT_DIR/"test_predictions.csv")
        np.testing.assert_allclose(csv.failure_score,self.out.failure_score)
        np.testing.assert_allclose(csv.anomaly_score,self.out.anomaly_score)
        self.assertEqual(evaluate(self.out,self.model.config.beta),self.meta["test"])
        self.assertEqual(json.loads((OUTPUT_DIR/"metrics.json").read_text()),self.meta)

    def test_range_warning(self):
        row = self.test[INPUTS].head(1).copy()
        row[FEATURES[4]]=1000
        result=score(self.model,row).iloc[0]
        self.assertTrue(result.outside_training_range)
        self.assertIn(FEATURES[4],result.out_of_range_sensors)

    def test_confusion_totals(self):
        m = self.meta["test"]["failure_classifier"]
        self.assertEqual(m["tp"]+m["fn"],int(self.test[TARGET].sum()))
        self.assertEqual(m["tp"]+m["tn"]+m["fp"]+m["fn"],len(self.test))
