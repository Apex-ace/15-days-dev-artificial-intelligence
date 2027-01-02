import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.artifacts import restore,save
from src.cnn_model import load_weights,forward,conv,pool
from src.config import NAMES,CLASS_IDS,FILE
from src.features import SignFeatures,extract
from src.prediction import scores,predict_batch
from src.data_loader import load

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,cls.meta=restore()
        cls.w=load_weights()
        cls.x=np.random.default_rng(42).integers(0,256,(3,32,32,3),dtype=np.uint8)

    def test_conv_reference(self):
        rng=np.random.default_rng(1)
        a=rng.random((2,5,6,3),dtype=np.float32)
        w=rng.random((3,3,3,4),dtype=np.float32);b=rng.random(4,dtype=np.float32)
        actual=conv(a,w,b)
        expected=np.empty_like(actual)
        for i in range(3):
            for j in range(4):
                expected[:,i,j]=np.maximum(0,np.einsum("nijk,ijkf->nf",a[:,i:i+3,j:j+3],w)+b)
        np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)

    def test_pool_reference(self):
        a=np.arange(1*5*5*2).reshape(1,5,5,2)
        actual=pool(a)
        expected=np.stack([a[:,:2,:2].max(axis=(1,2)),a[:,:2,2:4].max(axis=(1,2)),a[:,2:4,:2].max(axis=(1,2)),a[:,2:4,2:4].max(axis=(1,2))],axis=1).reshape(1,2,2,2)
        np.testing.assert_array_equal(actual,expected)

    def test_output(self):
        h,p=forward(self.x,self.w)
        self.assertEqual(h.shape,(3,64))
        self.assertEqual(p.shape,(3,12))
        np.testing.assert_allclose(p.sum(1),1,atol=1e-8)

    def test_features(self):
        self.assertEqual(SignFeatures().transform(self.x).shape,(3,516))
        self.assertTrue(np.isfinite(SignFeatures().transform(self.x)).all())

    def test_batch_parity(self):
        a=scores(self.model,self.x)
        b=scores(self.model,self.x[0])
        np.testing.assert_allclose(a[0],b[0],rtol=1e-5,atol=1e-6)
        np.testing.assert_allclose(a.sum(1),1,atol=1e-8)

    def test_top_predictions(self):
        p=scores(self.model,self.x)
        result=predict_batch(self.model,self.x)
        for i,r in enumerate(result):
            self.assertEqual(r["predicted_class_id"],int(CLASS_IDS[p[i].argmax()]))
            self.assertEqual(r["predicted_label"],NAMES[p[i].argmax()])
            self.assertEqual(len(r["top_predictions"]),3)

    def test_blank_review(self):
        red=np.zeros((32,32,3),np.uint8);red[:,:,0]=255
        self.assertTrue(predict_batch(self.model,red)[0]["review_required"])

    def test_artifact_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"copy.joblib"
            save(self.model,self.meta,p)
            other,_=restore(p)
            np.testing.assert_allclose(scores(other,self.x),scores(self.model,self.x),atol=1e-8)

    def test_selection(self):
        best=max(self.meta["comparison"],key=lambda r:(r["validation_macro_f1"],r["validation_accuracy"]))
        self.assertEqual(best["model"],self.model.name)
        self.assertEqual(best["learned_head_weight"],self.model.mixture)

    @unittest.skipUnless(FILE.exists(),"Official cache not distributed")
    def test_cache_and_sample(self):
        x,y,s,g,i=load()
        self.assertEqual([int((s==k).sum()) for k in range(3)],[13740,3390,5610])
        self.assertEqual(len(predict_batch(self.model,x[s==2][:5])),5)
