import unittest,tempfile
from pathlib import Path
from src.load_data import load_data,select_data,DATA,FEATURES
from src.train import split_data,make_model
from src.splitting import groups_for,folds
from src.artifact import save_artifact,load_artifact
from src.infer import infer

class SeniorTest(unittest.TestCase):
    def test_groups_and_artifact(self):
        X,y=select_data(load_data()); a,b,c,d=split_data(X,y)
        self.assertFalse(set(groups_for(a))&set(groups_for(b)))
        model=make_model().fit(a,c)
        with tempfile.TemporaryDirectory() as tmp:
            save_artifact(model,{"seed":42},tmp,DATA,FEATURES)
            loaded,meta=load_artifact(tmp)
            self.assertEqual(meta["features"],FEATURES)
            self.assertEqual(loaded.predict(b.iloc[:1])[0],model.predict(b.iloc[:1])[0])
            self.assertTrue(infer(tmp,b.iloc[0].to_dict()))
            with self.assertRaises(ValueError): infer(tmp,{"unknown":1})
