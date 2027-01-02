import unittest,numpy as np
from src.audit import audit_cache
class SeniorTest(unittest.TestCase):
    def test_duplicates_across_splits(self):
        x=np.zeros((3,32,32,3),dtype=np.uint8);x[2]=1
        a=audit_cache(x,np.array([1,1,2]),np.array([0,1,2]))
        self.assertEqual(a["cross_split_duplicate_images"],1)
        self.assertEqual(a["conflicting_label_images"],0)
