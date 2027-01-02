import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.data_loader import load, NAMES

class CacheTest(unittest.TestCase):
    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"cache.npz"
            y=np.tile(np.arange(len(NAMES)),3)
            split=np.repeat(np.arange(3),len(NAMES))
            x=np.zeros((len(y),32,32,3),dtype=np.uint8)
            np.savez(p,x=x,y=y,split=split)
            self.assertEqual(load(p)[0].shape,x.shape)
            np.savez(p,x=x.astype(float),y=y,split=split)
            with self.assertRaises(ValueError):
                load(p)
if __name__ == "__main__":
    unittest.main()
