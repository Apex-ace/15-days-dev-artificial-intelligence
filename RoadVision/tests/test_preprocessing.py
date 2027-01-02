import unittest
from io import BytesIO
from PIL import Image
import numpy as np
from src.preprocessing import read,resize,normalize
from src.data_loader import encode,validate
from src.config import LABELS,NAMES

class PreprocessTests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(LABELS["14"],"Stop")
        self.assertEqual([encode(k) for k in LABELS],list(range(len(NAMES))))
        with self.assertRaises(ValueError):
            encode(99)
    def test_resize(self):
        im=Image.new("RGB",(5,10),(180,20,40))
        image=resize(im)
        self.assertEqual(image.shape,(32,32,3))
        np.testing.assert_array_equal(image[0,0],[180,20,40])
    def test_scale(self):
        self.assertEqual(normalize(np.full((32,32,3),255,dtype=np.uint8)).min(),1.)
    def test_gray(self):
        buf=BytesIO();Image.new("L",(10,10)).save(buf,format="PNG");buf.seek(0)
        self.assertEqual(read(buf).mode,"RGB")
    def test_invalid(self):
        with self.assertRaises(OSError):
            read(BytesIO(b"bad"))
    def test_shape(self):
        with self.assertRaises(ValueError):
            normalize(np.zeros((4,4)))
    def test_dtype(self):
        with self.assertRaises(ValueError):
            normalize(np.zeros((32,32,3),dtype=float))
    def test_group_leakage(self):
        n=len(NAMES)
        x=np.zeros((n*3,32,32,3),np.uint8)
        y=np.tile(np.arange(n),3);s=np.repeat(np.arange(3),n)
        g=np.array([str(i) for i in range(n*3)])
        ids=g.copy()
        validate(x,y,s,g,ids)
        g[-1]=g[0]
        with self.assertRaises(ValueError):
            validate(x,y,s,g,ids)
