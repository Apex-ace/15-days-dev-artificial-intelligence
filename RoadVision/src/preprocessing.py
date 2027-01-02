"""Uniform RGB decoding, area-like resize and scaling."""
from PIL import Image,ImageOps
import numpy as np
from .config import IMAGE_SIZE

def read(source):
    with Image.open(source) as im:
        if im.width*im.height>16_000_000:
            raise ValueError("Choose a cropped image below 16 megapixels.")
        return ImageOps.exif_transpose(im).convert("RGB")

def _area_weights(old,new):
    left=np.arange(new)*old/new
    right=(np.arange(new)+1)*old/new
    idx=np.arange(old)
    return (np.maximum(0,np.minimum(right[:,None],idx+1)-np.maximum(left[:,None],idx))/(old/new)).astype(np.float32)

def resize(im):
    # Match the original cache when OpenCV is installed; portable area fallback.
    try:
        import cv2
        return cv2.resize(np.asarray(im.convert("RGB")),(IMAGE_SIZE,IMAGE_SIZE),interpolation=cv2.INTER_AREA)
    except ImportError:
        pass
    # Separable pixel-area average; avoids requiring OpenCV for inference.
    a=np.asarray(im.convert("RGB"),dtype=np.float32)
    wy=_area_weights(a.shape[0],IMAGE_SIZE)
    wx=_area_weights(a.shape[1],IMAGE_SIZE)
    image=np.einsum("ij,jkc,lk->ilc",wy,a,wx,optimize=True)
    return np.clip(np.floor(image+.5),0,255).astype(np.uint8)

def normalize(x):
    x=np.asarray(x)
    if x.ndim not in (3,4) or x.shape[-3:]!=(IMAGE_SIZE,IMAGE_SIZE,3) or x.dtype!=np.uint8:
        raise ValueError("Expected uint8 RGB image(s) of 32×32.")
    return x.astype(np.float32)/255
