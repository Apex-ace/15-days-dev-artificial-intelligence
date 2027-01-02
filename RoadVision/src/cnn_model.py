"""Frozen original Keras CNN executed directly with NumPy."""
from dataclasses import dataclass
import numpy as np
from .config import WEIGHTS,NAMES
from .preprocessing import normalize

SHAPES={"conv1_w":(3,3,3,16),"conv1_b":(16,),
        "conv2_w":(3,3,16,32),"conv2_b":(32,),
        "dense_w":(1152,64),"dense_b":(64,),"out_w":(64,12),"out_b":(12,)}

def load_weights(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as z:
        w={k:z[k] for k in SHAPES}
    if any(w[k].shape!=shape or not np.isfinite(w[k]).all() for k,shape in SHAPES.items()):
        raise ValueError("Original CNN weights do not match the known architecture.")
    return w

def conv(x,w,b):
    kh,kw,channels,filters=w.shape
    windows=np.lib.stride_tricks.sliding_window_view(x,(kh,kw),axis=(1,2))
    windows=windows.transpose(0,1,2,4,5,3)
    return np.maximum(0,windows.reshape(-1,kh*kw*channels)@w.reshape(-1,filters)+b).reshape(x.shape[0],x.shape[1]-kh+1,x.shape[2]-kw+1,filters)

def pool(x):
    n,h,w,c=x.shape
    h,w=h//2,w//2
    return x[:,:h*2,:w*2,:].reshape(n,h,2,w,2,c).max(axis=(2,4))

def softmax(z):
    z=np.asarray(z,dtype=np.float64)
    v=np.exp(z-z.max(axis=1,keepdims=True))
    return v/v.sum(axis=1,keepdims=True)

def forward(images,weights):
    x=normalize(images)
    if x.ndim==3:
        x=x[None]
    a=pool(conv(x,weights["conv1_w"],weights["conv1_b"]))
    b=pool(conv(a,weights["conv2_w"],weights["conv2_b"]))
    hidden=np.maximum(0,b.reshape(len(x),-1)@weights["dense_w"]+weights["dense_b"])
    logits=hidden@weights["out_w"]+weights["out_b"]
    return hidden,softmax(logits)
