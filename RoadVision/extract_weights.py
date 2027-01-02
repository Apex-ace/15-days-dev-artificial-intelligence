"""Optional one-time conversion of the supplied Keras weights (requires h5py)."""
from io import BytesIO
from zipfile import ZipFile
import numpy as np
from src.config import LEGACY,WEIGHTS
from src.cnn_model import SHAPES

def main():
    import h5py
    names={"conv1_w":("conv2d",0),"conv1_b":("conv2d",1),"conv2_w":("conv2d_1",0),"conv2_b":("conv2d_1",1),
           "dense_w":("dense",0),"dense_b":("dense",1),"out_w":("dense_1",0),"out_b":("dense_1",1)}
    with ZipFile(LEGACY) as archive, h5py.File(BytesIO(archive.read("model.weights.h5")),"r") as h:
        weights={k:np.array(h[f"/layers/{layer}/vars/{i}"],dtype=np.float32) for k,(layer,i) in names.items()}
    if any(weights[k].shape!=shape for k,shape in SHAPES.items()):
        raise ValueError("Unsupported legacy CNN architecture.")
    np.savez_compressed(WEIGHTS,**weights)
    print(f"Converted {WEIGHTS}")

if __name__=="__main__":
    main()
