"""Minimal Streamlit client sharing the exact persisted model."""
import streamlit as st
import pandas as pd
from src.config import FILE,MODEL,NAMES
from src.artifacts import restore
from src.preprocessing import read,resize
from src.prediction import predict_batch
from src.data_loader import load

st.set_page_config(page_title="RoadVision",layout="wide")
st.title("RoadVision — Traffic sign classification")
st.caption("Educational use only. Cropped signs only; never use for driving decisions.")

@st.cache_resource
def get_model(stamp):
    return restore()

@st.cache_data
def get_data(stamp):
    return load()

try:
    model,meta=get_model(MODEL.stat().st_mtime_ns)
except (ValueError,OSError) as exc:
    st.error(f"Model unavailable: {exc}. Run python train.py.")
    st.stop()

page=st.sidebar.radio("Page",["Recognize sign","Dataset","Evaluation"])
st.sidebar.caption(model.name)
if page=="Recognize sign":
    upload=st.file_uploader("Upload one tightly cropped sign",type=["png","jpg","jpeg","ppm","bmp"])
    if upload:
        try:
            image=read(upload)
            st.image(image,width=240)
            result=predict_batch(model,resize(image))[0]
            st.subheader(result["predicted_label"])
            st.dataframe(pd.DataFrame(result["top_predictions"]),use_container_width=True)
            if result["review_required"]:
                st.warning("Low score, small margin, or low image contrast. Review required.")
            st.caption("Scores are not calibrated confidence; unfamiliar signs may still receive high scores.")
        except (ValueError,OSError) as exc:
            st.error(str(exc))
elif page=="Dataset":
    if not FILE.exists():
        st.info("Run python prepare_data.py to obtain official benchmark images.")
    else:
        x,y,s,*_=get_data(FILE.stat().st_mtime_ns)
        counts=pd.crosstab(pd.Series(y).map(dict(enumerate(NAMES))),s)
        st.dataframe(counts.rename(columns={0:"Train",1:"Validation",2:"Test"}))
        label=st.selectbox("Class",NAMES)
        ids=((y==NAMES.index(label))&(s==0)).nonzero()[0]
        i=st.slider("Training example",0,len(ids)-1,0)
        st.image(x[ids[i]],width=180)
else:
    st.subheader("Validation model comparison")
    st.dataframe(pd.DataFrame(meta["comparison"]))
    st.subheader("Test performance")
    st.dataframe(pd.DataFrame({k:{a:b for a,b in meta[k].items() if isinstance(b,(int,float))} for k in ["test","original_cnn_test"]}).T)
    st.dataframe(pd.DataFrame(meta["test"]["confusion_matrix"],index=NAMES,columns=NAMES))
