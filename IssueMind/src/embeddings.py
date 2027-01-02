"""Offline learned text encoders and symmetric pair feature extraction."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from .preprocessing import clean,texts
FEATURE_NAMES=["word_all","char_all","word_title","char_title","word_body","char_body",
               "word_title_body","char_title_body","token_jaccard","token_containment",
               "title_jaccard","body_jaccard","length_ratio","exact_title","exact_body"]
@dataclass
class Encoder:
    word:object
    char:object

def fit_encoder(frame):
    corpus=texts(frame)+[clean(x) for x in frame.title]+[clean(x) for x in frame.description]
    word=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,token_pattern=r"(?u)\b\w+\b").fit(corpus)
    char=TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5),sublinear_tf=True,min_df=2).fit(corpus)
    return Encoder(word,char)

def _cos(a,b):
    return np.asarray(a.multiply(b).sum(axis=1)).ravel()

def _overlap(a,b,containment=False):
    aa,bb=set(a.split()),set(b.split())
    denom=min(len(aa),len(bb)) if containment else len(aa|bb)
    return len(aa&bb)/denom if denom else 0.

def pair_features(encoder,left,right):
    if len(left)!=len(right):
        raise ValueError("Pair rows must have equal length.")
    cols=[]
    lt=[clean(x) for x in left.title]; rt=[clean(x) for x in right.title]
    lb=[clean(x) for x in left.description]; rb=[clean(x) for x in right.description]
    la=[clean(a,b) for a,b in zip(lt,lb)]; ra=[clean(a,b) for a,b in zip(rt,rb)]
    for a,b in [(la,ra),(lt,rt),(lb,rb)]:
        for v in (encoder.word,encoder.char):
            cols.append(_cos(v.transform(a),v.transform(b)))
    # Cross title/body similarity: average of both directions.
    for v in (encoder.word,encoder.char):
        cols.append((_cos(v.transform(lt),v.transform(rb))+_cos(v.transform(rt),v.transform(lb)))/2)
    for a,b,cont in [(la,ra,False),(la,ra,True),(lt,rt,False),(lb,rb,False)]:
        cols.append(np.array([_overlap(x,y,cont) for x,y in zip(a,b)]))
    cols.extend([np.array([min(len(a.split()),len(b.split()))/max(len(a.split()),len(b.split()),1) for a,b in zip(la,ra)]),
                 np.array([bool(a) and a==b for a,b in zip(lt,rt)],dtype=float),
                 np.array([bool(a) and a==b for a,b in zip(lb,rb)],dtype=float)])
    return pd.DataFrame(np.column_stack(cols),columns=FEATURE_NAMES)
