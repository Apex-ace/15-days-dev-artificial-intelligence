"""Learn offline plot text representations and content metadata index."""
from dataclasses import dataclass
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from config import Config
from preprocessing import preprocess_text

@dataclass
class MovieModel:
    movies:object
    word:object
    char:object
    word_matrix:object
    char_matrix:object
    word_weight:float
    config:Config
    rating_prior:float
    vote_prior:float

    def plot_scores(self,text):
        q=preprocess_text(text)
        if not q:
            raise ValueError("Enter a nonempty plot description.")
        a=cosine_similarity(self.word.transform([q]),self.word_matrix).ravel()
        b=cosine_similarity(self.char.transform([q]),self.char_matrix).ravel()
        return self.word_weight*a+(1-self.word_weight)*b

def fit(movies,word_weight=.75,config=Config()):
    if not 0<=word_weight<=1:
        raise ValueError("Word weight must be between 0 and 1.")
    movies=movies.reset_index(drop=True).copy()
    word=TfidfVectorizer(ngram_range=(1,2),stop_words="english",sublinear_tf=True)
    char=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=2,sublinear_tf=True)
    wm=word.fit_transform(movies.plot_text)
    cm=char.fit_transform(movies.plot_text)
    prior=float(movies.rating_value.mean()) if movies.rating_value.notna().any() else 5.
    vote=float(movies.vote_value.dropna().median()) if movies.vote_value.notna().any() else 1.
    return MovieModel(movies,word,char,wm,cm,word_weight,config,prior,max(vote,1.))
