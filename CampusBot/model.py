"""Offline FAQ retrieval using learned word and character TF-IDF representations."""
from dataclasses import dataclass
from difflib import get_close_matches
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import preprocess_text
from config import Config

@dataclass
class RetrievalModel:
    entries: list
    word: object
    char: object
    word_questions: object
    word_keywords: object
    char_questions: object
    char_keywords: object
    config: Config
    vocabulary: tuple
    keyword_index: dict
    category_index: dict
    word_weight: float = .60
    min_score: float = .24
    min_margin: float = .06

    def normalize_query(self, query):
        q = preprocess_text(query)
        vocabulary = set(self.vocabulary)
        corrected = []
        for word in q.split():
            if len(word) >= 5 and word not in vocabulary:
                matches = get_close_matches(word, self.vocabulary, n=2, cutoff=.84)
                if len(matches) == 1:
                    word = matches[0]
            corrected.append(word)
        return " ".join(corrected)

    def ambiguous_subject(self, query):
        q = self.normalize_query(query)
        # A bare category or shared keyword is not a specific question.
        if q in self.category_index and len(self.category_index[q]) > 1:
            return self.category_index[q]
        if len(q.split()) == 1 and len(self.keyword_index.get(q, [])) > 1:
            return self.keyword_index[q]
        return []

    def components(self, query):
        q = self.normalize_query(query)
        w, c = self.word.transform([q]), self.char.transform([q])
        kw = self.config.keyword_weight
        def similarity(vector, questions, keywords):
            a = cosine_similarity(vector, questions).ravel()
            b = cosine_similarity(vector, keywords).ravel()
            # Combine question phrasing and domain information without favouring short generic questions.
            return (1-kw)*a + kw*b
        return similarity(w,self.word_questions,self.word_keywords), similarity(c,self.char_questions,self.char_keywords)

    def rank(self, query):
        w,c = self.components(query)
        values = self.word_weight*w + (1-self.word_weight)*c
        order = np.argsort(-values, kind="stable")
        return [(self.entries[i], float(values[i])) for i in order]

    def predict(self, query):
        cleaned = preprocess_text(query)
        if not cleaned:
            return {"status":"empty", "entry_id":None, "score":0., "margin":0., "suggestions":[]}
        for e in self.entries:
            if cleaned == preprocess_text(e["question"]):
                return {"status":"answered","entry_id":e["id"],"score":1.,"margin":1.,"suggestions":[]}
        ambiguous = self.ambiguous_subject(query)
        if ambiguous:
            ranked = self.rank(query)
            suggestions = [e["question"] for e,s in ranked if e["id"] in ambiguous][:3]
            return {"status":"clarify","entry_id":None,"score":ranked[0][1],"margin":0.,"suggestions":suggestions}
        ranked = self.rank(query)
        first, score = ranked[0]
        margin = score - (ranked[1][1] if len(ranked)>1 else 0)
        accepted = score >= self.min_score and margin >= self.min_margin
        status = "answered" if accepted else ("clarify" if score >= self.min_score else "unknown")
        suggestions = [e["question"] for e,s in ranked[:3] if s >= self.min_score*0.75] if status=="clarify" else []
        return {"status":status,"entry_id":first["id"] if accepted else None,
                "score":score,"margin":margin,"suggestions":suggestions}

def fit(entries, config=Config()):
    questions = [preprocess_text(e["question"]) for e in entries]
    keywords = [preprocess_text(" ".join(e["keywords"])) for e in entries]
    corpus = questions + keywords
    vocabulary = tuple(sorted(set(" ".join(corpus).split())))
    keyword_index, category_index = {}, {}
    for entry in entries:
        for token in set(preprocess_text(" ".join(entry["keywords"])).split()):
            keyword_index.setdefault(token, []).append(entry["id"])
        category_index.setdefault(preprocess_text(entry["category"]), []).append(entry["id"])
    word = TfidfVectorizer(ngram_range=(1,2), stop_words="english", sublinear_tf=True,
                           token_pattern=r"(?u)\b\w+\b").fit(corpus)
    # "hi" is a common English greeting; exact route works even if stopwords remove it.
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5), sublinear_tf=True).fit(corpus)
    return RetrievalModel(entries,word,char,word.transform(questions),word.transform(keywords),
                          char.transform(questions),char.transform(keywords),config,vocabulary,keyword_index,category_index)
