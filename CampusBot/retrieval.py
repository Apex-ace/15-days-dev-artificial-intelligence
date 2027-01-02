"""Lexical retrieval with a conservative abstention policy (no fabricated answers)."""
import math,re
from collections import Counter

STOP={"a","an","the","of","in","on","is","are","do","does","can","i","to","for","what","how","where","when","please","my","college"}
def tokens(s):
    return set(re.findall(r"[^\W_]+",s.casefold()))-STOP

def rank(question,entries):
    query=tokens(question)
    if not query: return []
    docs=[tokens(e["question"]) | {word.casefold() for word in e["keywords"] if word.casefold() not in STOP} for e in entries]
    frequency=Counter(t for doc in docs for t in doc)
    idf={t:1+math.log((len(entries)+1)/(frequency[t]+1)) for t in sorted(query)}
    denominator=sum(idf.values())
    ranked=[]
    for e,doc in zip(entries,docs):
        common=query & doc
        if common:
            coverage=sum(idf[t] for t in sorted(common))/denominator
            specificity=len(common)/math.sqrt(len(query)*len(doc))
            ranked.append((0.8*coverage+0.2*specificity,e))
    return sorted(ranked,key=lambda x:(-x[0],x[1]["id"]))

def retrieve(question,entries,min_score=.55,min_margin=.08):
    if not 0<=min_score<=1 or not 0<=min_margin<=1: raise ValueError("Invalid retrieval thresholds")
    normal=lambda s:" ".join(re.findall(r"[^\W_]+",s.casefold()))
    exact=next((e for e in entries if normal(e["question"])==normal(question)),None)
    if exact is not None: return exact,1.0,"exact"
    ranked=rank(question,entries)
    if not ranked: return None,0.0,"no_match"
    score,e=ranked[0]
    margin=score-(ranked[1][0] if len(ranked)>1 else 0)
    if score<min_score or margin<min_margin: return None,score,"ambiguous_or_low_score"
    return e,score,"matched"
