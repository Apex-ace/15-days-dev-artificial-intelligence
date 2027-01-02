"""Evaluate exact fixtures and synthetic keyword queries, not real-world accuracy."""
import argparse,json
from data_loader import load_knowledge_base
from retrieval import retrieve
from chatbot import FALLBACK

def run(entries):
    exact=sum(retrieve(e["question"],entries)[0]==e for e in entries)
    keyword_correct=keyword_answered=0
    for e in entries:
        result,_,_=retrieve(" ".join(e["keywords"]),entries)
        keyword_correct+=result==e;keyword_answered+=result is not None
    unknown=["zxqv nonexistent","blorf quux","zzyzx"]
    return {"exact_fixture_accuracy":exact/len(entries),"synthetic_keyword_accuracy":keyword_correct/len(entries),
            "synthetic_coverage":keyword_answered/len(entries),"unknown_rejected":sum(retrieve(q,entries)[0] is None for q in unknown),
            "unknown_queries":len(unknown),"note":"Synthetic fixtures are not independent real-world queries."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--query");a=p.parse_args();entries=load_knowledge_base()
    if a.query:
        result,score,reason=retrieve(a.query,entries); print(json.dumps({"answer":result["response"] if result else FALLBACK,"match_score":score,"reason":reason},indent=2))
    else: print(json.dumps(run(entries),indent=2))
