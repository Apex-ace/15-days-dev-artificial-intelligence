"""Held-out paraphrase and unknown-query evaluation."""
import numpy as np

def metrics(expected, predicted):
    correct = sum(e==p and e is not None for e,p in zip(expected,predicted))
    wrong = sum(p is not None and p!=e for e,p in zip(expected,predicted))
    known = sum(e is not None for e in expected)
    unknown = len(expected)-known
    rejected_unknown = sum(e is None and p is None for e,p in zip(expected,predicted))
    answered = sum(p is not None for p in predicted)
    return {"queries":len(expected),"known":known,"unknown":unknown,"correct_answers":correct,
            "wrong_answers":wrong,"rejected_unknown":rejected_unknown,
            "known_accuracy":correct/known if known else None,
            "answer_precision":correct/answered if answered else None,
            "unknown_rejection_rate":rejected_unknown/unknown if unknown else None,
            "overall_accuracy":(correct+rejected_unknown)/len(expected)}

def evaluate(model, rows):
    results = [{"query":r["query"], "expected_id":r["expected_id"], **model.predict(r["query"])} for r in rows]
    return metrics([r["expected_id"] for r in results],[r["entry_id"] for r in results]), results

def tune(model, rows):
    """Select mixture, score threshold and margin using validation queries only."""
    expected = [r["expected_id"] for r in rows]
    cache = [model.components(r["query"]) for r in rows]
    ids = [e["id"] for e in model.entries]
    best = None
    ambiguous = [bool(model.ambiguous_subject(r["query"])) for r in rows]
    for weight in model.config.word_weight_grid:
        pairs = []
        for w,c in cache:
            scores = weight*w + (1-weight)*c
            top = np.argsort(-scores, kind="stable")[:2]
            pairs.append((ids[top[0]],float(scores[top[0]]),float(scores[top[0]]-scores[top[1]])))
        for threshold in model.config.min_score_grid:
            for margin in model.config.margin_grid:
                predicted = [i if not amb and s>=threshold and gap>=margin else None for (i,s,gap),amb in zip(pairs,ambiguous)]
                m = metrics(expected,predicted)
                utility = m["correct_answers"] + m["rejected_unknown"] - model.config.wrong_cost*m["wrong_answers"]
                key = (utility,m["correct_answers"],-m["wrong_answers"],threshold,margin)
                if best is None or key > best[0]:
                    best = (key,weight,threshold,margin,m)
    _, model.word_weight, model.min_score, model.min_margin, m = best
    return m
