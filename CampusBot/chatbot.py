"""Grounded answers from the fitted FAQ retrieval model, no generated claims."""
from preprocessing import preprocess_text, tokenize_input

FALLBACK = "I couldn't confidently match that question. Please ask a specific campus question or type menu."
def get_response(question, model):
    result = model.predict(question)
    if result["status"]=="empty":
        return "Please enter a question."
    if result["status"]=="answered":
        entry = next(e for e in model.entries if e["id"]==result["entry_id"])
        return entry["response"]
    if result["status"]=="clarify" and result["suggestions"]:
        return "Could you clarify? Try one of these questions: " + " | ".join(result["suggestions"])
    return FALLBACK

def categories(entries):
    return list(dict.fromkeys(e["category"] for e in entries))

def sample_questions(entries):
    examples={}
    for e in entries:
        examples.setdefault(e["category"],e["question"])
        if len(examples)==10:
            break
    return list(examples.values())
