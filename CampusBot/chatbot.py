"""Simple whole-word rules for college enquiries."""
import re
import math
from collections import Counter

FALLBACK = ("I couldn't match that question. Try a different wording "
            "or type menu and choose 2 to see the categories.")


def preprocess_text(text):
    """Replace punctuation with spaces so adjacent words stay separate."""
    return " ".join(tokenize_input(text))


def tokenize_input(text):
    return re.findall(r"[^\W_]+", text.lower())


def match_keywords(tokens, keywords):
    """Count distinct shared words. Repeating a word adds no extra votes."""
    return len(set(tokens).intersection(word.lower() for word in keywords))


def find_best_match(question, entries):
    """Prefer an exact question, then the largest keyword overlap."""
    cleaned = preprocess_text(question)
    tokens = cleaned.split()
    best = None
    highest = 0
    tied = False
    frequencies = Counter(word.lower() for entry in entries for word in set(entry["keywords"]))
    weights = {word: 1 + math.log((1 + len(entries)) / (1 + count)) for word, count in frequencies.items()}
    for entry in entries:
        if cleaned == preprocess_text(entry["question"]):
            return entry
        shared = set(tokens).intersection(word.lower() for word in entry["keywords"])
        score = sum(weights[word] for word in sorted(shared))
        # Ambiguous keyword rankings fall back rather than choosing arbitrarily.
        if score > highest:
            highest = score
            best = entry
            tied = False
        elif score > 0 and math.isclose(score, highest, rel_tol=1e-12):
            tied = True
    return None if tied else best


def get_response(question, entries):
    if not preprocess_text(question):
        return "Please enter a question or type menu to return."
    entry = find_best_match(question, entries)
    return entry["response"] if entry else FALLBACK


def categories(entries):
    """Keep each category once in file order."""
    return list(dict.fromkeys(entry["category"] for entry in entries))


def sample_questions(entries):
    """Show one example from each of ten different categories."""
    examples = {}
    for entry in entries:
        examples.setdefault(entry["category"], entry["question"])
        if len(examples) == 10:
            break
    return list(examples.values())
