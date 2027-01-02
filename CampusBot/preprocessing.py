"""Consistent English text normalization for training and inference."""
import re
import unicodedata

# Small domain abbreviation dictionary; no answers or evaluation labels.
ALIASES = {
    "cse": "computer science", "cs": "computer science", "ece": "electronics engineering",
    "ee": "electrical engineering", "mech": "mechanical engineering",
    "hrs": "hours", "id": "identity", "cv": "resume", "wifi": "wireless network",
    "wi fi": "wireless network", "b tech": "btech", "bonafide": "bonafide",
    "bona fide": "bonafide", "instalments": "installments",
    "programmes": "programs", "enrolment": "enrollment",
}

def preprocess_text(text):
    if not isinstance(text, str):
        raise ValueError("Question must be text.")
    text = unicodedata.normalize("NFKC", text).casefold()
    text = " ".join(re.findall(r"[^\W_]+", text))
    for old, new in ALIASES.items():
        text = re.sub(r"\b" + re.escape(old) + r"\b", new, text)
    return " ".join(text.split())

def tokenize_input(text):
    return preprocess_text(text).split()
