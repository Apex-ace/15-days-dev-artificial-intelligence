import unittest
from chatbot import get_response, FALLBACK
from data_loader import load_knowledge_base

class MatchingTest(unittest.TestCase):
    def test_exact(self):
        entries = load_knowledge_base()
        for row in entries:
            self.assertEqual(get_response(row["question"], entries), row["response"])
    def test_unknown(self):
        self.assertEqual(get_response("zzzzqxx", load_knowledge_base()), FALLBACK)
if __name__ == "__main__":
    unittest.main()
