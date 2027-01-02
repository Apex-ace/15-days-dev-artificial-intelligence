import tempfile
import unittest
from pathlib import Path
from data_loader import load_knowledge_base, load_evaluation, validate_knowledge_base
from preprocessing import preprocess_text
from config import DATA_FILE
from artifacts import load_model, save_model
from chatbot import get_response
from evaluation import evaluate
from model import fit

class CampusBotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries=load_knowledge_base()
        cls.model,cls.meta=load_model()
        cls.queries=load_evaluation(entries=cls.entries)

    def test_data(self):
        self.assertEqual(len(self.entries),151)
        self.assertEqual(len({e["id"] for e in self.entries}),151)

    def test_bad_schema(self):
        with self.assertRaises(ValueError):
            validate_knowledge_base({"knowledge_base":[{"id":1}]})

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            validate_knowledge_base({"knowledge_base":[self.entries[0], self.entries[0]]})

    def test_normalization(self):
        self.assertEqual(preprocess_text("  CSE,  LAB! "), "computer science lab")

    def test_every_original_question(self):
        for e in self.entries:
            with self.subTest(id=e["id"]):
                self.assertEqual(self.model.predict(e["question"])["entry_id"],e["id"])
                self.assertEqual(get_response(e["question"],self.model),e["response"])

    def test_known_paraphrase(self):
        self.assertEqual(self.model.predict("Library opening hours please")["entry_id"],56)

    def test_empty_unknown(self):
        self.assertEqual(self.model.predict("   ")["status"],"empty")
        self.assertIsNone(self.model.predict("xyz qqq nnn")["entry_id"])

    def test_ambiguous(self):
        for q in ["library","fees","hostel","student clubs"]:
            result=self.model.predict(q)
            self.assertEqual(result["status"],"clarify")
            self.assertIsNone(result["entry_id"])
            self.assertTrue(result["suggestions"])

    def test_typo_no_wrong_topic(self):
        result=self.model.predict("libary opening hours")
        self.assertIn(result["entry_id"],[56,None])
        if result["entry_id"] is None:
            self.assertIn("What are the library timings?",result["suggestions"])

    def test_grounded(self):
        for row in self.queries["test"]:
            result=self.model.predict(row["query"])
            if result["entry_id"] is not None:
                entry=next(e for e in self.entries if e["id"]==result["entry_id"])
                self.assertEqual(get_response(row["query"],self.model),entry["response"])

    def test_evaluation_reproducible(self):
        results,details=evaluate(self.model,self.queries["test"])
        self.assertEqual(results,self.meta["test"])
        self.assertEqual(details,self.meta["test_predictions"])

    def test_artifact_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"model.joblib"
            save_model(self.model,self.meta,p)
            other,_=load_model(p)
            self.assertEqual(self.model.predict("library hours"),other.predict("library hours"))

    def test_stale_artifact(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"changed.json"
            p.write_bytes(DATA_FILE.read_bytes()+b" ")
            with self.assertRaises(ValueError):
                load_model(data_path=p)

    def test_fit(self):
        fresh=fit(self.entries)
        self.assertEqual(len(fresh.rank("library opening hours")),151)

if __name__=="__main__":
    unittest.main()
