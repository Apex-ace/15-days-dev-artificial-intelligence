import unittest
from data_loader import load_knowledge_base
from retrieval import retrieve
from review import run
class SeniorTest(unittest.TestCase):
    def test_abstention(self):
        entries=load_knowledge_base()
        self.assertEqual(run(entries)["exact_fixture_accuracy"],1)
        self.assertIsNone(retrieve("zzx unknown",entries)[0])
        self.assertEqual(retrieve(entries[0]["question"],entries)[2],"exact")
