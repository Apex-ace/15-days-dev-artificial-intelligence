import tempfile,unittest
from pathlib import Path
from support import Support
from data_loader import load_knowledge_base
class MajorTest(unittest.TestCase):
    def test_feedback_and_review(self):
        e=load_knowledge_base()
        with tempfile.TemporaryDirectory() as directory:
            bot=Support(e,Path(directory)/"test.db")
            bot.set_category(e[0]["category"])
            result=bot.ask(e[0]["question"])
            self.assertEqual(result["source"]["id"],e[0]["id"])
            bot.feedback(result["interaction_id"],False)
            self.assertEqual(len(bot.review()),1)
            bot.resolve(result["interaction_id"])
            self.assertEqual(bot.review(),[])
            self.assertIsNone(bot.ask("zzqx nonexistent")["source"])
            bot.close()
