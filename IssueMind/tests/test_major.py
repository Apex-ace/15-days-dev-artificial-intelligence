import json,tempfile,unittest
from pathlib import Path
from src.experiment import run
from triage import triage
class MajorTest(unittest.TestCase):
    def test_batch_review(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"calibration.json";p.write_text(json.dumps(run()))
            items=[{"id":"a","title":"Login crash","description":"authentication timeout"},{"id":"b","title":"Login crash","description":"authentication timeout"}]
            result=triage(items,p)
            self.assertEqual(len(result["queue"]),2)
            self.assertEqual(len(result["batch_pairs"]),1)
            self.assertEqual(result["batch_pairs"][0]["status"],"review_pair")
