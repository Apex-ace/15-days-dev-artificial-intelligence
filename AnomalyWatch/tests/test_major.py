import unittest
from src.monitor import train,monitor
from src.data_loader import load,FEATURES
class MajorTest(unittest.TestCase):
    def test_incidents(self):
        m,r=train(trees=20)
        frame=load().tail(100)
        rows,summary=monitor(m,r,frame,window=5)
        self.assertEqual(len(rows),100)
        self.assertEqual(sum(i["length"] for i in summary["incidents"]),summary["alerts"])
        self.assertEqual(set(summary["sensor_drift"]),set(FEATURES))
