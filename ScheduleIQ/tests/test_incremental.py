import unittest
from src.data_loader import College
from src.genetic_algorithm import evolve
from src.export import schedule_frame
class ScheduleTest(unittest.TestCase):
    def test_export(self):
        c=College()
        plan, errors, history, _ = evolve(c, size=6, generations=4, seed=42)
        if errors:
            with self.assertRaises(ValueError):
                schedule_frame(c,plan)
        else:
            self.assertEqual(len(schedule_frame(c,plan)),len(c.events))
        self.assertTrue(history.best.is_monotonic_increasing)
if __name__ == "__main__":
    unittest.main()
