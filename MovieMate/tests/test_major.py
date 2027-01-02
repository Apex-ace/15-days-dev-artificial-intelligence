import unittest
from data_loader import load_movies
from personalize import recommend_profile
class MajorTest(unittest.TestCase):
    def test_profile_filters(self):
        movies=load_movies()
        out=recommend_profile(movies,["1","2"],["3"],top_k=5,language="English")
        self.assertTrue(out)
        self.assertLessEqual(len(out),5)
        self.assertTrue(all(r["language"]=="English" and r["movie_id"] not in {"1","2","3"} for r in out))
        with self.assertRaises(ValueError):recommend_profile(movies,["1"],["1"])
