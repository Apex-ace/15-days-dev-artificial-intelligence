import unittest
from data_loader import load_movies
from recommender import create_feature_matrix,recommend_movies
class SeniorTest(unittest.TestCase):
    def test_weighted_blocks(self):
        m=load_movies(); mat=create_feature_matrix(m,genre_weight=3,metadata_weight=.25)
        p=recommend_movies(m,m.movie_id.iloc[0],mat,top_k=4,include_scores=True)
        self.assertEqual(len(p),4)
        self.assertTrue(p.similarity.is_monotonic_decreasing)
        self.assertNotIn(m.movie_id.iloc[0],p.movie_id.values)
