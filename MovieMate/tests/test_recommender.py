import unittest
from data_loader import load_movies
from recommender import create_feature_matrix, recommend_movies

class RecommendationTest(unittest.TestCase):
    def test_scores(self):
        movies = load_movies()
        matrix = create_feature_matrix(movies)
        movie_id = movies.iloc[0].movie_id
        result = recommend_movies(movies, movie_id, matrix, top_k=3, include_scores=True)
        self.assertNotIn(movie_id, result.movie_id.tolist())
        self.assertLessEqual(len(result), 3)
        self.assertTrue(result.similarity.is_monotonic_decreasing)
if __name__ == "__main__":
    unittest.main()
