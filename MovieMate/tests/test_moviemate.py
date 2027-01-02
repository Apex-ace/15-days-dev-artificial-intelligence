import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from config import Config,DATA_FILE
from data_loader import load_movies,validate_dataset
from preprocessing import tokens
from artifacts import load_model,save_model
from model import fit
from evaluation import split_catalogue,choose_word_weight,evaluate
from recommender import recommend_movies,recommend_text,Filters,available_genres,search_movie,quality_scores

class MovieTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.movies=load_movies()
        cls.model,cls.meta=load_model()
    def test_schema(self):
        self.assertEqual(len(self.movies),540)
        self.assertEqual(self.movies.movie_id.nunique(),540)
        self.assertEqual(len(available_genres(self.movies)),15)
        self.assertTrue(self.movies.duration_value.notna().all())
        self.assertEqual(int(self.movies.rating_value.isna().sum()),14)
    def test_mixed_fields(self):
        self.assertEqual(tokens(" Fantasy | FAMILY "),frozenset({"fantasy","family"}))
        self.assertEqual(self.movies.language_key.nunique(),9)
    def test_invalid(self):
        raw=pd.read_csv(DATA_FILE,dtype=str,keep_default_na=False)
        for field,value in [("duration","bad"),("rating","11"),("vote_count","-1"),("genres",""),("description","")]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_dataset(raw.assign(**{field:value}))
    def test_lookup(self):
        self.assertEqual(search_movie(self.movies,"paper clock").movie_id.iloc[0],"1")
    def test_rank(self):
        out=recommend_movies(self.model,"1")
        self.assertEqual(len(out),5)
        self.assertNotIn("1",out.movie_id.tolist())
        self.assertTrue(out.score.is_monotonic_decreasing)
        self.assertTrue(out.title.str.lower().is_unique)
        self.assertTrue(out.score.between(0,1).all())
    def test_score_formula(self):
        out=recommend_movies(self.model,"1")
        cfg=self.model.config
        expected=out.plot_similarity*cfg.plot_weight+out.genre_similarity*cfg.genre_weight+out.crew_similarity*cfg.crew_weight+out.context_similarity*cfg.context_weight
        np.testing.assert_allclose(out.score,expected)
    def test_multiple_seeds(self):
        a=recommend_movies(self.model,["1","2"])
        b=recommend_movies(self.model,["2","1","1"])
        self.assertFalse(set(a.movie_id)&{"1","2"})
        self.assertEqual(a.movie_id.tolist(),b.movie_id.tolist())
        np.testing.assert_allclose(a.score,b.score)
    def test_filters(self):
        out=recommend_movies(self.model,"1",filters=Filters(language=" English ",genre="Fantasy",year_min=1990,min_rating=5,max_duration=150))
        self.assertGreater(len(out),0)
        self.assertTrue(out.language.str.strip().str.lower().eq("english").all())
        self.assertTrue(out.genres.str.lower().str.contains("fantasy").all())
        self.assertTrue(out.rating.astype(float).ge(5).all())
    def test_empty_filter(self):
        self.assertTrue(recommend_movies(self.model,"1",filters=Filters(language="not a language")).empty)
    def test_quality(self):
        out=recommend_movies(self.model,"1",quality_weight=.2)
        np.testing.assert_allclose(out.score,.8*out.content_score+.2*out.quality_score)
        self.assertTrue(np.isfinite(quality_scores(self.model)).all())
    def test_plot(self):
        out=recommend_text(self.model,"clockmaker meets stranger who ages backwards")
        self.assertGreater(len(out),0)
        self.assertTrue(out.plot_similarity.gt(0).all())
        self.assertTrue(recommend_text(self.model,"zzzyxqwertyxyz").empty)
    def test_unknown(self):
        with self.assertRaises(ValueError):
            recommend_movies(self.model,"not an id")
        with self.assertRaises(ValueError):
            recommend_text(self.model,"")
    def test_split_and_eval(self):
        train,val,test=split_catalogue(self.movies,self.model.config)
        self.assertEqual([len(train),len(val),len(test)],[378,81,81])
        self.assertFalse(set(train.movie_id)&set(test.movie_id))
        self.assertFalse(set(val.movie_id)&set(test.movie_id))
        benchmark=fit(train,config=self.model.config)
        best,_=choose_word_weight(benchmark,val)
        benchmark.word_weight=best
        self.assertEqual(best,self.model.word_weight)
        self.assertEqual(evaluate(benchmark,test),self.meta["test_proxy"])
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"m.joblib"
            save_model(self.model,self.meta,path)
            m,_=load_model(path)
            self.assertEqual(recommend_movies(m,"1").movie_id.tolist(),recommend_movies(self.model,"1").movie_id.tolist())
    def test_stale(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"changed.csv"
            path.write_bytes(DATA_FILE.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                load_model(data=path)
    def test_config(self):
        with self.assertRaises(ValueError):
            Config(plot_weight=.9)

if __name__=="__main__":
    unittest.main()
