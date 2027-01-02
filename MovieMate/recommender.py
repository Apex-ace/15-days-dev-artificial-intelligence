"""Title lookup and content-based recommendations."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def search_movie(movies, query):
    """Search for literal text, including punctuation."""
    query = query.strip()
    if not query:
        return movies.iloc[:0]
    matches = movies["title"].str.contains(query, case=False, regex=False)
    return movies[matches]


def available_genres(movies):
    """Collect display labels without rewriting the raw genre column."""
    labels = set()
    for group in movies["genres"]:
        for genre in group.split("|"):
            if genre.strip():
                labels.add(genre.strip().title())
    return sorted(labels)


def preprocess_text(text):
    """Turn pipes and punctuation into word boundaries."""
    return re.sub(r"[^\w]+", " ", text.lower()).strip()


def create_feature_matrix(movies, genre_weight=2, ngram_range=(1, 2), metadata_weight=0.35):
    """Combine normalized genre, synopsis and metadata blocks by explicit weights."""
    import math
    from sklearn.preprocessing import normalize
    from sklearn.feature_extraction import DictVectorizer
    from scipy.sparse import hstack
    if not isinstance(genre_weight,int) or genre_weight<0 or not 0<=metadata_weight<=10:
        raise ValueError("Invalid feature weights.")
    text=TfidfVectorizer(stop_words="english",ngram_range=ngram_range,sublinear_tf=True)
    synopsis=text.fit_transform(movies["description"].map(preprocess_text))
    def tags(values,prefix):
        return {prefix+v.strip().casefold():1 for v in values.split("|") if v.strip()}
    genres=DictVectorizer().fit_transform([tags(v,"genre:") for v in movies.genres])
    people=DictVectorizer().fit_transform([dict(**tags(r.director,"director:"),**tags(r.cast,"cast:"),**tags(r.language,"language:")) for r in movies.itertuples()])
    return normalize(hstack([synopsis,normalize(genres)*math.sqrt(genre_weight),
                             normalize(people)*math.sqrt(metadata_weight)]).tocsr())


def calculate_similarity(matrix, position):
    """Compare just the selected row with every row in the catalogue."""
    return cosine_similarity(matrix[position], matrix)[0]


def recommend_movies(movies, movie_id, matrix=None, top_k=5, min_similarity=0.0, include_scores=False):
    """Return up to five distinct titles with a positive similarity."""
    if not isinstance(top_k, int) or top_k < 1 or not 0 <= min_similarity <= 1:
        raise ValueError("Invalid recommendation limit or similarity threshold.")
    ids = movies["movie_id"].tolist()
    if str(movie_id) not in ids:
        raise ValueError("Unknown movie ID.")
    position = ids.index(str(movie_id))
    if matrix is None:
        matrix = create_feature_matrix(movies)
    if matrix.shape[0] != len(movies):
        raise ValueError("Feature matrix does not match catalogue.")
    scores = calculate_similarity(matrix, position)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    seen = {movies.iloc[position]["title"].strip().casefold()}
    picks = []
    for index in ranked:
        if scores[index] <= 0 or scores[index] < min_similarity:
            break
        title = movies.iloc[index]["title"].strip().casefold()
        if title in seen:
            continue
        seen.add(title)
        picks.append(index)
        if len(picks) == top_k:
            break
    result = movies.iloc[picks].copy()
    if include_scores:
        result["similarity"] = scores[picks]
    return result
