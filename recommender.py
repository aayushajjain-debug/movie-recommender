import pickle
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class MovieRecommender:
    def __init__(self):
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            self.tfidf = pickle.load(f)
        with open('cosine_sim.pkl', 'rb') as f:
            self.cosine_sim = pickle.load(f)
        with open('svd_model.pkl', 'rb') as f:
            self.svd = pickle.load(f)
        self.movies_meta = pd.read_pickle('movies_meta.pkl')
        self.ratings = pd.read_pickle('ratings.pkl')
        self.movie_id_to_idx = {mid: idx for idx, mid in enumerate(self.movies_meta['movie_id'])}
        self.idx_to_movie_id = {idx: mid for idx, mid in enumerate(self.movies_meta['movie_id'])}

    def get_movie_title(self, movie_id):
        match = self.movies_meta[self.movies_meta['movie_id'] == movie_id]
        if not match.empty:
            return match.iloc[0]['title']
        return None

    def collaborative_predict(self, user_id, movie_id):
        return self.svd.predict(user_id, movie_id).est

    def content_based_top_n(self, movie_title, n=10):
        movie_title_clean = movie_title.lower().strip()
        match = self.movies_meta[self.movies_meta['clean_title'].str.lower() == movie_title_clean]
        if match.empty:
            return []
        idx = self.movie_id_to_idx[match.iloc[0]['movie_id']]
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:n+1]
        movie_indices = [i[0] for i in sim_scores]
        return self.movies_meta.iloc[movie_indices][['movie_id', 'title']].values.tolist()

    def hybrid_recommend(self, user_id, movie_title, n=10, collab_weight=0.5):
        content_recs = self.content_based_top_n(movie_title, n=50)
        if not content_recs:
            return []
        scored = []
        for mid, title in content_recs:
            collab_score = self.collaborative_predict(user_id, mid)
            content_score = 1.0
            scored.append((mid, title, collab_score * collab_weight + content_score * (1 - collab_weight)))
        scored.sort(key=lambda x: x[2], reverse=True)
        return [(mid, title) for mid, title, _ in scored[:n]]

    def search_movies(self, query):
        query = query.lower()
        matches = self.movies_meta[self.movies_meta['clean_title'].str.lower().str.contains(query, na=False)]
        return matches[['movie_id', 'title']].head(10).values.tolist()