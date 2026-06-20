import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
import pickle

ratings_cols = ['user_id', 'movie_id', 'rating', 'timestamp']
ratings = pd.read_csv('ml-100k/u.data', sep='\t', names=ratings_cols, encoding='latin-1')

movies_cols = ['movie_id', 'title', 'release_date', 'video_release_date', 'IMDb_URL',
               'unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy',
               'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
               'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']
movies = pd.read_csv('ml-100k/u.item', sep='|', names=movies_cols, encoding='latin-1', usecols=range(24))

genre_cols = movies.columns[5:]
movies['genres'] = movies[genre_cols].apply(lambda row: ' '.join(row.index[row == 1].str.lower()), axis=1)

tags_cols = ['user_id', 'movie_id', 'tag', 'timestamp']
tags = pd.read_csv('ml-100k/u.item', sep='|', names=tags_cols, encoding='latin-1')

movie_tags = tags.groupby('movie_id')['tag'].apply(lambda x: ' '.join(x.astype(str))).reset_index()
movie_tags.rename(columns={'tag': 'tags_text'}, inplace=True)

movies = movies.merge(movie_tags, on='movie_id', how='left')
movies['tags_text'] = movies['tags_text'].fillna('')
movies['content'] = movies['genres'] + ' ' + movies['tags_text']

tfidf = TfidfVectorizer(stop_words='english')
content_matrix = tfidf.fit_transform(movies['content'])
cosine_sim = cosine_similarity(content_matrix, content_matrix)

movies['clean_title'] = movies['title'].str.replace(r'\s*\(.*?\)\s*', '', regex=True)

reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings[['user_id', 'movie_id', 'rating']], reader)
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)
svd = SVD(n_factors=100, n_epochs=30, biased=True, random_state=42)
svd.fit(trainset)

with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)
with open('cosine_sim.pkl', 'wb') as f:
    pickle.dump(cosine_sim, f)
with open('svd_model.pkl', 'wb') as f:
    pickle.dump(svd, f)
movies[['movie_id', 'title', 'clean_title']].to_pickle('movies_meta.pkl')
ratings.to_pickle('ratings.pkl')

print("All models and data saved.")