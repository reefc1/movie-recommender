from flask import Flask, request, render_template
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load Data
# -----------------------------
movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")


# -----------------------------
# Preprocessing
# -----------------------------
# Clean genres and create tags column
movies['genres'] = movies['genres'].apply(lambda x: x.replace('|', ' ').lower())
movies['tags'] = movies['genres']  # extend this if you have cast, overview, etc.

# Vectorize tags
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()

# Cosine similarity
content_similarity = cosine_similarity(vectors)

# Mapping
movieId_to_index = pd.Series(movies.index, index=movies['movieId'])
index_to_movieId = pd.Series(movies['movieId'], index=movies.index)

# -----------------------------
# Recommendation Functions
# -----------------------------
def get_hybrid_score(movie_id, alpha=0.5):
    idx = movieId_to_index[movie_id]
    content_score = content_similarity[idx]
    cf_score = np.zeros(len(movies))  # placeholder collaborative score
    hybrid_score = alpha * cf_score + (1 - alpha) * content_score
    return hybrid_score

def recommend(movie_title, top_n=10):
    # Find movie row (case-insensitive)
    movie_row = movies[movies['title'].str.lower() == movie_title.lower()]
    if movie_row.empty:
        return []  # movie not found
    movie_id = movie_row['movieId'].values[0]

    # Get hybrid scores
    scores = get_hybrid_score(movie_id)

    # Get top N recommendations
    top_indices = np.argsort(scores)[::-1][1:top_n+1]  # skip itself
    recommended_titles = movies['title'].iloc[top_indices].tolist()
    return recommended_titles

# -----------------------------
# Flask App
# -----------------------------
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend_movies():
    movie_title = request.form.get('movie_name')  # Must match input name in index.html
    if not movie_title:  # empty input
        return render_template('index.html', error="Please enter a movie title.")

    recommendations = recommend(movie_title)

    if not recommendations:  # movie not found
        return render_template('index.html', error=f"No movie found for '{movie_title}'")

    return render_template('recommend.html', movie_name=movie_title, recommendations=recommendations)

# -----------------------------
# Run Server
# -----------------------------
if __name__ == '__main__':
    app.run(debug=True, port=5052)



