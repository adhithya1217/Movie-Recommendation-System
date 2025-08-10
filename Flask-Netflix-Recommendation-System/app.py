import pandas as pd
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import difflib  # for fuzzy matching

def clean_data(x):
    return str(x).lower().replace(" ", "")

def create_soup(x):
    return x['title'] + ' ' + x['director'] + ' ' + x['cast'] + ' ' + x['listed_in'] + ' ' + x['description']

def get_recommendations(title, cosine_sim):
    global result

    # Normalize input
    title = title.replace(' ', '').lower()

    # Try exact match first
    if title not in indices:
        # Try fuzzy match if not found
        matches = difflib.get_close_matches(title, indices.index, n=1, cutoff=0.6)
        if not matches:
            return None  # No similar title found
        title = matches[0]  # best fuzzy match

    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]
    movie_indices = [i[0] for i in sim_scores]

    result = netflix_overall['title'].iloc[movie_indices]
    result = result.to_frame().reset_index(drop=True)
    return result

# Load and preprocess data
netflix_overall = pd.read_csv('netflix_titles.csv')
netflix_data = netflix_overall.fillna('')

new_features = ['title', 'director', 'cast', 'listed_in', 'description']
netflix_data = netflix_data[new_features]
for feature in new_features:
    netflix_data[feature] = netflix_data[feature].apply(clean_data)

netflix_data['soup'] = netflix_data.apply(create_soup, axis=1)
count = CountVectorizer(stop_words='english')
count_matrix = count.fit_transform(netflix_data['soup'])

cosine_sim2 = cosine_similarity(count_matrix, count_matrix)

# Create index mapping
netflix_data = netflix_data.reset_index()
indices = pd.Series(netflix_data.index, index=netflix_data['title'])

# Flask app
app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html') 

@app.route('/about', methods=['POST'])
def getvalue():
    moviename = request.form['moviename']
    df = get_recommendations(moviename, cosine_sim2)

    if df is None:
        return render_template('result.html', message=f"No similar movie found for '{moviename}'. Please try another.")

    return render_template('result.html', tables=[df.to_html(classes='data')], titles=df.columns.values)

if __name__ == '__main__':
    app.run(debug=False)
