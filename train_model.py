import pandas as pd
import re
import nltk
import joblib

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download('stopwords')

print("Loading datasets...")

# Load datasets
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

# Assign labels
fake["label"] = 0
real["label"] = 1

# Combine datasets
data = pd.concat([fake, real])
data = data.sample(frac=1).reset_index(drop=True)

# -------------------------------
# Text Preprocessing
# -------------------------------
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

# IMPORTANT: Use only title (headline-style training)
data["content"] = data["title"]
data["content"] = data["content"].apply(clean_text)

# -------------------------------
# TF-IDF
# -------------------------------
print("Applying TF-IDF...")

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(data["content"])
y = data["label"]

# -------------------------------
# Train model
# -------------------------------
print("Training model...")

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# -------------------------------
# Save model
# -------------------------------
joblib.dump(model, "fake_news_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model saved successfully!")
