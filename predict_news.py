import re
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')

# Load saved model and vectorizer
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

def predict_news(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)

    if prediction[0] == 1:
        return "Real News"
    else:
        return "Fake News"

# Continuous prediction mode
print("Fake News Detection (Model Loaded)")
print("Type 'exit' to stop.\n")

while True:
    user_text = input("Enter news text: ")

    if user_text.lower() == "exit":
        print("Exiting...")
        break

    result = predict_news(user_text)
    print("Prediction:", result)
    print("-" * 40)
