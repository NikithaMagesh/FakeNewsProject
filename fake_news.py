# Fake News Detection Project – Stable Final Version

import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords')

print("Loading datasets...")

fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

fake["label"] = 0
real["label"] = 1

data = pd.concat([fake, real])
data = data.sample(frac=1).reset_index(drop=True)

print("Dataset loaded.")

# -------------------------------
# EDA
# -------------------------------
sns.countplot(x="label", data=data)
plt.title("Class Distribution (Fake=0, Real=1)")
plt.savefig("class_distribution.png")
print("Graph saved as class_distribution.png")

# -------------------------------
# Text Preprocessing
# -------------------------------
print("Cleaning text...")

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

data["content"] = data["title"] + " " + data["text"]
data["content"] = data["content"].apply(clean_text)

# -------------------------------
# TF-IDF
# -------------------------------
print("Applying TF-IDF...")

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(data["content"])
y = data["label"]

# -------------------------------
# Train-test split
# -------------------------------
print("Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Model training
# -------------------------------
print("Training models...")

lr = LogisticRegression(max_iter=1000)
nb = MultinomialNB()
svm = LinearSVC()

lr.fit(X_train, y_train)
nb.fit(X_train, y_train)
svm.fit(X_train, y_train)

# -------------------------------
# Evaluation
# -------------------------------
print("Evaluating models...")

models = {
    "Logistic Regression": lr,
    "Naive Bayes": nb,
    "SVM": svm
}

for name, model in models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("\nModel:", name)
    print("Accuracy:", acc)
    print(classification_report(y_test, y_pred))

# Use Logistic Regression for predictions (more stable)
best_model = lr
print("\nFinal model used for prediction: Logistic Regression")

# -------------------------------
# Prediction function
# -------------------------------
def predict_news(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])
    prediction = best_model.predict(vector)

    if prediction[0] == 1:
        return "Real News"
    else:
        return "Fake News"

# -------------------------------
# Continuous testing
# -------------------------------
print("\nFake News Detection Mode")
print("Type a news sentence to test.")
print("Type 'exit' to stop.\n")

while True:
    user_text = input("Enter news text: ")

    if user_text.lower() == "exit":
        print("Exiting program...")
        break

    result = predict_news(user_text)
    print("Prediction:", result)
    print("-" * 40)
