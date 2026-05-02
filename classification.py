import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# =========================
# 1. LOAD DATASET
# =========================

file_path = "/mnt/data/genre-classification-dataset-imdb-metadata.json"

data = []

with open(file_path, 'r', encoding='utf-8') as f:
    for line in f:
        try:
            data.append(json.loads(line))
        except:
            continue

df = pd.DataFrame(data)

print("Dataset Shape:", df.shape)
print(df.head())

# =========================
# 2. SELECT FEATURES
# =========================

# Using plot summary as input
# (Modify column name if needed)
text_column = 'plot'
label_column = 'genre'

df = df[[text_column, label_column]].dropna()

# =========================
# 3. SPLIT DATA
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    df[text_column],
    df[label_column],
    test_size=0.2,
    random_state=42
)

# =========================
# 4. TEXT VECTORIZATION (TF-IDF)
# =========================

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english'
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# =========================
# 5. MODEL TRAINING
# =========================

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# =========================
# 6. PREDICTION
# =========================

y_pred = model.predict(X_test_tfidf)

# =========================
# 7. EVALUATION
# =========================

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# 8. TEST WITH CUSTOM INPUT
# =========================

def predict_genre(text):
    text_tfidf = vectorizer.transform([text])
    prediction = model.predict(text_tfidf)
    return prediction[0]

# Example
sample = "A detective investigates a mysterious murder in a small town."
print("\nPredicted Genre:", predict_genre(sample))