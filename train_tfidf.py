
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report


# Load the retrieval dataset
df = pd.read_csv("data/processed/retrieval_pool.csv")

# Separate questions and intent labels
X = df["Question"]
y = df["intent"]

# Convert questions into TF-IDF features
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)

# Display the results
print("Number of questions:", len(X))
print("TF-IDF matrix shape:", X_tfidf.shape)
print("\nFirst 20 vocabulary words:")
print(vectorizer.get_feature_names_out()[:20])


from sklearn.linear_model import LogisticRegression


# Load the held-out test questions
test_df = pd.read_csv("data/processed/test_set.csv")

X_test = test_df["Question"]
y_test = test_df["intent"]

# Convert test questions using the existing vocabulary
X_test_tfidf = vectorizer.transform(X_test)

# Train the classifier on the retrieval dataset
classifier = LogisticRegression(max_iter=1000)
classifier.fit(X_tfidf, y)

# Predict test intents
predictions = classifier.predict(X_test_tfidf)

# Evaluate predictions
print("\nTest accuracy:", round(accuracy_score(y_test, predictions), 4))

print("\nClassification report:")
print(classification_report(y_test, predictions, zero_division=0))
