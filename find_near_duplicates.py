
import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np

# Load the retrieval dataset
df = pd.read_csv("data/processed/retrieval_pool.csv")

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Generate question embeddings
questions = df["Question"].tolist()
embeddings = model.encode(questions)

# Inspect embedding values
print("Embedding data type:", embeddings.dtype)
print("Embedding shape:", embeddings.shape)
print("Minimum value:", np.min(embeddings))
print("Maximum value:", np.max(embeddings))
print("Largest absolute value:", np.max(np.abs(embeddings)))

norms = np.linalg.norm(embeddings, axis=1)

print("Norm data type:", norms.dtype)
print("Smallest norm:", np.min(norms))
print("Largest norm:", np.max(norms))
print("All norms finite:", np.isfinite(norms).all())


# Check embedding values and vector lengths
print("All embeddings finite:", np.isfinite(embeddings).all())

norms = np.linalg.norm(embeddings, axis=1)

print("Zero-length embeddings:", np.sum(norms == 0))
print("Non-finite embeddings:", np.sum(~np.isfinite(embeddings)))

# Display any problematic questions
bad_indices = np.where(
    (norms == 0) | (~np.isfinite(norms))
)[0]

for i in bad_indices:
    print("\nProblem question:", repr(questions[i]))
    print("Intent:", df.iloc[i]["intent"])


# Calculate pairwise cosine similarity

# Normalize embeddings
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
normalized_embeddings = embeddings / norms


# Calculate cosine similarity for each pair
similarities = np.zeros((len(df), len(df)), dtype=float)

for i in range(len(df)):
    for j in range(i + 1, len(df)):
        score = np.dot(
            normalized_embeddings[i].astype(float),
            normalized_embeddings[j].astype(float)
        )

        similarities[i, j] = score
        similarities[j, i] = score



# Find highly similar questions with different labels
threshold = 0.80
pairs = []

for i in range(len(df)):
    for j in range(i + 1, len(df)):
        if df.iloc[i]["intent"] != df.iloc[j]["intent"]:
            score = similarities[i, j]

            if score >= threshold:
                pairs.append({
                    "similarity": round(float(score), 4),
                    "question_1": questions[i],
                    "intent_1": df.iloc[i]["intent"],
                    "question_2": questions[j],
                    "intent_2": df.iloc[j]["intent"],
                    "index_1": i,
                    "index_2": j,

                })

# Sort by similarity
pairs = sorted(
    pairs,
    key=lambda x: x["similarity"],
    reverse=True
)

# Display results
print("Near-duplicate pairs found:", len(pairs))

for pair in pairs:
    print("\nSimilarity:", pair["similarity"])
    print("Question 1:", pair["question_1"])
    print("Intent 1:", pair["intent_1"])
    print("Question 2:", pair["question_2"])
    print("Intent 2:", pair["intent_2"])
    print("Row indices:", pair["index_1"], pair["index_2"])
    print("Question 1 repr:", repr(pair["question_1"]))
    print("Question 2 repr:", repr(pair["question_2"]))

