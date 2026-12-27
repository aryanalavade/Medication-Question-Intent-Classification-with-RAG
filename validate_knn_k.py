
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from collections import Counter
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

# Load the retrieval dataset
df = pd.read_csv("data/processed/retrieval_pool.csv")

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Generate embeddings for all retrieval questions
questions = df["Question"].tolist()
embeddings = model.encode(questions).astype(np.float64)

# Check embedding values
print("\nEmbedding diagnostics")
print("Data type:", embeddings.dtype)
print("Shape:", embeddings.shape)
print("All finite:", np.isfinite(embeddings).all())
print("Minimum:", np.min(embeddings))
print("Maximum:", np.max(embeddings))

# Store intent labels
labels = df["intent"].to_numpy()

# Define cross-validation settings
k_values = [1, 3, 5, 7, 9]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Store predictions from each fold
all_predictions = {
    k: [] for k in k_values
}

all_true_labels = []

# Run cross-validation
for fold, (train_idx, val_idx) in enumerate(
    cv.split(embeddings, labels), start=1
):
    # Separate training and validation embeddings
    X_train = embeddings[train_idx]
    X_val = embeddings[val_idx]

    y_train = labels[train_idx]
    y_val = labels[val_idx]

    # Calculate cosine similarities using training data only
    similarities = X_val @ X_train.T

    # Check similarity values
    if not np.isfinite(similarities).all():
        raise ValueError("Similarity matrix contains invalid values")

    # Sort neighbors by highest similarity
    neighbor_indices = np.argsort(
        -similarities,
        axis=1
    )[:, :max(k_values)]

    # Predict using different values of k
    for k in k_values:
        predictions = []

        for indices in neighbor_indices:
            intents = y_train[indices[:k]]
            predicted_intent = Counter(intents).most_common(1)[0][0]
            predictions.append(predicted_intent)

        all_predictions[k].extend(predictions)

    all_true_labels.extend(y_val)

    print(f"Completed fold {fold}")

# Evaluate cross-validation predictions
print("\n5-Fold Cross-Validation Results")
print("-" * 50)

for k in k_values:
    predictions = all_predictions[k]

    accuracy = accuracy_score(
        all_true_labels,
        predictions
    )

    macro_f1 = f1_score(
        all_true_labels,
        predictions,
        average="macro"
    )

    print(
        f"k = {k}: "
        f"Accuracy = {accuracy:.4f}, "
        f"Macro F1 = {macro_f1:.4f}"
    )
