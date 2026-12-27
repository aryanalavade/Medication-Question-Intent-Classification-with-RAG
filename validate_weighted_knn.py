
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from collections import Counter, defaultdict
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

# Load the retrieval dataset
df = pd.read_csv("data/processed/retrieval_pool.csv")

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Generate embeddings
questions = df["Question"].tolist()
embeddings = model.encode(questions).astype(np.float64)

# Store intent labels
labels = df["intent"].to_numpy()

# Define cross-validation settings
k = 9

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Store predictions
unweighted_predictions = []
weighted_predictions = []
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

    
# Calculate cosine similarities pair by pair
similarities = np.zeros((len(X_val), len(X_train)))

for i, val_embedding in enumerate(X_val):
    for j, train_embedding in enumerate(X_train):
        similarities[i, j] = np.dot(
            val_embedding.astype(float),
            train_embedding.astype(float)
        )

if not np.isfinite(similarities).all():
    raise ValueError("Similarity matrix contains invalid values")


# Run cross-validation
for fold, (train_idx, val_idx) in enumerate(
    cv.split(embeddings, labels), start=1
):
    # Separate training and validation embeddings
    X_train = embeddings[train_idx]
    X_val = embeddings[val_idx]

    y_train = labels[train_idx]
    y_val = labels[val_idx]

    # Calculate cosine similarities pair by pair
    similarities = np.zeros((len(X_val), len(X_train)))

    for i, val_embedding in enumerate(X_val):
        for j, train_embedding in enumerate(X_train):
            similarities[i, j] = np.dot(
                val_embedding,
                train_embedding
            )

    if not np.isfinite(similarities).all():
        raise ValueError("Similarity matrix contains invalid values")

    # Convert similarities into cosine distances
    distances = np.clip(1 - similarities, 0, 2)

    # Find the nine nearest neighbors
    neighbor_indices = np.argsort(
        distances,
        axis=1
    )[:, :k]

    # Predict each validation question
    for row, indices in enumerate(neighbor_indices):
        neighbor_intents = y_train[indices]
        neighbor_distances = distances[row, indices]

        # Ordinary majority voting
        unweighted_prediction = Counter(
            neighbor_intents
        ).most_common(1)[0][0]

        unweighted_predictions.append(unweighted_prediction)

        # Inverse-distance-weighted voting
        intent_weights = defaultdict(float)

        for intent, distance in zip(
            neighbor_intents,
            neighbor_distances
        ):
            weight = 1 / (distance + 1e-6)
            intent_weights[intent] += weight

        weighted_prediction = max(
            intent_weights,
            key=intent_weights.get
        )

        weighted_predictions.append(weighted_prediction)

    all_true_labels.extend(y_val)

    print(f"Completed fold {fold}")


# Evaluate both approaches
print("\n5-Fold Cross-Validation Results")
print("-" * 50)

for name, predictions in [
    ("Unweighted KNN", unweighted_predictions),
    ("Weighted KNN", weighted_predictions)
]:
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
        f"{name}: "
        f"Accuracy = {accuracy:.4f}, "
        f"Macro F1 = {macro_f1:.4f}"
    )
