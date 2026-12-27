
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from collections import Counter
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load the test dataset
test_df = pd.read_csv("data/processed/test_set.csv")

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("medication_questions")

# Generate test question embeddings
questions = test_df["Question"].tolist()
embeddings = model.encode(questions).tolist()


# Retrieve the nine nearest training questions
results = collection.query(
    query_embeddings=embeddings,
    n_results=9
)


# Predict intents using majority voting
predictions = []

for metadata_list in results["metadatas"]:
    intents = [metadata["intent"] for metadata in metadata_list]
    predictions.append(Counter(intents).most_common(1)[0][0])

# Compare actual and predicted intents
actual = test_df["intent"]
labels = ["Dose", "Interaction", "Side effects", "Usage"]

cm = confusion_matrix(actual, predictions, labels=labels)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(cmap="Blues", values_format="d")
plt.title("KNN Intent Classification - Confusion Matrix")
plt.tight_layout()
plt.show()





# Inspect retrieved neighbors for incorrect predictions
print("\nDetailed error analysis")

for i in range(len(test_df)):
    actual_intent = test_df.iloc[i]["intent"]
    predicted_intent = predictions[i]

    if actual_intent != predicted_intent:
        print("\n" + "=" * 60)
        print("Question:", questions[i])
        print("Actual intent:", actual_intent)
        print("Predicted intent:", predicted_intent)

        print("\nNine nearest training questions:")

        for j in range(9):
            neighbor = results["documents"][i][j]
            neighbor_intent = results["metadatas"][i][j]["intent"]
            distance = results["distances"][i][j]

            print(f"\n{j + 1}. {neighbor}")
            print("Intent:", neighbor_intent)
            print("Cosine distance:", round(distance, 4))
