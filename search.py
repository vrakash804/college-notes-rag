
import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer


# Connect to the existing database
db_path = Path(__file__).parent / "chroma_db"

client = chromadb.PersistentClient(
    path=str(db_path)
)

collection = client.get_collection(
    name="notes"
)

# Load the cached embedding model
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)


def search_notes(question, top_k=3, verbose=True):

    if collection.count() == 0:
        if verbose:
            print("Database is empty. Run store.py first.")
        return None

    # Convert question into an embedding
    query_embedding = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    # Retrieve relevant chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    # Print results only when verbose is enabled
    if verbose:

        print("\nQuestion:", question)

        for i, text in enumerate(results["documents"][0]):

            metadata = results["metadatas"][0][i]
            distance = results["distances"][0][i]

            print("=" * 60)
            print("Result:", i + 1)
            print("Filename:", metadata["filename"])
            print("Page:", metadata["page"])
            print("Distance:", round(distance, 4))
            print("Text:")
            print(text)

        print("=" * 60)

    return results


if __name__ == "__main__":

    print("College Notes Semantic Search")
    print("Stored chunks:", collection.count())
    print("Type 'exit', 'stop' or 'quit' to close.")

    while True:

        question = input("\nEnter your question: ").strip()

        if question.lower() in ["exit", "stop", "quit"]:
            print("Search closed.")
            break

        if not question:
            print("Please enter a question.")
            continue

        search_notes(question)
