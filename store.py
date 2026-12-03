
import chromadb
from pathlib import Path
from embed import create_embeddings


def store_vectors():
    # Reuse Day 2 and Day 3 code
    chunks, embeddings = create_embeddings()

    # Create a persistent database
    db_path = Path(__file__).parent / "chroma_db"

    client = chromadb.PersistentClient(
        path=str(db_path)
    )

    # Create or open the notes collection
    collection = client.get_or_create_collection(
        name="notes"
    )

    # Prepare unique IDs
    ids = [
        f"chunk_{i}" for i in range(len(chunks))
    ]

    # Extract text and metadata
    documents = [
        chunk.page_content for chunk in chunks
    ]

    metadatas = [
        chunk.metadata for chunk in chunks
    ]

    # Store vectors, text and metadata
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    print("=" * 60)
    print("Database:", db_path)
    print("Collection:", collection.name)
    print("Chunks processed:", len(chunks))
    print("Stored records:", collection.count())
    print("Vector dimensions:", embeddings.shape[1])
    print("Vectors stored successfully!")
    print("=" * 60)


if __name__ == "__main__":
    store_vectors()
