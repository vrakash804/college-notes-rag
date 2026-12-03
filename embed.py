
from sentence_transformers import SentenceTransformer
from chunk import create_chunks


def create_embeddings():
    # Reuse chunks from Day 2
    chunks = create_chunks()

    if not chunks:
        raise ValueError("No text chunks found.")

    # Load the embedding model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Extract text from each chunk
    texts = [chunk.page_content for chunk in chunks]

    # Convert text into numerical vectors
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    return chunks, embeddings


if __name__ == "__main__":
    chunks, embeddings = create_embeddings()

    print("=" * 60)
    print("Total chunks:", len(chunks))
    print("Total embeddings:", len(embeddings))
    print("Embedding dimensions:", embeddings.shape[1])
    print("Embedding shape:", embeddings.shape)

    print("=" * 60)
    print("Sample chunk:")
    print(chunks[0].page_content)

    print("Metadata:", chunks[0].metadata)

    print("First 10 values of embedding:")
    print(embeddings[0][:10])

    print("=" * 60)
    print("Embedding generation successful!")
