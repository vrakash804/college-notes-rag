
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from chunk import create_chunks


@lru_cache(maxsize=1)
def get_embedding_model():

    return SentenceTransformer("all-MiniLM-L6-v2")


def create_embeddings(pdf_path=None):

    # Load chunks from all PDFs or a specific PDF
    chunks = create_chunks(pdf_path)

    if not chunks:
        raise ValueError("No text chunks found.")

    # Load or reuse the embedding model
    model = get_embedding_model()

    # Extract text from each chunk
    texts = [chunk.page_content for chunk in chunks]

    # Generate embeddings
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
