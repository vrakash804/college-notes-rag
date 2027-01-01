
from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdfs


DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


def create_chunks(
    pdf_path=None,
    chunk_size=DEFAULT_CHUNK_SIZE,
    chunk_overlap=DEFAULT_CHUNK_OVERLAP
):

    # Validate chunk configuration
    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be greater than zero."
        )

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative "
            "and smaller than chunk size."
        )

    # Load cleaned PDF documents
    documents = load_pdfs(pdf_path)

    # Configure recursive text splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            " ",
            ""
        ]
    )

    # Create chunks while preserving metadata
    chunks = splitter.create_documents(
        texts=[doc["text"] for doc in documents],
        metadatas=[
            doc["metadata"] for doc in documents
        ]
    )

    if not chunks:
        raise ValueError(
            "No text chunks generated."
        )

    return chunks


if __name__ == "__main__":

    chunks = create_chunks()

    print("Chunk size:", DEFAULT_CHUNK_SIZE)
    print("Chunk overlap:", DEFAULT_CHUNK_OVERLAP)
    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(
        chunks[:3], start=1
    ):

        print("=" * 60)
        print("Chunk:", i)
        print("Metadata:", chunk.metadata)
        print(
            "Character count:",
            len(chunk.page_content)
        )
        print("Text:")
        print(chunk.page_content)
        print("=" * 60)
