
from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdfs


def create_chunks():
    documents = load_pdfs()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len
    )

    chunks = splitter.create_documents(
        texts=[doc["text"] for doc in documents],
        metadatas=[doc["metadata"] for doc in documents]
    )

    return chunks


if __name__ == "__main__":
    chunks = create_chunks()

    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(chunks[:3], start=1):
        print("=" * 60)
        print("Chunk:", i)
        print("Metadata:", chunk.metadata)
        print("Character count:", len(chunk.page_content))
        print("Text:")
        print(chunk.page_content)
        print("=" * 60)
