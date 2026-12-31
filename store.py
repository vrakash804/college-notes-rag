
import chromadb
from pathlib import Path
from collections import defaultdict

from embed import create_embeddings
from load import get_document_id


def get_collection():

    db_path = Path(__file__).parent / "chroma_db"

    client = chromadb.PersistentClient(
        path=str(db_path)
    )

    return client.get_or_create_collection(
        name="notes"
    )


def is_document_indexed(document_id):

    collection = get_collection()

    result = collection.get(
        where={"document_id": document_id},
        limit=1
    )

    return bool(result["ids"])


def store_vectors(pdf_path=None):

    collection = get_collection()

    data_folder = Path(__file__).parent / "data"

    # Select individual PDF or all PDFs
    if pdf_path is not None:
        pdf_files = [Path(pdf_path)]
    else:
        pdf_files = sorted(data_folder.glob("*.pdf"))

    if not pdf_files:
        raise ValueError("No PDF documents found.")

    total_added = 0
    total_skipped = 0

    for pdf in pdf_files:

        document_id = get_document_id(pdf)

        # Skip already indexed documents
        if is_document_indexed(document_id):

            print(f"Already indexed: {pdf.name}")

            total_skipped += 1
            continue

        # Generate embeddings for this PDF only
        chunks, embeddings = create_embeddings(pdf)

        if not chunks:
            raise ValueError("No text chunks generated.")

        chunk_counts = defaultdict(int)

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:

            metadata = chunk.metadata.copy()

            doc_id = metadata["document_id"]

            chunk_index = chunk_counts[doc_id]

            chunk_id = f"{doc_id}_chunk_{chunk_index}"

            chunk_counts[doc_id] += 1

            metadata["chunk_index"] = chunk_index

            ids.append(chunk_id)
            documents.append(chunk.page_content)
            metadatas.append(metadata)

        # Store document chunks
        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        total_added += len(chunks)

        print("=" * 60)
        print("Indexed PDF:", pdf.name)
        print("Chunks added:", len(chunks))
        print("Vector dimensions:", embeddings.shape[1])
        print("=" * 60)

    print("New chunks added:", total_added)
    print("Duplicate PDFs skipped:", total_skipped)
    print("Total stored records:", collection.count())
    print("Indexing completed successfully!")

    return total_added


if __name__ == "__main__":

    try:

        store_vectors()

    except (FileNotFoundError, ValueError) as e:

        print(f"Setup error: {e}")
        raise SystemExit(1)

    except Exception as e:

        print("Database indexing failed.")
        print("Error type:", type(e).__name__)
        print("Error details:", str(e))
        raise SystemExit(1)
