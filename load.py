
import hashlib
import unicodedata
from pathlib import Path
from pypdf import PdfReader


def get_document_id(pdf_path):
    return hashlib.sha256(
        Path(pdf_path).read_bytes()
    ).hexdigest()


def load_pdfs(pdf_path=None):

    data_folder = Path(__file__).parent / "data"

    # Load a specific PDF
    if pdf_path is not None:

        pdf_path = Path(pdf_path)

        if not pdf_path.is_file():
            raise FileNotFoundError(
                f"PDF not found: {pdf_path}"
            )

        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError("Only PDF files are supported.")

        pdf_files = [pdf_path]

    # Load all PDFs
    else:

        if not data_folder.is_dir():
            raise FileNotFoundError(
                "The data folder is missing."
            )

        pdf_files = sorted(data_folder.glob("*.pdf"))

        if not pdf_files:
            raise ValueError(
                "No PDF documents found in the data folder."
            )

    documents = []

    # Extract text from PDFs
    for pdf in pdf_files:

        document_id = get_document_id(pdf)
        reader = PdfReader(pdf)

        for page_number, page in enumerate(
            reader.pages, start=1
        ):

            text = page.extract_text() or ""
            text = unicodedata.normalize("NFKC", text)

            if text.strip():

                documents.append({
                    "text": text,
                    "metadata": {
                        "filename": pdf.name,
                        "page": page_number,
                        "document_id": document_id
                    }
                })

    if not documents:
        raise ValueError(
            "No readable PDF text found. "
            "The documents may contain scanned images."
        )

    return documents


if __name__ == "__main__":

    try:

        documents = load_pdfs()

        print("Total readable pages:", len(documents))
        print("Metadata:", documents[0]["metadata"])
        print("First 200 characters:")
        print(documents[0]["text"][:200])

    except (FileNotFoundError, ValueError) as e:

        print(f"Setup error: {e}")
        raise SystemExit(1)
