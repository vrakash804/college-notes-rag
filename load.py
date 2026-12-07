
import unicodedata
from pathlib import Path
from pypdf import PdfReader


def load_pdfs():

    data_folder = Path(__file__).parent / "data"

    # Check if the data folder exists
    if not data_folder.is_dir():
        raise FileNotFoundError(
            "The data folder is missing. "
            "Create a data folder and add PDF documents."
        )

    # Find PDF documents
    pdf_files = sorted(data_folder.glob("*.pdf"))

    # Check if the folder contains PDFs
    if not pdf_files:
        raise ValueError(
            "No PDF documents found in the data folder. "
            "Please add academic PDF files."
        )

    documents = []

    # Extract text from PDFs
    for pdf in pdf_files:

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
                        "page": page_number
                    }
                })

    # Check if readable text was extracted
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
