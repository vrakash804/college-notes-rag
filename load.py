import unicodedata
from pathlib import Path
from pypdf import PdfReader


def load_pdfs():
    data_folder = Path(__file__).parent / "data"
    documents = []

    for pdf in sorted(data_folder.glob("*.pdf")):
        reader = PdfReader(pdf)

        for page_number, page in enumerate(reader.pages, start=1):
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

    return documents


if __name__ == "__main__":
    documents = load_pdfs()

    print("Total readable pages:", len(documents))

    if documents:
        print("Metadata:", documents[0]["metadata"])
        print("First 200 characters:")
        print(documents[0]["text"][:200])
    else:
        print("No readable PDF text found.")
