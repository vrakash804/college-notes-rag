
import hashlib
import re
import unicodedata
from pathlib import Path
from pypdf import PdfReader


def clean_text(text):
    """
    Clean extracted PDF text while preserving
    meaningful academic content and structure.
    """

    if not text:
        return ""

    # Normalize Unicode ligatures
    text = unicodedata.normalize("NFKC", text)

    # Correct verified PDF extraction artifacts
    replacements = {
        "diƯerent": "different",
        "diƯerence": "difference",
        "diƯerences": "differences",
        "oƯer": "offer",
        "oƯers": "offers",
        "eƯect": "effect",
        "eƯective": "effective",
        "eƯiciency": "efficiency",
        "suƯicient": "sufficient",
        "\u00ad": "",
        "\u200b": "",
        "\ufeff": "",
        "\u00a0": " "
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Repair known broken words
    word_patterns = {
        r"\bpercep-\s*\n?\s*tron\b": "perceptron",
        r"\bneu-\s*\n?\s*ron\b": "neuron",
        r"\bnet-\s*\n?\s*work\b": "network",
        r"\bneuralnetwork\b": "neural network",
        r"\blinearlyseparable\b": "linearly separable",
        r"\bisa neural network\b": "is a neural network",
        r"\bwithadjustable\b": "with adjustable",
        r"\bovercomethe\b": "overcome the"
    }

    for pattern, replacement in word_patterns.items():
        text = re.sub(pattern, replacement, text)

    # Normalize horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Remove whitespace around line breaks
    text = re.sub(r" *\n *", "\n", text)

    # Preserve paragraphs while removing excess blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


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
            raise ValueError(
                "Only PDF files are supported."
            )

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

    # Extract and clean PDF text
    for pdf in pdf_files:

        document_id = get_document_id(pdf)
        reader = PdfReader(pdf)

        for page_number, page in enumerate(
            reader.pages, start=1
        ):

            raw_text = page.extract_text() or ""

            text = clean_text(raw_text)

            if text:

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

        print("PDF text extraction completed.")
        print("Total readable pages:", len(documents))
        print("Metadata:", documents[0]["metadata"])

        print("\nFirst 500 cleaned characters:")
        print(documents[0]["text"][:500])

    except (FileNotFoundError, ValueError) as e:

        print(f"Setup error: {e}")
        raise SystemExit(1)
