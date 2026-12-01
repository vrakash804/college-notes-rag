
from pathlib import Path
from pypdf import PdfReader

data_folder = Path(__file__).parent / "data"
pdf_files = list(data_folder.glob("*.pdf"))

if not pdf_files:
    print("No PDF files found.")

for pdf in pdf_files:
    reader = PdfReader(pdf)

    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"

    print("File:", pdf.name)
    print("Number of pages:", len(reader.pages))
    print("First 200 characters:")
    print(text.strip()[:200] or "No readable text found.")
