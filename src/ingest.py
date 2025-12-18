from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdfs(folder: str) -> list[str]:
    """
    Load all PDFs from a folder and extract text.
    """
    texts = []

    for pdf_path in Path(folder).glob("*.pdf"):
        reader = PdfReader(pdf_path)
        full_text = ""

        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                full_text += extracted + "\n"

        texts.append(full_text)

    return texts


def chunk_text(texts: list[str]) -> list[str]:
    """
    Split documents into overlapping chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = []
    for text in texts:
        chunks.extend(splitter.split_text(text))

    return chunks


if __name__ == "__main__":
    docs = load_pdfs("data/docs")
    chunks = chunk_text(docs)

    print(f"Loaded documents: {len(docs)}")
    print(f"Total chunks: {len(chunks)}")
    print("Sample chunk:\n")
    print(chunks[0][:500])
