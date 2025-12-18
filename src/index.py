# embeddings + FAISS


from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from ingest import load_pdfs, chunk_text


def build_faiss_index():
    print("Loading PDFs...")
    docs = load_pdfs("data/docs")

    print("Chunking documents...")
    chunks = chunk_text(docs)

    print(f"Total chunks: {len(chunks)}")

    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Building FAISS index...")
    vectorstore = FAISS.from_texts(chunks, embeddings)

    vectorstore.save_local("faiss_index")
    print("FAISS index saved to ./faiss_index")


if __name__ == "__main__":
    build_faiss_index()
