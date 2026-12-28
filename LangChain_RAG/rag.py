import os
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

def pdf_to_chunks(pdf_path):
    pdf = PdfReader(pdf_path)
    pages=[]
    for page in pdf.pages: 
        pages.append(Document(page_content=page.extract_text() , metadata={"source": str(pdf_path)}))
    return RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(pages)

def create_vector_store(chunks):
    db = Chroma(persist_directory=str(Path(__file__).resolve().parent / "chroma_db_gemini")
                , embedding_function=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key))
    source = chunks[0].metadata["source"]
    existing = db.get(where={"source": source}, limit=1)
    if not existing["ids"]:db.add_documents(chunks)
    return db

def search_query(db, query):
    search_res = db.similarity_search(query, k=3)
    context = "\n\n".join(chunk.page_content for chunk in search_res)
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0, google_api_key=api_key)
    return llm.invoke(f"Context:\n{context}\n\nQuestion: {query}")

if __name__ == "__main__":
    api_key = os.getenv("GEMINI_API_KEY")
    pdf_path = Path(__file__).resolve().parents[1] / "documents" / "the_lion_and_the_mouse.pdf"
    chunks = pdf_to_chunks(pdf_path)
    db = create_vector_store(chunks)
    print(search_query(db,"how many animals in story").content)