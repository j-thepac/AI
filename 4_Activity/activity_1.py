import os
from pypdf import PdfReader
from langchain_core import documents, tools, vectorstores
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.agents import create_agent

api_key = os.environ["GEMINI_API_KEY"]
path = "/home/deepak/Programming/AI/4_Activity/monkey_and_crocodile.pdf"
embeddings=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key)

def pdf_to_chunks(path):
    reader = PdfReader(path)
    pages=[]
    for page in reader.pages :
        pages.append(documents.Document(page_content=page.extract_text(), metadata={"source": Path(path).name}))
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(pages)
    return chunks 

def chunk_to_vec(chunks, embeddings):
    vector_store = vectorstores.InMemoryVectorStore(embeddings)
    vector_store.add_documents(documents=chunks, ids=[str(i) for i in range(len(chunks))])
    return vector_store

@tools.tool
def search_pdf(query: str) -> str:
    """Search the uploaded PDF in the in-memory vector store."""
    docs = vector_store.similarity_search(query, k=3)
    return "\n\n".join(doc.page_content for doc in docs)

if __name__=="__main__":
    chunks = pdf_to_chunks(path)
    vector_store = chunk_to_vec(chunks, embeddings)
    agent = create_agent(llm,[search_pdf],system_prompt="Call search_pdf and answer using context.",)
    response = agent.invoke({"messages": [{"role":"user","content":"Story about what"}]})
    print(response["messages"][-1].text)