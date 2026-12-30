
import os
import tempfile
from flask import Flask, request, jsonify
from google import genai
from databricks_langchain import DatabricksVectorSearch
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import databricks_store as store
app = Flask(__name__)

gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
model = "gemini-3.5-flash-lite"

vector_store = DatabricksVectorSearch(
    index_name=store.index,
    columns=["id","text","filename"],
    client_args={
        "workspace_url": f"https://{store.host}",
        "personal_access_token": store.token,
    }
)


def pdf_to_rows(file):
    with tempfile.TemporaryDirectory() as temp_dir:
        pdf_path = os.path.join(temp_dir, "upload.pdf")
        file.save(pdf_path)
        pdf = PyPDFLoader(pdf_path).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(pdf)

    return [
        (f"{file.filename}:{i}", chunk.page_content, file.filename)
        for i, chunk in enumerate(chunks)
    ]

"""
curl -X POST http://localhost:5000/upload \
  -F "file=@/home/deepak/Programming/AI/RAG/documents/monkey_and_crocodile.pdf"
"""
@app.post("/upload")
def upload():
    file = request.files.get("file")
    if store.source_exists(file.filename):return jsonify(error="This PDF already exists"), 409
    rows = pdf_to_rows(file)
    store.add(rows)
    return jsonify(source=file.filename, chunks=len(rows)), 201

"""
curl --request POST --url http://localhost:5000/query \
  --header 'Content-Type: application/json' \
  --data '{"question":"what is your source for lion story"}'
"""
@app.post("/query")
def query():
    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()
    top_k = 3
    documents = vector_store.similarity_search(question, k=top_k)
    context = "\n\n".join(doc.page_content for doc in documents)
    response = gemini.models.generate_content(
        model=model,contents=f"Context:\n{context}\n\nQuestion: {question}"
    )
    sources = list(dict.fromkeys(
        doc.metadata.get("filename")
        for doc in documents
        if doc.metadata.get("filename")
    ))

    return jsonify(answer=response.text, sources=sources)


if __name__ == "__main__":
    store.setup()
    app.run(host="0.0.0.0", port=5000)
