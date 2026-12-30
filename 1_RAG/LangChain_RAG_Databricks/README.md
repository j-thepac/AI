# PDF RAG with DatabricksVectorSearch

## Install

```bash
pip install -r requirements.txt
```

## Configuration

```bash
export DATABRICKS_TOKEN="<personal-access-token>"
export GEMINI_API_KEY="<gemini-api-key>"
```

## Run

```bash
python databricks_store.py
python app.py
```

## Upload

PDFs are loaded with LangChain `PyPDFLoader` and split with `RecursiveCharacterTextSplitter` defaults.

```bash
curl -X POST http://localhost:5000/upload -F "file=@document.pdf"
```

## Query

```bash
curl -X POST http://localhost:5000/query -H "Content-Type: application/json" -d '{"question":"What is the document about?","top_k":3}'
```