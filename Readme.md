# AI
## Activity 
### 1. Activity
Assume : PDF already exists
1. Create RAG using langchain
2. Create Agent and tool to answer Questions 
```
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
```
### 2. Activity : Repeat above in Databricks

## Basic  
1) Notice LLM predicts result word by word 
2) Embeddings/Vector : Word converted into 1d matric or List of numbers Eg: Wordtovec
3) String     >  token      > TokenID > [StaticEmbedding ,Position]  
```
Eg:"i love u" > [i,love,u ] > [1,2,3] > [[2.5, 0], [8, 1], [0.2, 2]]
```
4) Vectors = Embdeddings 
5) Langchain similar to Terraform in AI . Provides wrapper across AI platforms

## Transformer (LLM)
Prompt: i love u 
```
iteration 1: Me i love u 
iteration 2: Me too i love u 
iteration 3: Me too      # Result
``` 
1. Transformer = Encoder and Decoder 
2. Uses Attention to guess the next word
3. Uses Masked Self Attention : 
```Eg: [[2.5, 0], [8, 1], [0.2, 2]] 
2.5
9+2.5= 11.5
2.2+11.5= 13.7 ---> Performs iteration 1--> Me i love u
```
## RAG (Retrievel Augmented Generation)
1. RAG = PDF > Embedding > Vector DB > LLM 
2. Vector Database
    - Data is divided into chunks > Vectors > Stored as Vectors / Embeddings 
    - Fuzzy search = Semantic / Similarity Search / Cosine Similarity 
    -  Distance Formula d=sqrt((x2-x1)^2 + (y2-y1)^2)
    - Overcome context window limitations of LLM 
    - Can be used to perform Pre-Processing before LLM
    - Table Schema  2 Columns = Text Chunk , Embeddings

## LANG Chain (RAG)
1. LangChain is a framework for LLM applications. 
2. It provides components to connect LLMs, tools, prompts, data sources and agents.
3. Similar to Terraform's provider model
4. Langchain for Databricks - https://docs.langchain.com/oss/python/integrations/providers/databricks 

```
from langchain_core.vectorstores import InMemoryVectorStore
vector_store = InMemoryVectorStore(embedding=SomeEmbeddingModel())
vector_store.add_documents(documents=[doc1, doc2], ids=["id1", "id2"])
vector_store.delete(ids=["id1"])
vector_store.similarity_search("query",k=3,filter={"source": "tweets"})

```

```
from langchain_groq import ChatGroq
llm = ChatGroq(model="openai/gpt-oss-120b",timeout=30,max_retries=1)
print(llm.invoke("Capital of India?").content)
```

## Tools [https://docs.langchain.com/oss/python/integrations/providers/overview]
1. Tool is standalone does not nee llm to run. 
2. There is 2 Types : 
- Community Tools
```
        from langchain_experimental.tools import PythonREPLTool
        tool = PythonREPLTool()
        print(tool.invoke("print(10 + 20)"))
```
- Custom Tools = @tool + Bind
```
from langchain_core.tools import tool
@tool
def add(a:int,b:int) -> str:
    """Take 2 int parameters and return str"""
    return str(a+b)

tools = [add]
print(add.invoke({"a":1,"b":2}))
```

## Agent
```
USER ─> LLM ─> RESULT
        ⇅
        AGENT
        |
        v
    Tool1,Tool2
```

1. LLM decides which tool to run based on Doc String and internal Knowledge
2. Asks Agent to run tool and provide Result to LLM
3. LLM generate final result from tool result and inference 

```
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent, structured_output
from pydantic import BaseModel

@tool
def captial() -> str:
    """Capital of India """
    return 'MY Delhi'

class sch(BaseModel):
    query:str 
    answer:str 
    tokens_used:int

llm = ChatGroq(model="openai/gpt-oss-120b",timeout=30,max_retries=1)
agent = create_agent(llm, [captial ] ,
                     system_prompt="Call captial tool first, then return exact answer "
                     ,response_format=structured_output.ToolStrategy(sch))
response = agent.invoke({"messages":[{"role":"user","content":"Capital of India?"}]})
print(response["structured_response"])
```
## Template and Chain
```
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant."),
    ("human", "What is the capital of {country}?")
])
llm = ChatGroq(model="openai/gpt-oss-120b")
response = (prompt | llm).invoke({"country": "India"})
print(response.content)
```
