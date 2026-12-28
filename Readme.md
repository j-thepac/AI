# AI
## Basic  
1) Notice LLM predicts result word by word 
2) Embeddings/Vector : Word converted into 1d matric or List of numbers Eg: Wordtovec
3) String     >  token      > TokenID > [StaticEmbedding ,Position]  
Eg:"i love u" > [i,love,u ] > [1,2,3] > [[2.5, 0], [8, 1], [0.2, 2]]
4) Vectors = Embdeddings 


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
1. RAG = PDF + Vector DB + LLM 
2. Vector Database
    - Data is divided into chunks > Vectors > Stored as Vectors / Embeddings 
    - Fuzzy search = Semantic / Similarity Search / Cosine Similarity 
    -  Distance Formula d=sqrt((x2-x1)^2 + (y2-y1)^2)
    - Overcome context window limitations of LLM 
    - Can be used to perform Pre-Processing before LLM
    - Table Schema  2 Columns = Text Chunk , Embeddings
```
%pip install databricks-vectorsearch

from databricks.vector_search.client import VectorSearchClient
CREATE  TABLE c.s.t2 AS
SELECT *, CONCAT('emp:',name
                ,',sal:',CAST(sal AS STRING)
                ,',dept:',dept
                ,',date:',CAST(dt AS STRING) )T
FROM c.s.t2;

vsc = VectorSearchClient()
ep = "endpoint"
vsc.create_endpoint(name=endpoint_name,endpoint_type="STANDARD")
index = vsc.create_delta_sync_index(
    endpoint_name=ep,
    source_table_name="c.s.t",
    index_name="c.s.employee_index",
    pipeline_type="TRIGGERED",
    primary_key="id",
    embedding_source_column="content",
    embedding_model_endpoint_name="databricks-qwen3-embedding-0-6b"
)

results = index.similarity_search(query_text="highest salaries",
    columns=["id", "name", "sal", "dept", "dt"],
    num_results=5
)

display(results)
```

## LANG Chain
```
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

def pdf_to_chunks(pdf_path):
    pages = PyPDFLoader(pdf_path).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=100,chunk_overlap=20)\
            .split_documents(pages)
    return chunks

def chunks_vectorEmbedding(chunks):
    embed_fn = OpenAIEmbeddings(model="text-embedding-3-small")
    Chroma.from_documents(documents=chunks, embedding=embed_fn, persist_directory="./chroma_db")
    chroma_db_con = Chroma(persist_directory="./chroma_db",embedding_function=embed_fn)
    return chroma_db_con

if __name__ == "__main__":
    user_query = input("Enter your query: ")
    chunks = pdf_to_chunks("myfile.pdf")
    chroma_db_con = chunks_vectorEmbedding(chunks)
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    rel_chunks = chroma_db_con.similarity_search(user_query, k=3)
    context = "\n\n".join(chunk.page_content for chunk in rel_chunks)
    response = llm.invoke( f"Question:{user_query}\n, Context:\n{context}\n")
    print(response.content)
```