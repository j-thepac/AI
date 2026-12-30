

from langchain_groq import ChatGroq
llm = ChatGroq(model="openai/gpt-oss-120b",timeout=30,max_retries=1)
print(llm.invoke("Capital of India?").content)