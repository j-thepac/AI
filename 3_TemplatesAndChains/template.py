from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an AI assistant."),
    ("human", "What is the capital of {country}?")
])

llm = ChatGroq(model="openai/gpt-oss-120b")
response = llm.invoke(prompt.invoke({"country": "India"}))
print(response.content)