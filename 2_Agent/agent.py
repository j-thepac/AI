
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
#ll.invoke()
agent = create_agent(llm, [captial ] ,
                     system_prompt="Call captial tool, then return answer with schema"
                     ,response_format=structured_output.ToolStrategy(sch))
response = agent.invoke({"messages":[{"role":"user","content":"Capital of India?"}]})
print(response["structured_response"])
# print(response["messages"][-1].content)
