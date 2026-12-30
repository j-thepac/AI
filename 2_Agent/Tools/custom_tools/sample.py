
from langchain_core.tools import tool
@tool
def add(a:int,b:int) -> str:
    """Take 2 int parameters and return str"""
    return str(a+b)

tools = [add]
print(add.invoke({"a":1,"b":2}))