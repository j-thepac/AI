from langchain_experimental.tools import PythonREPLTool
tool = PythonREPLTool()
print(tool.invoke("print(10 + 20)"))