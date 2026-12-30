from langchain_community.tools import DuckDuckGoSearchRun
tool = DuckDuckGoSearchRun()
print(tool.invoke("What is the capital of Karnataka"))