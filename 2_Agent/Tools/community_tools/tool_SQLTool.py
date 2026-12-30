from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool
from langchain_community.utilities import SQLDatabase

db = SQLDatabase.from_uri("sqlite:///test.db")
tool = QuerySQLDatabaseTool(db=db)
print(tool.invoke("SELECT * FROM users"))