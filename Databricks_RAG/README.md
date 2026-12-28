Build a Text-to-SQL Agent with Gemini and Databricks
Goal
Allow a user to ask a question in natural language, have Gemini generate
SQL, execute it in Databricks, and return the results.
Architecture
User asks a question
        |
        v
Gemini understands the question and generates SQL
        |
        v
Function calling -> execute_sql()
        |
        v
Databricks SQL Warehouse executes SQL
        |
        v
Gemini converts results into a natural-language answer
Step 1. Install dependencies
pip install google-genai databricks-sql-connector flask
Step 2. Configure the Databricks connection
From your Databricks SQL Warehouse, get the Server hostname and
HTTP Path.

Set these environment variables:
export GEMINI_API_KEY="your_gemini_key"
export DATABRICKS_SERVER_HOSTNAME="your-workspace.cloud.databricks.com"
export DATABRICKS_HTTP_PATH="/sql/1.0/warehouses/your-warehouse-id"
export DATABRICKS_TOKEN="your_databricks_token"
The Databricks SQL Connector lets an external Python application execute
queries on a Databricks SQL Warehouse.
Step 3. Create the SQL execution function
Gemini will be allowed to call this function.
import os
import json
from databricks import sql

def execute_sql(query: str):
    """Execute a read-only SQL query on the approved employee table."""

    query = query.strip().rstrip(";")

    if not query.lower().startswith("select") or ";" in query:
        raise ValueError("Only single SELECT queries are allowed")

    if "c.s.t" not in query.lower():
        raise ValueError("Only table c.s.t is allowed")

    with sql.connect(
        server_hostname=os.getenv("DATABRICKS_SERVER_HOSTNAME"),
        http_path=os.getenv("DATABRICKS_HTTP_PATH"),
        access_token=os.getenv("DATABRICKS_TOKEN")
    ) as conn:
        with conn.cursor() as cursor:
            cursor.execute(query)
            columns = [col[0] for col in cursor.description]
            rows = [dict(zip(columns, row)) for row in cursor.fetchmany(100)]

    return json.dumps(rows, default=str)
Security note: This is a basic learning example, not a complete SQL
security validator. For production, enforce read-only permissions and
validate SQL statements and referenced tables properly.
Step 4. Connect Gemini using function calling
Expose execute_sql() as a tool that Gemini can call.
import os
from google import genai
from google.genai import types

gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
model = "gemini-3.5-flash-lite"

def ask_gemini(question):
    prompt = f"""
    You are a Databricks data analyst.

    Table: c.s.t

    Generate SQL to answer the user's question.
    Use execute_sql to run the query.
    Only perform SELECT queries.
    Never modify data.
    Explain the results clearly.

    User question: {question}
    """

    response = gemini.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[execute_sql],
            temperature=0
        )
    )

    return response.text
What happens:
- tools=[execute_sql] exposes the Python function to Gemini.
- Gemini decides when to call it.
- The SDK can automatically execute the function and send its result
  back to Gemini when automatic function calling is supported and
  enabled.
- Gemini generates the final answer.
Step 5. Connect it to Flask
Replace your existing /query endpoint with:
@app.post("/query")
def query():
    question = request.json["question"]
    answer = ask_gemini(question)
    return jsonify(answer=answer)
Test it
Send a POST request:
{
    "question": "Show the top 5 employees by salary"
}
Gemini may generate SQL similar to:
SELECT employee_name, salary
FROM c.s.t
ORDER BY salary DESC
LIMIT 5
Databricks executes the query, and Gemini explains the returned results.
What you have built
This is a Text-to-SQL Agent made up of three components:

  Component          Responsibility
  Gemini             Understands questions and generates SQL
Function calling   Invokes your Python function
Databricks SQL     Executes SQL and returns data

Important: Give the Databricks identity used by your application
only the necessary SELECT permissions on approved tables. The SQL
validation shown above is only a starting point.
Official references
- Gemini function
  calling
- Databricks SQL Connector for
  Python