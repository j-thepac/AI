import json
import os

from databricks import sql
from flask import Flask, jsonify, request
from google import genai
from google.genai import types

app = Flask(__name__)
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY", ""))
model = "gemini-3.5-flash-lite"


def execute_sql(query: str):
    """Execute a read-only SQL query on the approved employee table c.s.t."""
    query = query.strip().rstrip(";")

    if not query.lower().startswith("select") or ";" in query:
        raise ValueError("Only single SELECT queries are allowed")
    if "c.s.t" not in query.lower():
        raise ValueError("Only table c.s.t is allowed")

    with sql.connect(
        server_hostname="dbc-ca14e64a-1c24.cloud.databricks.com",
        http_path="/sql/1.0/warehouses/fdb09c29eb46f72a",
        access_token=os.getenv("DATABRICKS_TOKEN"),
    ) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)
            columns = [column[0] for column in cursor.description]
            rows = [dict(zip(columns, row)) for row in cursor.fetchmany(100)]

    return json.dumps(rows, default=str)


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
        config=types.GenerateContentConfig(tools=[execute_sql], temperature=0),
    )
    return response.text


@app.post("/query")
def query():
    question = request.json["question"]
    try:
        return jsonify(answer=ask_gemini(question))
    except Exception as error:
        return jsonify(error=str(error)), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
