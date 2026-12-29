
import os
from datetime import timedelta
import databricks.sql
from databricks.ai_search.client import VectorSearchClient

host = os.getenv("DATABRICKS_HOST", "dbc-ca14e64a-1c24.cloud.databricks.com")
warehouse = os.getenv("DATABRICKS_HTTP_PATH", "/sql/1.0/warehouses/fdb09c29eb46f72a")
endpoint = os.getenv("DATABRICKS_VS_ENDPOINT", "bde55f9a-b183-4654-baac-ea0b1375b674")
table = os.getenv("DATABRICKS_SOURCE_TABLE", "rag_catalog.rag_schema.pdf_chunks")
index = os.getenv("DATABRICKS_INDEX_NAME", "rag_catalog.rag_schema.pdf_chunks_index")
token = os.environ["DATABRICKS_TOKEN"]

client = VectorSearchClient(workspace_url=f"https://{host}", personal_access_token=token)
db = databricks.sql.connect(server_hostname=host, http_path=warehouse, access_token=token)

def setup():
    cursor = db.cursor()
    cursor.execute("CREATE CATALOG IF NOT EXISTS rag_catalog")
    cursor.execute("CREATE SCHEMA IF NOT EXISTS rag_catalog.rag_schema")
    cursor.execute(f""" CREATE TABLE IF NOT EXISTS {table} (
                            id STRING NOT NULL,
                            text STRING NOT NULL,
                            filename STRING NOT NULL)
                    USING DELTA TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
                    """)
    try:
        client.create_endpoint(name=endpoint, endpoint_type="STANDARD")
    except Exception:  pass
    try:
        client.create_delta_sync_index(
            endpoint_name=endpoint,
            source_table_name=table,
            index_name=index,
            pipeline_type="TRIGGERED",
            primary_key="id",
            embedding_source_column="text",
            embedding_model_endpoint_name="databricks-bge-large-en"
        )
    except Exception: pass
    sync_index_table()

def sync_index_table():
    vector_index = client.get_index(endpoint, index)
    vector_index.wait_until_ready(timeout=timedelta(minutes=5))
    vector_index.sync()
    vector_index.wait_until_ready(timeout=timedelta(minutes=5), wait_for_updates=True)

def add(rows):
    db.cursor().executemany(f"INSERT INTO {table} (id, text, filename) VALUES (?, ?, ?)", rows )
    sync_index_table()

def source_exists(filename):
    cursor = db.cursor()
    cursor.execute(f"SELECT 1 FROM {table} WHERE filename = ? LIMIT 1", (filename,))
    return cursor.fetchone() is not None


if __name__ == "__main__":
    # setup()
    sync_index_table()
