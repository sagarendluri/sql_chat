from dotenv import load_dotenv
import os
### langpass
from langchain_community.utilities import SQLDatabase
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# --- Load environment variables ---
load_dotenv(".env")
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# --- DB URI (choose one) ---
# sqlite_uri = "sqlite:////Users/hemasagarendluri1996/chat-with-sql-database/Chinook.db"
mysql_uri = "mysql+mysqlconnector://root:langpass@localhost:3306/chinook"

# Use SQLite for now
db = SQLDatabase.from_uri(mysql_uri)

# --- PROMPTS ---
# Step 1: Generate SQL
prompt_sql = ChatPromptTemplate.from_template(
    """You are an expert SQL assistant.
Schema:
{schema}

Question: {question}

IMPORTANT RULES:
- Only output a valid SQL query.
- Do NOT include explanations, comments, or markdown fences.
- Output must be directly executable SQL.

SQL Query:"""
)

# Step 2: Natural language answer
prompt_response = ChatPromptTemplate.from_template(
    """You are an assistant that explains SQL results in plain English.

Schema: {schema}
Question: {question}
SQL Query: {query}
SQL Response: {response}

Answer:"""
)

# --- HELPERS ---
def get_schema(_):
    schema = db.get_table_info()
    print("\n📊 Database Schema:\n", schema, "\n")
    return db.get_table_info()

def run_query(sql: str):
    try:
        return db.run(sql)
    except Exception as e:
        return f"SQL execution error: {e}"

# --- LLM ---
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# --- CHAINS ---
# Step 1: SQL generator
sql_generator = (
    RunnablePassthrough.assign(schema=get_schema)
    | prompt_sql
    | llm.bind(stop=[";"])  # stop after semicolon to keep query clean
    | StrOutputParser()
)

# Step 2 & 3: Execute query and get natural language answer
full_chain = (
    RunnablePassthrough.assign(query=sql_generator)
    .assign(
        schema=get_schema,
        response=lambda vars: run_query(vars["query"]),
    ) | prompt_response | llm | StrOutputParser()
)

# --- TEST ---
user_question = "how many album are there in the database?"
result = full_chain.invoke({"question": user_question})

# Debug prints
# print("🔎 Generated SQL:", sql_generator.invoke({"question": user_question}))
print("📝 Final Answer:", result)
