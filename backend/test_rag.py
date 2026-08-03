from pathlib import Path
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

FAISS_PATH = BASE_DIR / "faiss_index"

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vectorstore = FAISS.load_local(
    str(FAISS_PATH),
    embeddings,
    allow_dangerous_deserialization=True
)

question = input("Ask your question: ")

docs = vectorstore.similarity_search(question, k=3)

context = "\n\n".join(doc.page_content for doc in docs)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

prompt = f"""
You are a helpful assistant.

Answer only from the given context.

Context:
{context}

Question:
{question}
"""

response = llm.invoke(prompt)

print("\n\n========== ANSWER ==========\n")
print(response.content)