from fastapi import FastAPI
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

load_dotenv()

app = FastAPI(
    title="Farmer Schemes RAG API",
    version="1.0"
)

BASE_DIR = Path(__file__).resolve().parent.parent

PDF_PATH = BASE_DIR / "data" / "farmer_schemes.pdf"

FAISS_PATH = BASE_DIR / "faiss_index"


@app.get("/")
def home():
    return {
        "message": "Farmer Schemes RAG API Running"
    }


@app.get("/load-pdf")
def load_pdf():

    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    return {
        "pages": len(documents)
    }


@app.get("/chunk-pdf")
def chunk_pdf():

    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    return {
        "pages": len(documents),
        "chunks": len(chunks)
    }


@app.get("/create-vector-db")
def create_vector_db():

    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    vectorstore.save_local(str(FAISS_PATH))

    return {
        "status": "Vector Database Created Successfully",
        "chunks": len(chunks)
    }
from pydantic import BaseModel


class QuestionRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_question(request: QuestionRequest):

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vectorstore = FAISS.load_local(
        str(FAISS_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    docs = vectorstore.similarity_search(
        request.question,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    prompt = f"""
You are a helpful assistant for Tamil Nadu Farmer Government Schemes.

Answer ONLY from the information below.

If the answer is not available in the document, say:

'I could not find that information in the uploaded government schemes document.'

Government Scheme Information:

{context}

Question:
{request.question}
"""

    response = llm.invoke(prompt)

    return {
        "question": request.question,
        "answer": response.content
    }