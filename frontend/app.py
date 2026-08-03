import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv()

st.set_page_config(
    page_title="🌾 Farmer AI Assistant",
    page_icon="🌾",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
FAISS_PATH = BASE_DIR / "faiss_index"

# ---------------- SIDEBAR ---------------- #

with st.sidebar:

    st.title("🌾 Farmer AI Assistant")

    st.markdown("---")

    st.success("✅ Vector Database Ready")

    st.info("""
**Built Using**

- 🤖 GPT-4o-mini
- 🔗 LangChain
- 📚 FAISS
- ⚡ Streamlit
- 🚀 OpenAI
""")

    st.markdown("---")

    st.write("### 📊 Project Stats")

    st.metric("PDF Pages", "273")

    st.metric("Chunks", "656")

    st.metric("Status", "Ready")

# ---------------- MAIN PAGE ---------------- #

st.title("🌾 Farmer Schemes RAG Chatbot")

st.markdown(
"""
Ask questions about **Tamil Nadu Government Farmer Schemes**.

Examples:

- PM Kisan
- Crop Insurance
- Women Farmer Schemes
- Agriculture Subsidies
"""
)

st.divider()

question = st.text_input(
    "💬 Ask your question",
    placeholder="Example: What is PM Kisan Scheme?"
)

if st.button("🔍 Get Answer", use_container_width=True):

    if question.strip() == "":
        st.warning("Please enter a question.")
        st.stop()

    with st.spinner("Searching Government Schemes..."):

        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small"
        )

        vectorstore = FAISS.load_local(
            str(FAISS_PATH),
            embeddings,
            allow_dangerous_deserialization=True
        )

        docs = vectorstore.similarity_search(
            question,
            k=3
        )

        context = "\n\n".join(
            doc.page_content for doc in docs
        )

        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0
        )

        prompt = f"""
You are an AI Assistant for Tamil Nadu Government Farmer Schemes.

Answer ONLY using the given context.

Context:
{context}

Question:
{question}
"""

        response = llm.invoke(prompt)

    st.success("✅ Answer Generated Successfully")

    st.markdown("## 🌾 Answer")

    st.write(response.content)

    with st.expander("📄 Retrieved Context"):

        st.write(context)

st.divider()

st.caption("Made with ❤️ using LangChain + OpenAI + FAISS + Streamlit")