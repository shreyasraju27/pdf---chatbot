import os
import tempfile
import uuid
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA

load_dotenv()

st.set_page_config(page_title="PDF Chatbot", page_icon="📄")
st.title("📄 Chat with your PDFs")

api_key = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY", "")

if not api_key:
    st.error("No Google API key found. Add it to your .env file (local) or Streamlit secrets (deployed).")
    st.stop()

os.environ["GOOGLE_API_KEY"] = api_key

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "vectordb" not in st.session_state:
    st.session_state.vectordb = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Upload PDFs")
    uploaded_files = st.file_uploader(
        "Choose PDF files", type="pdf", accept_multiple_files=True
    )

    if st.button("Process PDFs") and uploaded_files:
        with st.spinner("Reading and indexing your PDFs..."):
            all_chunks = []
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, chunk_overlap=150
            )

            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                loader = PyPDFLoader(tmp_path)
                docs = loader.load()

                for doc in docs:
                    doc.metadata["source_file"] = uploaded_file.name

                chunks = splitter.split_documents(docs)
                all_chunks.extend(chunks)
                os.remove(tmp_path)

            embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
            st.session_state.vectordb = Chroma.from_documents(
                all_chunks,
                embeddings,
                collection_name=f"session_{st.session_state.session_id}",
            )
            st.session_state.messages = []

        st.success(f"Indexed {len(uploaded_files)} PDF(s). Ask away!")

    if st.session_state.vectordb is not None:
        if st.button("Clear session"):
            st.session_state.vectordb = None
            st.session_state.messages = []
            st.rerun()

if st.session_state.vectordb is None:
    st.info("Upload one or more PDFs in the sidebar and click 'Process PDFs' to start.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    query = st.chat_input("Ask a question about your PDFs")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.write(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                qa = RetrievalQA.from_chain_type(
                    llm=ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0),
                    retriever=st.session_state.vectordb.as_retriever(
                        search_kwargs={"k": 4}
                    ),
                    return_source_documents=True,
                )
                result = qa.invoke({"query": query})
                answer = result["result"]
                sources = result["source_documents"]

                st.write(answer)

                with st.expander("Sources"):
                    seen = set()
                    for doc in sources:
                        fname = doc.metadata.get("source_file", "unknown")
                        page = doc.metadata.get("page", "?")
                        key = (fname, page)
                        if key not in seen:
                            seen.add(key)
                            st.markdown(f"**{fname}**, page {page}")
                            st.caption(doc.page_content[:200] + "...")

        st.session_state.messages.append({"role": "assistant", "content": answer})