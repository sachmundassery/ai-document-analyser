import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tempfile

load_dotenv()

# --- Page config ---
st.set_page_config(page_title="AI Document Analyser", page_icon="📄")
st.title("📄 AI Document Analyser")
st.caption("Upload multiple PDFs and ask questions — answers with citations!")

# --- Load models ---
@st.cache_resource
def load_llm():
    return ChatGroq(model="llama-3.1-8b-instant")

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# --- Process uploaded PDFs ---
def process_pdfs(uploaded_files):
    all_chunks = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()
        
        for page in pages:
            page.metadata["source"] = uploaded_file.name
        
        chunks = splitter.split_documents(pages)
        all_chunks.extend(chunks)
        os.unlink(tmp_path)
    
    return all_chunks

# --- Build vectorstore ---
def build_vectorstore(chunks):
    embeddings = load_embeddings()
    vectorstore = Chroma.from_documents(chunks, embeddings)
    return vectorstore

# --- Format docs with citations ---
def format_docs_with_citations(docs):
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", 0) + 1
        formatted.append(f"[Source: {source}, Page {page}]\n{doc.page_content}")
    return "\n\n".join(formatted)

# --- Build RAG chain ---
def build_chain(vectorstore):
    llm = load_llm()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    prompt = ChatPromptTemplate.from_template("""
You are a helpful document analysis assistant.
Answer the user's question using ONLY the context provided below.
Each context chunk has a source filename and page number — use these in your answer.

When answering:
- Always mention which document and page number your answer comes from
- Format citations as (Source: filename.pdf, Page X)
- If the answer is not found in the context, say exactly: "Sorry, this information is not available in the uploaded documents."
- Never make up information

Context:
{context}

Question: {question}

Answer:""")

    chain = (
        {
            "context": retriever | format_docs_with_citations,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

# --- Session state init ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "uploaded_names" not in st.session_state:
    st.session_state.uploaded_names = []

# --- Sidebar for PDF upload ---
with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload your PDFs",
        type="pdf",
        accept_multiple_files=True
    )

    if uploaded_files:
        new_names = [f.name for f in uploaded_files]
        if new_names != st.session_state.uploaded_names:
            with st.spinner("Processing PDFs..."):
                chunks = process_pdfs(uploaded_files)
                st.session_state.vectorstore = build_vectorstore(chunks)
                st.session_state.uploaded_names = new_names
                st.session_state.messages = []
            st.success(f"✅ {len(uploaded_files)} PDF(s) processed!")
            
    if st.session_state.uploaded_names:
        st.subheader("📋 Loaded Documents:")
        for name in st.session_state.uploaded_names:
            st.write(f"📄 {name}")

    if st.button("🗑️ Clear all"):
        st.session_state.vectorstore = None
        st.session_state.messages = []
        st.session_state.uploaded_names = []
        st.rerun()

# --- Main chat area ---
if not st.session_state.vectorstore:
    st.info("👈 Upload one or more PDFs from the sidebar to get started!")
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                chain = build_chain(st.session_state.vectorstore)
                answer = chain.invoke(prompt)
                st.write(answer)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })