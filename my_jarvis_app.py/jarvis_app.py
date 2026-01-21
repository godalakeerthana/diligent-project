import streamlit as st
from langchain_community.llms import Ollama
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone
import tempfile
import os

# 1. Config & Sidebar
st.set_page_config(page_title="Jarvis", layout="wide")
st.sidebar.title("Jarvis Control Center")

# Replace with your key
PINECONE_API_KEY = "f5b79fae-76b3-4a67-b279-ae744e53ef90"
index_name = "jarvis-index"

# 2. Init Models
llm = Ollama(model="llama3")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(index_name)
vectorstore = PineconeVectorStore(index=index, embedding=embeddings)

# 3. Sidebar: Document Uploader (The "Knowledge" Part)
uploaded_file = st.sidebar.file_uploader("Upload a PDF for Jarvis to learn", type="pdf")

if uploaded_file:
    with st.sidebar.spinner("Jarvis is reading the document..."):
        # Save temp file to load it
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(uploaded_file.getbuffer())
            file_path = tf.name
        
        # Load and Split
        loader = PyPDFLoader(file_path)
        data = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = text_splitter.split_documents(data)
        
        # Upload to Pinecone
        vectorstore.add_documents(chunks)
        st.sidebar.success("Knowledge added to memory!")
        os.remove(file_path)

# 4. Main Chat Interface
st.title("🤖 Jarvis: Enterprise AI")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # RAG: Retrieve context from Pinecone
        docs = vectorstore.similarity_search(prompt, k=3)
        context = "\n".join([d.page_content for d in docs])
        
        # Generate Answer
        full_prompt = f"Context: {context}\n\nQuestion: {prompt}"
        response = llm.invoke(full_prompt)
        st.markdown(response)
        
    st.session_state.messages.append({"role": "assistant", "content": response})
