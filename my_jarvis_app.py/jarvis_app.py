import streamlit as st
from langchain_community.llms import Ollama
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from pinecone import Pinecone

# 1. Configuration
st.set_page_config(page_title="Jarvis", page_icon="🤖")
st.title("🤖 Jarvis: Enterprise AI")

# REPLACE with your real key from Step 1
PINECONE_API_KEY = "https://arvis-index-0rzrgc5.svc.aped-4627-b74a.pinecone.io" 
index_name = "jarvis-index"

# 2. Initialize Brain (Ollama) & Memory (Pinecone)
llm = Ollama(model="llama3")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
pc = Pinecone(api_key=PINECONE_API_KEY)
vectorstore = PineconeVectorStore(index=pc.Index(index_name), embedding=embeddings)

# 3. Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask Jarvis..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # RAG Logic: Search memory before answering
    with st.chat_message("assistant"):
        # Find relevant documents in Pinecone
        docs = vectorstore.similarity_search(prompt, k=2)
        context = "\n".join([d.page_content for d in docs])
        
        # Combine context with user question
        full_prompt = f"Use this info: {context}\n\nQuestion: {prompt}"
        response = llm.invoke(full_prompt)
        st.markdown(response)
    
    st.session_state.messages.append({"role": "assistant", "content": response})
