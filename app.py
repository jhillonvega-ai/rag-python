import os
from dotenv import load_dotenv
import streamlit as st
from llama_index.core import VectorStoreIndex
from llama_index.core.settings import Settings
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
CHROMA_PATH = "./storage"
COLLECTION_NAME = "sistema-trabajo"

@st.cache_resource
def load_index():
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")
    llm = Groq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)
    Settings.llm = llm
    Settings.embed_model = embed_model

    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store)
    return index

st.set_page_config(page_title="RAG — Sistema de Trabajo", page_icon="🧠")
st.title("🧠 RAG — Sistema de Trabajo Personal")
st.caption("Pregunta sobre FunnelOS, el arsenal, los protocolos o cualquier parte de tu sistema.")

index = load_index()
query_engine = index.as_query_engine(similarity_top_k=3)

query = st.text_input("¿Qué quieres saber?", placeholder="¿Cuál es el estado de FunnelOS?")

if query:
    with st.spinner("Buscando en tus documentos..."):
        response = query_engine.query(query)

    st.markdown("### Respuesta")
    st.write(str(response))

    st.markdown("### Fuentes")
    for node in response.source_nodes:
        filename = node.metadata.get("file_name", "desconocido")
        score = round(node.score, 3) if node.score else "—"
        st.markdown(f"- **{filename}** · relevancia: `{score}`")
        with st.expander("Ver fragmento"):
            st.text(node.text[:400] + "...")
