import os
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

load_dotenv()

DOCS_PATH = "./docs"
CHROMA_PATH = "./storage"
COLLECTION_NAME = "sistema-trabajo"

def ingest():
    print("Cargando documentos desde ./docs ...")
    documents = SimpleDirectoryReader(DOCS_PATH).load_data()
    print(f"  → {len(documents)} documentos cargados")

    print("Inicializando embeddings (BAAI/bge-small-en) ...")
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")

    print("Conectando a ChromaDB ...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print("Generando índice y guardando en disco ...")
    VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True
    )
    print("✅ Ingesta completa. Índice guardado en ./storage")

if __name__ == "__main__":
    ingest()
