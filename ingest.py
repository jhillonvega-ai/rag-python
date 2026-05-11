import argparse
import os
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

load_dotenv()

DOCS_PATH = "./docs"
CHROMA_PATH = "./storage"


def ingest(collection_name: str):
    print(f"Cargando documentos desde {DOCS_PATH} ...")
    documents = SimpleDirectoryReader(DOCS_PATH).load_data()
    print(f"  → {len(documents)} documentos cargados")

    print("Inicializando embeddings (BAAI/bge-small-en) ...")
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")

    print(f"Conectando a ChromaDB — colección: '{collection_name}' ...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    chroma_collection = chroma_client.get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print("Generando índice y guardando en disco ...")
    VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True
    )
    print(f"✅ Ingesta completa. Índice guardado en {CHROMA_PATH} (colección: '{collection_name}')")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Indexa documentos en una colección ChromaDB.")
    parser.add_argument(
        "--collection",
        required=True,
        help="Nombre de la colección en ChromaDB (ej: sistema-trabajo, documentos)",
    )
    args = parser.parse_args()
    ingest(args.collection)
