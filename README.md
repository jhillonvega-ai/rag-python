# RAG Local — LlamaIndex + Groq + ChromaDB + Streamlit

Sistema de preguntas y respuestas sobre documentos locales usando RAG (Retrieval-Augmented Generation).

## Stack

- **LlamaIndex** — orquestación de RAG
- **ChromaDB** — almacén vectorial persistente (multi-colección)
- **Groq** — LLM de inferencia rápida
- **Streamlit** — interfaz de usuario
- **HuggingFace Embeddings** — `BAAI/bge-small-en`

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # agregar GROQ_API_KEY
```

## Ingesta de documentos

Coloca los documentos en `./docs/` y ejecuta:

```bash
# Indexar archivos .md (sistema de trabajo)
python ingest.py --collection sistema-trabajo

# Indexar PDFs u otros documentos
python ingest.py --collection documentos
```

Cada colección se guarda de forma independiente en `./storage/`.

## Ejecutar la app

```bash
streamlit run app.py
```

## Estructura

```
.
├── docs/          # Documentos fuente para indexar
├── storage/       # Colecciones ChromaDB persistidas
├── ingest.py      # Script de ingesta (requiere --collection)
├── app.py         # Interfaz Streamlit
└── requirements.txt
```
