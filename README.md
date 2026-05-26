# GenAI Assistant with RAG - Backend Only

This project is a backend implementation of a GenAI-powered RAG chatbot.

## Features

- FastAPI backend
- Document knowledge base using docs.json
- Document chunking
- Embedding generation using Sentence Transformers
- Vector similarity search using cosine similarity
- Gemini LLM integration
- Session-based conversation history
- Similarity threshold fallback
- Health check API
- Chat API

## Tech Stack

- Python
- FastAPI
- Sentence Transformers
- Scikit-learn
- Gemini API
- In-memory vector storage

## Project Structure

```text
rag-backend-assignment/
│
├── backend/
│   ├── main.py
│   ├── config.py
│   ├── models.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── memory.py
│   ├── llm.py
│   └── rag.py
│
├── docs.json
├── requirements.txt
├── .env.example
└── README.md
Setup Instructions
Run commands
API testing instructions