# Self-Improving Agentic-RAG System

A production-oriented, self-improving Retrieval-Augmented Generation (RAG) system built in Python using:

- FAISS (vector database)
- LangChain + LangGraph
- Ollama (local LLM)
- Multi-agent architecture
- Evaluation-driven retry & feedback memory

## Features
- PDF ingestion & chunking
- Semantic retrieval with FAISS
- Grounded answer generation
- Evaluator-driven retries
- Feedback memory
- LangGraph orchestration

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
