# 🧠 DocuMind AI — Enterprise Document Assistant (RAG + LLM)

> An AI-powered chatbot that answers questions from uploaded PDF documents using Retrieval-Augmented Generation (RAG). Converts document text into vector embeddings, retrieves the most relevant content via semantic search, and generates accurate, cited answers using Google Gemini LLM.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38-red.svg)](https://streamlit.io)
[![Gemini](https://img.shields.io/badge/Google-Gemini%20AI-orange.svg)](https://ai.google.dev)
[![RAG](https://img.shields.io/badge/Architecture-RAG%20Pipeline-purple.svg)](https://en.wikipedia.org/wiki/Retrieval-augmented_generation)

---

## 🏗️ Architecture

```
PDF Upload
    ↓
Text Extraction (PyPDF2)
    ↓
Chunking (300 words, 50 overlap)
    ↓
Embeddings (Gemini text-embedding-004)
    ↓
Vector Store (Cosine Similarity Search)
    ↓
User Question → Query Embedding
    ↓
Semantic Search (Top-4 relevant chunks)
    ↓
LLM (Gemini 2.0 Flash) + Context + History
    ↓
Final Answer with Page Citations
```

---

## ✨ Features

- 📄 **PDF Upload** — drag & drop any text-based PDF
- 🔍 **Semantic Search** — cosine similarity vector search over document chunks
- 🎯 **Context-Aware Answers** — grounded strictly in document content
- ⚡ **Fast Retrieval** — top-4 chunk retrieval per query
- 💬 **Chat Interface** — natural conversational Q&A
- 📍 **Source Citation** — every answer shows source page numbers
- 🗂️ **Conversation History** — maintains multi-turn context
- 🤖 **Auto Document Summary** — AI generates title, topics, suggested questions
- 📊 **Live Stats** — pages, chunks, words, Q&A count

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Language** | Python 3.11+ |
| **Frontend** | Streamlit |
| **LLM** | Google Gemini 2.0 Flash |
| **Embeddings** | Gemini text-embedding-004 |
| **Vector Search** | Cosine Similarity (FAISS-style) |
| **PDF Parsing** | PyPDF2 |
| **Chunking Strategy** | 300 words / 50 word overlap |

---

## 🚀 Quick Start

```bash
git clone https://github.com/Harsha-636/doc-assistant-rag.git
cd doc-assistant-rag
pip install -r requirements.txt
streamlit run app.py
```

Open **http://localhost:8501**

Get your free Gemini API key: **aistudio.google.com/app/apikey**

---

## ☁️ Deploy on Streamlit Cloud (Free)

1. Push this repo to GitHub
2. Go to **share.streamlit.io**
3. Click **"New app"** → connect your repo
4. Main file: `app.py`
5. Deploy!

---

## 🧠 My Contribution

I designed the end-to-end RAG pipeline — implemented document preprocessing (text extraction + chunking), generated embeddings, built a vector similarity search system, integrated the Gemini LLM for context-aware answer generation, and built the complete interactive Streamlit interface with live pipeline visualization.

---

## 📚 Key Concepts Demonstrated

`Retrieval-Augmented Generation (RAG)` · `LLM Integration` · `Prompt Engineering` · `Vector Embeddings` · `Semantic Search` · `Cosine Similarity` · `Document Chunking` · `Context Window Management` · `Hallucination Reduction` · `Conversation Memory`

---

## 👨‍💻 Author

**Sai Harsha Vardhan Reddy Avula** — B.Tech CSE @ KMCE Hyderabad (2027)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/harsha-avula)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/Harsha-636)
