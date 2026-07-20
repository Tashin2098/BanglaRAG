# 📚 Bangla PDF Chatbot
### A Production-Ready Context-Aware Bengali Retrieval-Augmented Generation (RAG) System

> A scalable AI-powered Question Answering system that understands Bengali PDF documents using OCR, semantic retrieval, hybrid search, reranking, and Large Language Models.

---

# Overview

Bangla PDF Chatbot is an end-to-end Retrieval-Augmented Generation (RAG) system designed to answer natural language questions from Bengali PDF documents.

Unlike traditional keyword-based search systems, this project combines modern Natural Language Processing (NLP), Information Retrieval, OCR, Dense Embedding Models, Hybrid Search, and Large Language Models to provide context-aware and citation-supported answers directly from document content.

The system is capable of:

- Understanding Bengali documents
- Supporting Banglish (Romanized Bengali)
- Answering factual and reasoning-based questions
- Returning page citations
- Performing semantic understanding rather than keyword matching
- Preventing hallucinations by grounding responses in retrieved evidence

---

# Problem Statement

Most Bengali PDF documents are scanned images that cannot be searched directly.

Traditional search engines suffer from:

- Keyword dependency
- Poor Bengali language support
- No semantic understanding
- Inability to answer natural language questions
- No evidence-backed responses

This project addresses these limitations by building a complete AI retrieval pipeline capable of understanding document semantics instead of simply matching words.

---

# System Architecture

```
                         User Query
                              │
                              ▼
                   Query Normalization
        (Bangla + Banglish Normalization)
                              │
                              ▼
              Dense Embedding Generation
                 (Jina Embeddings v5)
                              │
                              ▼
        ┌─────────────────────────────────┐
        │                                 │
        ▼                                 ▼
 Dense Vector Search              Lexical Search
     (Qdrant)                      (BM25 Style)
        │                                 │
        └──────────────┬──────────────────┘
                       ▼
            Reciprocal Rank Fusion (RRF)
                       ▼
            Hybrid Retrieval Ranking
                       ▼
          Evidence-Based Score Boosting
                       ▼
               Context Construction
                       ▼
          Prompt Engineering Layer
                       ▼
      Groq Llama-3.3-70B Large Language Model
                       ▼
          Answer + Page Citations + Metadata
                       ▼
                 FastAPI REST API
                       ▼
                 React Frontend
```

---

# Features

- OCR-based Bengali PDF processing
- Automatic text normalization
- Banglish query support
- Semantic search using dense embeddings
- Hybrid retrieval (Dense + Lexical)
- Reciprocal Rank Fusion (RRF)
- Context-aware prompt engineering
- Citation-aware answer generation
- REST API with FastAPI
- React web interface
- Production-ready architecture
- Cloud deployment ready
- Modular pipeline for future model upgrades

---

# AI / Machine Learning Pipeline

## 1. OCR Pipeline

The system first extracts text from scanned Bengali PDFs using Tesseract OCR.

Techniques include:

- Bengali OCR
- English OCR
- Image preprocessing
- Multi-page extraction
- Confidence filtering
- Layout-aware OCR

---

## 2. Text Normalization

Raw OCR output is cleaned through a normalization pipeline.

Operations include:

- Unicode normalization
- Whitespace correction
- OCR artifact removal
- Banglish normalization
- Entity normalization
- Query normalization

This significantly improves retrieval quality.

---

## 3. Intelligent Chunking

Instead of splitting documents blindly, text is segmented into semantically meaningful chunks.

Chunk parameters:

- Target Size
- Maximum Size
- Overlap
- Context Preservation

This improves retrieval recall while minimizing context fragmentation.

---

## 4. Dense Embedding Generation

The system converts each chunk into high-dimensional semantic vectors using:

**Model**

```
Jina Embeddings v5
```

Characteristics:

- 1024-dimensional embeddings
- Multilingual representation
- Semantic similarity preservation
- Optimized for retrieval tasks

---

## 5. Vector Database

Embeddings are indexed inside Qdrant.

Advantages:

- Approximate Nearest Neighbor Search
- High-speed retrieval
- Metadata filtering
- Scalable architecture
- Cloud-native deployment

---

## 6. Hybrid Retrieval

Rather than relying solely on vector similarity, the project combines multiple retrieval strategies.

Components include:

- Dense Retrieval
- Lexical Retrieval
- Hybrid Ranking
- Reciprocal Rank Fusion (RRF)

Hybrid retrieval significantly improves precision on factual questions while maintaining semantic understanding.

---

## 7. Intelligent Reranking

Retrieved chunks are reranked using handcrafted scoring strategies.

Boosting includes:

- Story chunk prioritization
- Primary evidence boosting
- Direct evidence boosting
- Secondary evidence boosting

Penalty mechanisms include:

- MCQ penalties
- Question-only penalties
- Wrong entity penalties

These heuristics greatly improve answer accuracy.

---

## 8. Context Builder

The highest quality chunks are assembled into an optimized context window.

The context builder:

- Removes duplicate information
- Preserves retrieval order
- Controls token length
- Maximizes information density
- Prevents LLM overflow

---

## 9. Prompt Engineering

A structured prompt is generated before calling the LLM.

The prompt instructs the model to:

- Use only retrieved evidence
- Avoid hallucinations
- Answer in Bengali
- Include supporting citations
- Avoid unsupported assumptions

---

## 10. Large Language Model

Answer generation is performed using:

```
Llama-3.3-70B-Versatile
```

Hosted through:

```
Groq API
```

Reasons for selection:

- High-quality reasoning
- Low latency inference
- Strong multilingual performance
- Cost-effective deployment

---

# Technology Stack

## Programming

- Python
- JavaScript

## Backend

- FastAPI
- Pydantic
- Uvicorn

## Frontend

- React
- Vite

## AI / NLP

- Retrieval-Augmented Generation (RAG)
- Prompt Engineering
- Semantic Search
- Hybrid Retrieval
- OCR
- Dense Embeddings
- Information Retrieval

## Embedding Model

- Jina Embeddings v5

## Large Language Model

- Llama-3.3-70B-Versatile

## OCR

- Tesseract OCR

## Vector Database

- Qdrant

## Deployment

- Render
- Vercel
- GitHub

---

# Project Structure

```
app/
│
├── api/
│     ├── chat.py
│     ├── documents.py
│     └── health.py
│
├── services/
│     ├── retriever.py
│     ├── reranker.py
│     ├── context_builder.py
│     ├── groq_service.py
│     └── ...
│
├── schemas/
├── core/
├── models/
└── scripts/
```

---

# REST API

### Chat Endpoint

```
POST /chat/query
```

Example Request

```json
{
  "document_id": "aparichita",
  "question": "অনুপমের বয়স কত?"
}
```

Example Response

```json
{
  "answer": "...",
  "citations": [...],
  "retrieval": {...}
}
```

---

# Model Optimization

Several retrieval and inference parameters were experimentally tuned during development.

Examples include:

- Retrieval Top-K
- Hybrid Final-K
- Context Window Size
- Chunk Size
- Chunk Overlap
- Story Boost
- Direct Evidence Boost
- Secondary Evidence Boost
- Wrong Entity Penalty
- Retrieval Score Threshold
- OCR Confidence Threshold
- Generation Temperature
- Maximum Output Tokens

These parameters were iteratively optimized to maximize retrieval precision while minimizing hallucinations and token usage.

---

# Key AI Concepts Demonstrated

- Retrieval-Augmented Generation (RAG)
- Dense Vector Search
- Semantic Embeddings
- Hybrid Information Retrieval
- Reciprocal Rank Fusion
- Prompt Engineering
- OCR Pipeline
- NLP Preprocessing
- Context Optimization
- LLM Grounding
- Evidence-Based Answer Generation
- REST API Design
- Production AI Deployment

---

# Future Improvements

- Cross-Encoder Reranking
- Multi-document Retrieval
- Conversation Memory
- Streaming Responses
- GPU Acceleration
- User Authentication
- Feedback Learning
- Evaluation Dashboard
- Fine-tuned Bengali LLM
- Agentic Retrieval Pipeline

---

# Author

**MD. Tashin Rahman**

AI Engineer | Machine Learning Engineer | NLP Researcher

Research Interests:

- Large Language Models
- Retrieval-Augmented Generation
- Natural Language Processing
- Computer Vision
- Multimodal AI
- Information Retrieval
- Generative AI

---

