# Building Reliable AI Systems

[![Manning](https://img.shields.io/badge/Manning-Publication-blue)](https://www.manning.com/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenAI](https://img.shields.io/badge/OpenAI-API-412991?logo=openai&logoColor=white)](https://openai.com/)
[![LangChain](https://img.shields.io/badge/LangChain-Framework-1C3C3C)](https://www.langchain.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> Companion code for the Manning book **Building Reliable AI Systems** by Rusheel Shahani.

This repository contains all the source code, data files, and example listings referenced throughout the book. Each chapter directory maps directly to the corresponding book chapter, with filenames matching the listing numbers for easy cross-reference.

---

## 📖 Table of Contents

| Chapter | Topic | Key Concepts |
|---------|-------|--------------|
| [Chapter 2](Chapter_02/) | **Working with LLMs** | Temperature control, API usage (OpenAI & Anthropic), seed-based reproducibility, ensemble methods, tool-calling assistants |
| [Chapter 3](Chapter_03/) | **Retrieval-Augmented Generation (RAG)** | Document indexing, FAISS vector search, RAGAS evaluation, metadata filtering, GraphRAG, LangChain RAG chatbot |
| [Chapter 4](Chapter_04/) | **Advanced Retrieval** | Hybrid retrieval (BM25 + dense), metadata filtering, Pinecone healthcare assistant |
| [Chapter 5](Chapter_05/) | **Fine-Tuning & Distillation** | OpenAI fine-tuning, QLoRA, model evaluation & deployment, knowledge distillation |
| [Chapter 6](Chapter_06/) | **Agentic RAG** | Agentic RAG travel assistant (Python & TypeScript), tool-augmented retrieval |
| [Chapter 7](Chapter_07/) | **Serving LLM Applications** | FastAPI product server, production-grade serving patterns |
| [Chapter 8](Chapter_08/) | **Multi-Agent Systems** | QA agent, search agent, vision agent, LangGraph shopbot orchestration |
| [Chapter 9](Chapter_09/) | **Evaluation & Optimization** | LLM-as-judge, ROUGE scoring, Arize Phoenix observability, semantic caching, multi-model fallback, batching, token streaming |
| [Chapter 11](Chapter_11/) | **Safety & Responsibility** | SafeMedAssist — emergency detection, PII sanitization, medical safety checks, bias monitoring |

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- API keys for the services used in each chapter (OpenAI, Anthropic, Pinecone, etc.)

### Installation

```bash
# Clone the repository
git clone https://github.com/rusheel/manning_building_reliable_ai_systems.git
cd manning_building_reliable_ai_systems

# (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies for a specific chapter
pip install -r Chapter_04/requirements.txt
```

### Environment Setup

Most examples require API keys set as environment variables:

```bash
export OPENAI_API_KEY='your-openai-key'
export ANTHROPIC_API_KEY='your-anthropic-key'    # Chapter 2
export PINECONE_API_KEY='your-pinecone-key'      # Chapter 4
```

### Running Examples

Each listing can be run directly:

```bash
python Chapter_02/ch02_listing_2_1_temperature_example.py
```

---

## 📁 Repository Structure

```
manning_building_reliable_ai_systems/
├── Chapter_02/          # Working with LLMs
├── Chapter_03/          # RAG fundamentals
│   ├── product_catalog.csv
│   └── product_index.faiss
├── Chapter_04/          # Advanced retrieval
│   └── requirements.txt
├── Chapter_05/          # Fine-tuning & distillation
├── Chapter_06/          # Agentic RAG (Python + TypeScript)
├── Chapter_07/          # Serving LLM applications
│   └── products.csv
├── Chapter_08/          # Multi-agent systems
│   ├── requirements.txt
│   └── products.csv
├── Chapter_09/          # Evaluation & optimization
│   └── evaluation_results.csv
├── Chapter_11/          # Safety & responsibility
│   └── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack

| Technology | Usage |
|-----------|-------|
| **OpenAI API** | GPT-4.1-mini, fine-tuning, embeddings |
| **Anthropic API** | Claude integration |
| **LangChain / LangGraph** | RAG pipelines, agent orchestration |
| **FAISS** | Vector similarity search |
| **Pinecone** | Managed vector database |
| **FastAPI** | LLM application serving |
| **QLoRA / PEFT** | Parameter-efficient fine-tuning |
| **Arize Phoenix** | LLM observability |
| **RAGAS** | RAG evaluation framework |

---

## 📝 License

This project is licensed under the MIT License. See the book for full context and explanations accompanying each code listing.

---

## 🤝 About

Written by **Rusheel Shahani** as companion material for the Manning publication *Building Reliable AI Systems*. The book covers end-to-end best practices for building production-grade AI applications — from foundational LLM usage through RAG, fine-tuning, multi-agent architectures, evaluation, and safety.
