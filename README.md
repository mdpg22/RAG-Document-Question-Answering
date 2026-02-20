# 🧠 RAG-Based Document Question Answering System

Retrieval-Augmented Generation (RAG) implementation for document-based
question answering using Large Language Models.

------------------------------------------------------------------------

## 🎯 Project Objective

This project implements a Retrieval-Augmented Generation (RAG) pipeline
that combines:

-   Document retrieval
-   Semantic search
-   Large Language Model (LLM) generation

The objective is to answer user queries grounded in external documents
instead of relying solely on the model's internal knowledge.

------------------------------------------------------------------------

## 🏗 Architecture Overview

The RAG pipeline follows these main steps:

1️⃣ Document ingestion\
2️⃣ Text chunking\
3️⃣ Embedding generation\
4️⃣ Vector storage\
5️⃣ Similarity search\
6️⃣ Context retrieval\
7️⃣ LLM-based answer generation

This architecture improves factual accuracy and domain adaptation.

------------------------------------------------------------------------

## 📂 Project Structure

rag-project/ │ ├── RAG.py └── README.md

The entire logic is implemented inside `RAG.py`.

------------------------------------------------------------------------

## 🛠 Technologies Used

-   Python
-   OpenAI API (via environment variables)
-   Embeddings for semantic search
-   Vector similarity retrieval
-   LLM-based answer generation

------------------------------------------------------------------------

## 🔐 Security

No API keys are hardcoded in the source code.

API keys must be provided via environment variables:

``` bash
export OPENAI_API_KEY="your_api_key_here"
```

------------------------------------------------------------------------

## 🚀 How to Run

1️⃣ Clone repository:

git clone https://github.com/yourusername/rag-document-qa.git

2️⃣ Set your API key:

export OPENAI_API_KEY="your_api_key_here"

3️⃣ Run the script:

python RAG.py

------------------------------------------------------------------------

## 📈 Key Features

-   Context-aware question answering
-   Document-grounded responses
-   Modular RAG structure
-   Clean and minimal implementation

------------------------------------------------------------------------

## 📚 Use Cases

-   Internal documentation assistant
-   Research assistant
-   Domain-specific chatbot
-   Technical knowledge retrieval

------------------------------------------------------------------------

## 🧠 Why RAG?

Retrieval-Augmented Generation:

-   Reduces hallucinations
-   Enables domain adaptation
-   Improves factual grounding
-   Scales to large document collections

------------------------------------------------------------------------

## 📬 Author

Manuel de Prado García\
Master Data Analysis in Engineering\
AI & Machine Learning
