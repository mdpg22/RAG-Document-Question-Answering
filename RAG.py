import os
import re
import pickle
import requests
import numpy as np
import streamlit as st
import torch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForMaskedLM

# =========================
# CONFIG
# =========================
CACHE_DIR = "cache"

SPLADE_MODEL = "naver/efficient-splade-VI-BT-large-doc"
TOPK_SPLADE_TERMS = 40
TOPK_DOCS = 3

MAX_LEN = 480
STRIDE = 416

LLM_URL = "http://81.0.56.36:40000/api/chat"
LLM_MODEL = "gpt-oss:20b"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# DOCUMENTOS DE EJEMPLO
# (IGUAL QUE EN EL NOTEBOOK)
# =========================
DOCUMENTS = {
    "doc1":  "Machine learning models learn patterns from data and features",
    "doc2":  "Artificial intelligence includes reasoning planning and perception in machines",
    "doc3":  "Data science combines statistics programming and domain knowledge for insights",
    "doc4":  "Deep learning uses neural networks with many layers for vision",
    "doc5":  "TF IDF weighs frequent terms and downweights common corpus words",
    "doc6":  "BM25 improves tf idf with saturation and length normalization",
    "doc7":  "Cosine similarity compares vector directions for document ranking tasks",
    "doc8":  "Information retrieval finds relevant documents for a user query quickly",
    "doc9":  "Retrieval augmented generation combines search with a language model answer",
    "doc10": "SPLADE produces sparse expansions using masked language modeling logits",
    "doc11": "Indexing builds an inverted index mapping terms to document postings",
    "doc12": "Tokenization splits text into tokens sometimes using subword pieces",
    "doc13": "Stopwords like the and is can be removed to reduce noise",
    "doc14": "Stemming reduces words to roots like compute computing computed",
    "doc15": "Lemmatization maps words to dictionary forms using part of speech",
    "doc16": "Precision measures fraction of retrieved documents that are relevant",
    "doc17": "Recall measures fraction of relevant documents that are retrieved",
    "doc18": "Mean average precision summarizes ranking quality across many queries",
    "doc19": "Vector databases store embeddings for fast nearest neighbor search",
    "doc20": "Dense retrieval uses neural embeddings rather than exact term matching",
    "doc21": "Sparse retrieval relies on term weights and inverted index structures",
    "doc22": "Hybrid search combines sparse and dense signals for better recall",
    "doc23": "Query expansion adds related terms to improve recall in search",
    "doc24": "Synonyms can help retrieval but may introduce ambiguity in results",
    "doc25": "Ranking functions score documents based on term matches and weights",
    "doc26": "Chunking splits long documents into windows to fit model limits",
    "doc27": "Overlap stride keeps context continuity between adjacent text chunks",
    "doc28": "Normalization divides by vector norms to compute cosine style scores",
    "doc29": "Evaluation needs labeled relevance judgments from human assessors",
    "doc30": "A chatbot answers questions by retrieving evidence and generating text",
    "doc31": "Clinical notes require careful privacy handling and access control",
    "doc32": "Pipelines log steps outputs and metadata for reproducible analysis",
    "doc33": "Docker containers package apps with dependencies for portable deployment",
    "doc34": "Shiny apps serve interactive R dashboards through a web browser",
    "doc35": "GPU acceleration speeds up neural inference for large transformer models",
    "doc36": "Caching model files avoids repeated downloads and improves startup time",
    "doc37": "Attention mechanisms weigh token interactions in transformer encoders",
    "doc38": "Masked language modeling predicts missing tokens to learn representations",
    "doc39": "Distillation trains smaller models to mimic larger teacher outputs",
    "doc40": "Out of vocabulary terms may be split into multiple subword tokens",
    "doc41": "Relevance feedback lets users refine results and correct mismatches",
    "doc42": "Inverted index stores postings lists for each term in vocabulary",
    "doc43": "Document length affects BM25 scoring through normalization parameters",
    "doc44": "Term frequency saturation prevents long documents dominating rankings",
    "doc45": "RAG responses should cite sources and avoid hallucinating unsupported facts",
    "doc46": "Paella and tortilla are popular Spanish foods often served at lunch",
    "doc47": "Pizza and pasta are common Italian dishes with many regional variants",
    "doc48": "Running and cycling improve cardio fitness and overall health benefits",
    "doc49": "San Sebastian is known for pintxos beaches and culinary culture",
    "doc50": "Statistics includes hypothesis testing confidence intervals and p values",
}

# =========================
# UTILS
# =========================
def clean_text(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# =========================
# SPLADE
# =========================
@st.cache_resource
def load_splade():
    tokenizer = AutoTokenizer.from_pretrained(SPLADE_MODEL)
    model = AutoModelForMaskedLM.from_pretrained(SPLADE_MODEL)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model

@torch.no_grad()
def splade_encode(text, tokenizer, model):
    tokens = tokenizer(
        text,
        return_tensors="pt",
        truncation=False,
        add_special_tokens=True
    )

    input_ids = tokens["input_ids"][0]
    attention_mask = tokens["attention_mask"][0]

    pooled_max = None

    for start in range(0, len(input_ids), STRIDE):
        end = min(start + MAX_LEN, len(input_ids))

        ids = input_ids[start:end].unsqueeze(0).to(DEVICE)
        mask = attention_mask[start:end].unsqueeze(0).to(DEVICE)

        logits = model(input_ids=ids, attention_mask=mask).logits
        act = torch.log1p(torch.relu(logits))
        act = act * mask.unsqueeze(-1)
        pooled = act.max(dim=1).values.squeeze(0)

        pooled_max = pooled if pooled_max is None else torch.maximum(pooled_max, pooled)

    values, indices = torch.topk(pooled_max, k=2000)
    keywords = tokenizer.convert_ids_to_tokens(indices.tolist())
    keywords = [k.replace("##", "") for k in keywords if k.isalpha()]

    return " ".join(keywords[:TOPK_SPLADE_TERMS])

# =========================
# BUILD INDEX
# =========================
def build_index():
    os.makedirs(CACHE_DIR, exist_ok=True)

    tokenizer, model = load_splade()

    doc_ids = []
    expanded_texts = []
    raw_docs = {}

    for doc_id, text in DOCUMENTS.items():
        text = clean_text(text)
        kw = splade_encode(text, tokenizer, model)
        expanded_texts.append(text + " " + kw)
        doc_ids.append(doc_id)
        raw_docs[doc_id] = text

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(expanded_texts)

    with open(f"{CACHE_DIR}/tfidf.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(f"{CACHE_DIR}/matrix.pkl", "wb") as f:
        pickle.dump(tfidf_matrix, f)
    with open(f"{CACHE_DIR}/doc_ids.pkl", "wb") as f:
        pickle.dump(doc_ids, f)
    with open(f"{CACHE_DIR}/raw_docs.pkl", "wb") as f:
        pickle.dump(raw_docs, f)

# =========================
# LOAD INDEX
# =========================
def load_index():
    with open(f"{CACHE_DIR}/tfidf.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open(f"{CACHE_DIR}/matrix.pkl", "rb") as f:
        matrix = pickle.load(f)
    with open(f"{CACHE_DIR}/doc_ids.pkl", "rb") as f:
        doc_ids = pickle.load(f)
    with open(f"{CACHE_DIR}/raw_docs.pkl", "rb") as f:
        raw_docs = pickle.load(f)

    return vectorizer, matrix, doc_ids, raw_docs

# =========================
# LLM CALL (API PROFESOR)
# =========================
def ask_llm(question, documents):
    SYSTEM_PROMPT = """
You are an assistant that answers ONLY using the following documents.
If the answer is not contained in them, say so clearly.

Documents:
_INSERT_DOCUMENTS_HERE_
"""

    content = SYSTEM_PROMPT.replace("_INSERT_DOCUMENTS_HERE_", documents)

    payload = {
        "model": LLM_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": content},
            {"role": "user", "content": question},
        ],
    }

    response = requests.post(
        LLM_URL,
        headers={"Content-Type": "application/json"},
        json=payload,
        timeout=200,
    )

    return response.json()["message"]["content"]

# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="Buscador Semántico SPLADE (Demo)", layout="wide")
st.title("🔎 Buscador semántico – Ejemplo académico")

if st.button("🔁 Construir índice (una vez)"):
    build_index()
    st.success("Índice construido correctamente")

if not os.path.exists(f"{CACHE_DIR}/tfidf.pkl"):
    st.warning("Pulsa primero «Construir índice»")
    st.stop()

vectorizer, matrix, doc_ids, raw_docs = load_index()

query = st.text_area("Introduce tu pregunta", placeholder="What is SPLADE?")

if st.button("Buscar"):
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, matrix).flatten()

    top_idx = np.argsort(-sims)[:TOPK_DOCS]
    top_docs = [doc_ids[i] for i in top_idx]

    st.subheader("📄 Documentos recuperados")
    context = ""

    for d in top_docs:
        st.markdown(f"**{d}**")
        st.write(raw_docs[d])
        context += f"\n[{d}]\n{raw_docs[d]}\n"

    st.subheader("🤖 Respuesta generada")
    answer = ask_llm(query, context)
    st.write(answer)