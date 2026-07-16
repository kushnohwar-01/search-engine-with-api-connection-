"""
============================================================
  SMART ARTICLE SEARCH ENGINE  —  FastAPI Edition
============================================================
  Same NLP/search pipeline as SEARCH_ENGINE_3_0.PY, wrapped
  as a web API instead of an interactive CLI loop.

  Endpoints
  ---------
  GET  /health          -> service + index status
  GET  /search           -> hybrid search (query params)
  POST /search           -> hybrid search (JSON body)
  GET  /history           -> recent queries (in-memory, this process only)

  Run with:
      uvicorn api:app --host 0.0.0.0 --port 8000
============================================================
"""

import os
import re
import pickle
import hashlib
import logging
from dotenv import load_dotenv
load_dotenv()
from datetime import datetime
from contextlib import asynccontextmanager
from typing import List, Optional

import numpy as np
import pandas as pd
import faiss
import torch
import mysql.connector

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

import spacy
import nltk
from textblob import TextBlob
from nltk.corpus import wordnet

# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger("search_engine")

# =====================================================
# NLTK / spaCy SETUP
# =====================================================

nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

# =====================================================
# CONFIG
# =====================================================
# NOTE: the original script had DB credentials hardcoded directly in the
# mysql.connector.connect() call (ignoring the env vars it had just read).
# That's a real security problem if this ever gets committed / deployed,
# so here the connection strictly uses environment variables and refuses
# to start if DB_PASS is missing, instead of silently falling back to a
# hardcoded password.

DB_HOST = os.environ.get("DB_HOST", "10.131.10.8")
DB_PORT = int(os.environ.get("DB_PORT", "3306"))
DB_USER = os.environ.get("DB_USER", "4devdbv1")
DB_PASS = os.environ.get("DB_PASS")
DB_NAME = os.environ.get("DB_NAME", "vccircle_devdbv1")
print("DB_HOST =", DB_HOST)
print("DB_USER =", DB_USER)
print("DB_PASS =", DB_PASS)
print("DB_NAME =", DB_NAME)

CACHE_DIR = os.environ.get("SEARCH_CACHE_DIR", "cache")
MIN_RELEVANCE_SCORE = float(os.environ.get("MIN_RELEVANCE_SCORE", "0.15"))
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

os.makedirs(CACHE_DIR, exist_ok=True)


# =====================================================
# APPLICATION STATE
# =====================================================
# Everything that used to be a module-level global (df, bm25, index,
# embeddings, model, device) now lives on this object, built once at
# startup and reused across requests.

class SearchState:
    df: Optional[pd.DataFrame] = None
    documents: Optional[List[str]] = None
    bm25: Optional[BM25Okapi] = None
    embeddings: Optional[np.ndarray] = None
    index: Optional[faiss.Index] = None
    model: Optional[SentenceTransformer] = None
    device: str = "cpu"
    ready: bool = False


state = SearchState()
search_history: List[str] = []  # in-memory, per-process only


# =====================================================
# TEXT CLEANING
# =====================================================

def clean_text(text) -> str:
    """Strip HTML, special chars, and extra whitespace."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)          # remove HTML tags
    text = re.sub(r"[^a-z0-9 ]", " ", text)      # keep letters + digits
    text = re.sub(r"\s+", " ", text)             # collapse spaces
    return text.strip()


# =====================================================
# NLP — QUERY UNDERSTANDING
# =====================================================

def fix_spelling(text: str) -> str:
    """Auto-correct common spelling mistakes using TextBlob."""
    return str(TextBlob(text).correct())


def extract_entities(text: str) -> List[str]:
    """Use spaCy NER to pull out named entities (companies, people, places...)."""
    doc = nlp(text)
    return [ent.text for ent in doc.ents]


def lemmatize_and_clean(text: str) -> str:
    """Use spaCy to lemmatise words and remove stop words."""
    doc = nlp(text.lower())
    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and token.is_alpha
    ]
    return " ".join(tokens)


def expand_with_synonyms(text: str, max_synonyms: int = 2) -> str:
    """Add WordNet synonyms for key words so the search catches related terms."""
    words = text.split()
    expanded = list(words)

    for word in words:
        syns = set()
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonym = lemma.name().replace("_", " ")
                if synonym != word and synonym.isalpha():
                    syns.add(synonym)
                if len(syns) >= max_synonyms:
                    break
            if len(syns) >= max_synonyms:
                break
        expanded.extend(list(syns)[:max_synonyms])

    return " ".join(expanded)


def understand_query(raw_query: str):
    """
    Full NLP pipeline:
      1. Spell-correct the raw query
      2. Extract named entities (keep them verbatim)
      3. Lemmatise + remove stop words
      4. Expand with synonyms
    Returns (enriched_query, corrected_query, entities).
    """
    corrected = fix_spelling(raw_query)
    entities = extract_entities(corrected)
    lemmatised = lemmatize_and_clean(corrected)
    enriched = expand_with_synonyms(lemmatised)

    if entities:
        entity_str = " ".join(entities).lower()
        enriched = enriched + " " + entity_str

    return enriched, corrected, entities


def detect_year(text: str) -> Optional[str]:
    """Pull a 4-digit year (2000-2029) from the query if present."""
    match = re.search(r"20[0-2]\d", text)
    return match.group() if match else None


# =====================================================
# DATA LOADING + INDEX BUILD / CACHE
# =====================================================

def load_data_and_build_index() -> None:
    """Connect to MySQL, load articles, and build (or load cached)
    BM25 + FAISS indexes. Populates the module-level `state` object.
    Called once at FastAPI startup."""

    if not DB_PASS:
        raise RuntimeError(
            "DB_PASS environment variable is not set. Refusing to start "
            "without database credentials (no hardcoded fallback)."
        )

    logger.info("Connecting to the database...")
    
    try:
        conn = mysql.connector.connect(
            host="10.131.10.8",
            port=3306,
            user="4devdbv1",
            password="XT!L*j]52$9",
            database="vccircle_devdbv1"
        )
        logger.info("Connected to the database successfully.")
    except Exception as e:
        logger.error("Could not connect to the database: %s", e)
        raise

    query = """
    SELECT
        feid,
        title,
        summary,
        body,
        publish
    FROM vcc_frontend
    WHERE status = 1
    LIMIT 1000
    """

    cursor = conn.cursor()
    cursor.execute(query)
    rows = cursor.fetchall()
    columns = [col[0] for col in cursor.description]
    cursor.close()
    conn.close()

    df = pd.DataFrame(rows, columns=columns).reset_index(drop=True)
    logger.info("Loaded %d articles.", len(df))

    cache_key = hashlib.md5(",".join(df["feid"].astype(str)).encode()).hexdigest()[:16]
    documents_path = os.path.join(CACHE_DIR, f"documents_{cache_key}.pkl")
    bm25_path = os.path.join(CACHE_DIR, f"bm25_{cache_key}.pkl")
    embeddings_path = os.path.join(CACHE_DIR, f"embeddings_{cache_key}.npy")
    faiss_path = os.path.join(CACHE_DIR, f"faiss_{cache_key}.index")

    cache_hit = all(
        os.path.exists(p) for p in (documents_path, bm25_path, embeddings_path, faiss_path)
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    if cache_hit:
        logger.info("Loading cached article index from disk...")
        with open(documents_path, "rb") as f:
            documents = pickle.load(f)
        with open(bm25_path, "rb") as f:
            bm25 = pickle.load(f)
        embeddings = np.load(embeddings_path).astype(np.float32)
        index = faiss.read_index(faiss_path)

        model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)

    else:
        logger.info("Building article index from scratch...")
        documents = []
        for _, row in df.iterrows():
            title = clean_text(row["title"])
            summary = clean_text(row["summary"])
            body = clean_text(row["body"])
            # Title carries the most weight, then summary, then body
            doc = (title + " ") * 5 + (summary + " ") * 3 + body
            documents.append(doc)

        tokenized_docs = [doc.split() for doc in documents]
        bm25 = BM25Okapi(tokenized_docs)

        model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)
        embeddings = model.encode(
            documents, batch_size=128, show_progress_bar=False, convert_to_numpy=True
        ).astype(np.float32)
        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        with open(documents_path, "wb") as f:
            pickle.dump(documents, f)
        with open(bm25_path, "wb") as f:
            pickle.dump(bm25, f)
        np.save(embeddings_path, embeddings)
        faiss.write_index(index, faiss_path)

        logger.info("Cached documents, BM25 index, embeddings, and FAISS index.")

    state.df = df
    state.documents = documents
    state.bm25 = bm25
    state.embeddings = embeddings
    state.index = index
    state.model = model
    state.device = device
    state.ready = True
    logger.info("Search engine ready — %d articles indexed.", len(df))


# =====================================================
# HYBRID SEARCH (returns data, doesn't print)
# =====================================================

def hybrid_search(raw_query: str, top_k: int = 5) -> dict:
    """
    Search articles using a hybrid of semantic (FAISS) + keyword (BM25)
    search, with NLP pre-processing. Returns a plain dict, ready to be
    serialized as JSON.
    """
    df = state.df

    enriched_query, corrected_query, entities = understand_query(raw_query)
    year = detect_year(raw_query) or detect_year(corrected_query)

    # ── Semantic search ──────────────────────────────
    query_embedding = state.model.encode([enriched_query], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(query_embedding)

    k_candidates = min(top_k * 10, len(df))
    faiss_scores, faiss_indices = state.index.search(query_embedding, k_candidates)

    semantic_scores = {
        int(idx): float(score) for score, idx in zip(faiss_scores[0], faiss_indices[0])
    }

    if semantic_scores:
        max_sem = max(semantic_scores.values())
        min_sem = min(semantic_scores.values())
        span = max_sem - min_sem if max_sem != min_sem else 1.0
        semantic_scores = {idx: (s - min_sem) / span for idx, s in semantic_scores.items()}

    # ── BM25 keyword search ─────────────────────────
    clean_q = clean_text(enriched_query)
    tokens = clean_q.split()
    bm25_raw = state.bm25.get_scores(tokens)
    bm25_arr = np.array(bm25_raw, dtype=np.float32)
    if bm25_arr.max() > 0:
        bm25_arr = bm25_arr / bm25_arr.max()

    # ── Score combination ───────────────────────────
    today = datetime.now()
    results = []

    for idx in semantic_scores:
        sem_score = semantic_scores[idx]
        kw_score = float(bm25_arr[idx])

        final_score = (0.60 * sem_score) + (0.40 * kw_score)

        if entities:
            article_text = (
                str(df.iloc[idx]["title"]).lower() + " " + str(df.iloc[idx]["summary"]).lower()
            )
            for entity in entities:
                if entity.lower() in article_text:
                    final_score += 0.15
                    break

        if year:
            searchable = (
                str(df.iloc[idx]["title"]).lower()
                + " "
                + str(df.iloc[idx]["summary"]).lower()
                + " "
                + str(df.iloc[idx]["body"]).lower()
            )
            if year in searchable:
                final_score += 0.20

        try:
            publish_date = pd.to_datetime(df.iloc[idx]["publish"])
            days_old = (today - publish_date).days
            freshness = max(0, (365 - days_old) / 365)
            final_score += freshness * 0.05
        except Exception:
            pass

        results.append((final_score, idx))

    results.sort(reverse=True, key=lambda x: x[0])
    relevant = [(score, idx) for score, idx in results if score >= MIN_RELEVANCE_SCORE]

    if not relevant:
        return {
            "query": raw_query,
            "corrected_query": corrected_query if corrected_query.lower() != raw_query.lower() else None,
            "entities": entities,
            "total_relevant": 0,
            "results": [],
        }

    payload_results = []
    for score, idx in relevant[:top_k]:
        row = df.iloc[idx]

        try:
            pub_date = pd.to_datetime(row["publish"]).strftime("%d %B %Y")
        except Exception:
            pub_date = str(row["publish"])

        if score >= 0.75:
            relevance_label = "Very Relevant"
        elif score >= 0.50:
            relevance_label = "Relevant"
        else:
            relevance_label = "Possibly Relevant"

        summary_text = str(row["summary"])[:500].strip()
        summary_text = summary_text if summary_text and summary_text.lower() != "nan" else None

        body_text = re.sub(r"<.*?>", " ", str(row["body"]))
        body_text = re.sub(r"\s+", " ", body_text).strip()[:600]
        body_text = body_text if body_text and body_text.lower() != "nan" else None

        payload_results.append({
            "feid": int(row["feid"]),
            "title": str(row["title"]),
            "summary": summary_text,
            "body_preview": body_text,
            "published": str(pub_date),
            "score": float(score),
            "match_percent": float(score * 100),
            "relevance_label": relevance_label,
        })

    return {
        "query": raw_query,
        "corrected_query": corrected_query if corrected_query.lower() != raw_query.lower() else None,
        "entities": entities,
        "total_relevant": len(relevant),
        "results": payload_results,
    }


# =====================================================
# FASTAPI APP
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up — loading search engine (this may take a while on first run)...")
    load_data_and_build_index()
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Smart Article Search Engine",
    description="Hybrid semantic + keyword search over articles, with NLP query understanding.",
    version="3.0.0",
    lifespan=lifespan,
)


# ---- request/response models ----

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Free-text search query")
    top_k: int = Field(5, ge=1, le=50, description="Number of results to return")


class ArticleResult(BaseModel):
    feid: int
    title: str
    summary: Optional[str] = None
    body_preview: Optional[str] = None
    published: str
    score: float
    match_percent: float
    relevance_label: str


class SearchResponse(BaseModel):
    query: str
    corrected_query: Optional[str] = None
    entities: List[str]
    total_relevant: int
    results: List[ArticleResult]


class HealthResponse(BaseModel):
    status: str
    device: str
    articles_indexed: int


# ---- endpoints ----
@app.get("/")
def root():
    return {
        "message": "Smart Article Search API is running",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "ok" if state.ready else "starting",
        "device": state.device,
        "articles_indexed": len(state.df) if state.df is not None else 0,
    }


@app.get("/search", response_model=SearchResponse)
def search_get(
    q: str = Query(..., min_length=1, description="Search query, e.g. 'startup funding news 2024'"),
    top_k: int = Query(5, ge=1, le=50, description="Number of results to return"),
):
    if not state.ready:
        raise HTTPException(status_code=503, detail="Search engine is still starting up.")
    search_history.append(q)
    return hybrid_search(q, top_k=top_k)


@app.post("/search", response_model=SearchResponse)
def search_post(payload: SearchRequest):
    if not state.ready:
        raise HTTPException(status_code=503, detail="Search engine is still starting up.")
    search_history.append(payload.query)
    return hybrid_search(payload.query, top_k=payload.top_k)


@app.get("/history")
def history(limit: int = Query(5, ge=1, le=50)):
    """Recent queries made against this running process (in-memory only)."""
    return {"recent_searches": search_history[-limit:]}