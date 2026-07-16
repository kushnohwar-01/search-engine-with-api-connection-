"""
============================================================
  SMART ARTICLE SEARCH ENGINE  —  Human-Friendly Edition
============================================================
  NLP Stack
  ---------
  • spaCy       — lemmatisation, NER, stop-word removal
  • TextBlob    — automatic spell correction
  • NLTK/WordNet— synonym expansion (query enrichment)
  • SentenceTransformers — semantic (meaning-level) search
  • BM25         — keyword-level search
  • FAISS        — fast vector similarity index
============================================================
"""

import mysql.connector
import pandas as pd
import numpy as np
import faiss
import re
import random
import textwrap
import os
import pickle
import hashlib
import torch

from datetime import datetime
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# ── NLP libraries ──────────────────────────────────────────
import spacy
import nltk
from textblob import TextBlob
from nltk.corpus import wordnet

# Download WordNet data quietly (only needed once)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4",  quiet=True)

# Load spaCy English model
# If missing, run:  python -m spacy download en_core_web_sm
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")


# =====================================================
# CONVERSATIONAL HELPERS
# =====================================================

GREET_MESSAGES = [
    "Hey there! I'm your article search assistant.",
    "Hello! Ready to help you find the right articles.",
    "Hi! Let's find some great articles for you.",
    "Hey! I'm here to search articles for you.",
]

NO_RESULT_MESSAGES = [
    "Hmm, I couldn't find anything that closely matches \"{q}\". Maybe try rephrasing it?",
    "Nothing came up for \"{q}\" — could you be a bit more specific, or try different words?",
    "I searched everywhere but couldn't find a good match for \"{q}\". Want to try a related term?",
    "That's a tricky one! I don't have a strong match for \"{q}\". Try broader keywords maybe?",
]

FOUND_MESSAGES = [
    "Great news! Here are the top articles I found for you:",
    "Found some relevant articles! Take a look:",
    "Here's what I came up with — hope these help!",
    "I picked these out based on what you asked. Check them out:",
]

FAREWELL_MESSAGES = [
    "Goodbye! Hope you found what you were looking for. 👋",
    "See you next time! Happy reading.",
    "Bye! Come back anytime you need more articles.",
    "Take care! It was great helping you search today.",
]

WAIT_MESSAGES = [
    "Searching through the articles...",
    "Give me a second, looking that up for you...",
    "On it! Scanning through the database...",
    "Let me dig into the articles for you...",
]

def say(text, width=100):
    """Print with word-wrap for clean readable output."""
    print(textwrap.fill(text, width=width))

def banner(title, char="=", width=100):
    print("\n" + char * width)
    print(f"  {title}")
    print(char * width)

def section(title, char="-", width=100):
    print("\n" + char * width)
    print(f"  {title}")
    print(char * width)


# =====================================================
# MYSQL CONNECTION
# =====================================================

banner("Connecting to the database...")

DB_HOST = os.environ.get("DB_HOST", "10.131.10.8")
DB_PORT = int(os.environ.get("DB_PORT", "3306"))
DB_USER = os.environ.get("DB_USER", "4devdbv1")
DB_PASS = os.environ.get("DB_PASS", "")  # set this in your environment, don't hardcode it
DB_NAME = os.environ.get("DB_NAME", "vccircle_devdbv1")

try:
    conn = mysql.connector.connect(
        host="10.131.10.8",
        port=3306,
        user="4devdbv1",
        password="XT!L*j]52$9",
        database="vccircle_devdbv1"
    )
    say("✅ Connected to the database successfully!")
except Exception as e:
    say(f"❌ Could not connect to the database: {e}")
    raise


# =====================================================
# FETCH DATA
# =====================================================

banner("Loading articles from the database...")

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

df = pd.DataFrame(rows, columns=columns)
df = df.reset_index(drop=True)

say(f"✅ Loaded {len(df):,} articles and ready to search!")


# =====================================================
# TEXT CLEANING
# =====================================================

def clean_text(text):
    """Strip HTML, special chars, and extra whitespace."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)          # remove HTML tags
    text = re.sub(r"[^a-z0-9 ]", " ", text)     # keep letters + digits
    text = re.sub(r"\s+", " ", text)             # collapse spaces
    return text.strip()


# =====================================================
# CACHE SETUP
# =====================================================
# Everything below (documents, BM25 index, embeddings, FAISS index) only
# depends on which articles were loaded. We fingerprint the loaded article
# IDs — if that fingerprint matches a previous run, we load everything
# straight from disk instead of recomputing it.

CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)

cache_key = hashlib.md5(
    ",".join(df["feid"].astype(str)).encode()
).hexdigest()[:16]

documents_path  = os.path.join(CACHE_DIR, f"documents_{cache_key}.pkl")
bm25_path       = os.path.join(CACHE_DIR, f"bm25_{cache_key}.pkl")
embeddings_path = os.path.join(CACHE_DIR, f"embeddings_{cache_key}.npy")
faiss_path      = os.path.join(CACHE_DIR, f"faiss_{cache_key}.index")

cache_hit = all(
    os.path.exists(p)
    for p in (documents_path, bm25_path, embeddings_path, faiss_path)
)


# =====================================================
# GPU DETECTION
# =====================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
say(f"⚙️  Using device: {device}")


# =====================================================
# LOAD FROM CACHE  (fast path)
# =====================================================

if cache_hit:
    banner("Loading cached article index from disk...")

    with open(documents_path, "rb") as f:
        documents = pickle.load(f)

    with open(bm25_path, "rb") as f:
        bm25 = pickle.load(f)

    embeddings = np.load(embeddings_path).astype(np.float32)
    index = faiss.read_index(faiss_path)

    say("✅ Loaded documents, BM25 index, embeddings, and FAISS index from cache.")

    banner("Loading AI language model (this may take a moment)...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    say("✅ Language model loaded.")


# =====================================================
# BUILD FROM SCRATCH  (slow path — first run, or data changed)
# =====================================================

else:
    banner("Preparing article index...")

    documents = []

    for _, row in df.iterrows():
        title   = clean_text(row["title"])
        summary = clean_text(row["summary"])
        body    = clean_text(row["body"])

        # Title carries the most weight, then summary, then body
        doc = (title + " ") * 5 + (summary + " ") * 3 + body
        documents.append(doc)

    say("✅ Articles prepared for indexing.")

    # ── BM25 keyword index ──────────────────────────
    tokenized_docs = [doc.split() for doc in documents]
    bm25 = BM25Okapi(tokenized_docs)
    say("✅ Keyword index (BM25) created.")

    # ── Semantic model & FAISS index ────────────────
    banner("Loading AI language model (this may take a moment)...")

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    say("✅ Language model loaded.")

    say("Generating semantic embeddings — hang tight...")

    embeddings = model.encode(
        documents,
        batch_size=128,
        show_progress_bar=True,
        convert_to_numpy=True
    ).astype(np.float32)

    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    say(f"✅ Semantic index ready — {index.ntotal:,} articles indexed.")

    # ── Save everything to cache for next run ───────
    with open(documents_path, "wb") as f:
        pickle.dump(documents, f)

    with open(bm25_path, "wb") as f:
        pickle.dump(bm25, f)

    np.save(embeddings_path, embeddings)
    faiss.write_index(index, faiss_path)

    say("💾 Cached documents, BM25 index, embeddings, and FAISS index for next run.")


# =====================================================
# NLP — QUERY UNDERSTANDING
# =====================================================

MIN_RELEVANCE_SCORE = 0.15   # lower = more results, higher = stricter


def fix_spelling(text):
    """
    Auto-correct common spelling mistakes using TextBlob.
    e.g. "fundig startup" → "funding startup"
    """
    corrected = str(TextBlob(text).correct())
    if corrected.lower() != text.lower():
        say(f"📝 (Auto-corrected your query to: \"{corrected}\")")
    return corrected


def extract_entities(text):
    """
    Use spaCy NER to pull out named entities like companies,
    people, places, and money amounts from the query.
    e.g. "Tata Motors funding 2023" → ["Tata Motors"], year=2023
    """
    doc = nlp(text)
    entities = [ent.text for ent in doc.ents]
    return entities


def lemmatize_and_clean(text):
    """
    Use spaCy to lemmatise words and remove stop words.
    e.g. "companies investing in startups" → "company invest startup"
    """
    doc = nlp(text.lower())
    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and token.is_alpha
    ]
    return " ".join(tokens)


def expand_with_synonyms(text, max_synonyms=2):
    """
    Add WordNet synonyms for key words so the search catches
    related terms the user didn't type.
    e.g. "funding" also searches "financing", "investment"
    """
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


def understand_query(raw_query):
    """
    Full NLP pipeline:
      1. Spell-correct the raw query
      2. Extract named entities (keep them verbatim — important!)
      3. Lemmatise + remove stop words
      4. Expand with synonyms
    Returns the enriched query string used for actual search.
    """
    corrected   = fix_spelling(raw_query)
    entities    = extract_entities(corrected)
    lemmatised  = lemmatize_and_clean(corrected)
    enriched    = expand_with_synonyms(lemmatised)

    # Always keep named entities in the query (they're specific signals)
    if entities:
        entity_str = " ".join(entities).lower()
        enriched   = enriched + " " + entity_str

    return enriched, corrected, entities


def detect_year(text):
    """Pull a 4-digit year (2000-2029) from the query if present."""
    match = re.search(r"20[0-2]\d", text)
    return match.group() if match else None


# =====================================================
# HYBRID SEARCH
# =====================================================

def hybrid_search(raw_query, top_k=5):
    """
    Search articles using a hybrid of:
      • Semantic search (meaning-level, via FAISS)
      • Keyword search (exact/BM25)
    With NLP pre-processing for human-friendly queries.
    """

    say(random.choice(WAIT_MESSAGES))

    # ── NLP pipeline ────────────────────────────────
    enriched_query, corrected_query, entities = understand_query(raw_query)
    year = detect_year(raw_query) or detect_year(corrected_query)

    if entities:
        say(f"🔍 Detected key topics: {', '.join(entities)}")

    # ── Semantic search ──────────────────────────────
    query_embedding = model.encode(
        [enriched_query],
        convert_to_numpy=True
    ).astype(np.float32)

    faiss.normalize_L2(query_embedding)

    k_candidates = min(top_k * 10, len(df))
    faiss_scores, faiss_indices = index.search(query_embedding, k_candidates)

    semantic_scores = {
        int(idx): float(score)
        for score, idx in zip(faiss_scores[0], faiss_indices[0])
    }

    # Normalise semantic scores → [0, 1]
    if semantic_scores:
        max_sem = max(semantic_scores.values())
        min_sem = min(semantic_scores.values())
        span = max_sem - min_sem if max_sem != min_sem else 1.0
        semantic_scores = {
            idx: (s - min_sem) / span
            for idx, s in semantic_scores.items()
        }

    # ── BM25 keyword search ─────────────────────────
    clean_q  = clean_text(enriched_query)
    tokens   = clean_q.split()

    bm25_raw = bm25.get_scores(tokens)
    bm25_arr = np.array(bm25_raw, dtype=np.float32)

    if bm25_arr.max() > 0:
        bm25_arr = bm25_arr / bm25_arr.max()

    # ── Score combination ───────────────────────────
    today   = datetime.now()
    results = []

    for idx in semantic_scores:

        sem_score = semantic_scores[idx]
        kw_score  = float(bm25_arr[idx])

        # 60% meaning + 40% keywords
        final_score = (0.60 * sem_score) + (0.40 * kw_score)

        # Named-entity boost: article mentions the exact entity the user asked about
        if entities:
            article_text = (
                str(df.iloc[idx]["title"]).lower() + " " +
                str(df.iloc[idx]["summary"]).lower()
            )
            for entity in entities:
                if entity.lower() in article_text:
                    final_score += 0.15
                    break

        # Year boost
        if year:
            searchable = (
                str(df.iloc[idx]["title"]).lower() + " " +
                str(df.iloc[idx]["summary"]).lower() + " " +
                str(df.iloc[idx]["body"]).lower()
            )
            if year in searchable:
                final_score += 0.20

        # Small recency bonus (max +0.05 — relevance always wins)
        try:
            publish_date = pd.to_datetime(df.iloc[idx]["publish"])
            days_old     = (today - publish_date).days
            freshness    = max(0, (365 - days_old) / 365)
            final_score += freshness * 0.05
        except Exception:
            pass

        results.append((final_score, idx))

    # ── Filter + sort ───────────────────────────────
    results.sort(reverse=True, key=lambda x: x[0])

    relevant = [
        (score, idx)
        for score, idx in results
        if score >= MIN_RELEVANCE_SCORE
    ]

    # ── Display results ─────────────────────────────
    banner(f'Results for: "{raw_query}"')

    if not relevant:
        say(random.choice(NO_RESULT_MESSAGES).format(q=raw_query))
        return

    say(f"✅ {random.choice(FOUND_MESSAGES)}")
    say(f"   Showing top {min(top_k, len(relevant))} of {len(relevant)} relevant articles found.\n")

    for rank, (score, idx) in enumerate(relevant[:top_k], start=1):

        row = df.iloc[idx]

        # Format publish date in a human-readable way
        try:
            pub_date = pd.to_datetime(row["publish"]).strftime("%d %B %Y")
        except Exception:
            pub_date = str(row["publish"])

        # Relevance label
        if score >= 0.75:
            relevance_label = "🟢 Very Relevant"
        elif score >= 0.50:
            relevance_label = "🟡 Relevant"
        else:
            relevance_label = "🔵 Possibly Relevant"

        section(f"#{rank}  {relevance_label}")

        print(f"  Article ID  : {row['feid']}")
        print(f"  Published   : {pub_date}")
        print(f"  Match Score : {round(score * 100, 1)}%")
        print()

        # Title — bold-ish via caps
        print(f"  TITLE:")
        say(f"  {row['title']}")
        print()

        # Summary — wrapped neatly
        summary_text = str(row["summary"])[:500].strip()
        if summary_text and summary_text.lower() != "nan":
            print("  SUMMARY:")
            for line in textwrap.wrap(summary_text, width=96):
                print(f"    {line}")
            print()

        # Body preview
        body_text = re.sub(r"<.*?>", " ", str(row["body"]))
        body_text = re.sub(r"\s+", " ", body_text).strip()[:600]
        if body_text and body_text.lower() != "nan":
            print("  ARTICLE PREVIEW:")
            for line in textwrap.wrap(body_text, width=96):
                print(f"    {line}")
            print()

    print("-" * 100)
    say("💡 Tip: You can search using plain sentences like \"latest startup deals in 2024\" or just keywords.")


# =====================================================
# MAIN SEARCH LOOP
# =====================================================

banner("SMART ARTICLE SEARCH ENGINE  —  Powered by AI + NLP")
say(random.choice(GREET_MESSAGES))
print()
say("You can type queries like:")
say("  • \"startup funding news\"")
say("  • \"Who invested in Byju's?\"")
say("  • \"latest mergers and acquisitions 2024\"")
say("  • \"technology companies in Bangalore\"")
print()
say("Type  exit  or  quit  to stop.")

# Remember recent searches for context
search_history = []

while True:

    try:
        print()
        query_text = input("  🔎 What would you like to read about?  ").strip()
    except (KeyboardInterrupt, EOFError):
        print()
        say(random.choice(FAREWELL_MESSAGES))
        break

    if not query_text:
        say("Please enter something to search for — don't be shy! 😊")
        continue

    if query_text.lower() in ("exit", "quit", "bye", "goodbye", "q"):
        say(random.choice(FAREWELL_MESSAGES))
        break

    # Show history shortcut
    if query_text.lower() in ("history", "recent", "last"):
        if not search_history:
            say("You haven't searched for anything yet in this session.")
        else:
            say("Your recent searches:")
            for i, h in enumerate(search_history[-5:], 1):
                print(f"  {i}. {h}")
        continue

    search_history.append(query_text)

    hybrid_search(query_text, top_k=5)


# =====================================================
# CLOSE CONNECTION
# =====================================================

conn.close()
say("\n👋  Search session ended. Database connection closed.")