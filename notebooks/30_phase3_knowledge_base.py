# Databricks notebook source
# MAGIC %md
# MAGIC # 30 · Phase 3 — Knowledge base for retrieval (RAG)
# MAGIC
# MAGIC Numbers live in tables, but the *context* that explains them lives in documents: reforecast memos, contracting updates, CMS notices, methodology.
# MAGIC This notebook makes that context searchable for the agents.
# MAGIC
# MAGIC | Step | Free Edition | Client workspace |
# MAGIC |---|---|---|
# MAGIC | Source documents | `kb_documents` (9 synthetic memos) | SharePoint / Volumes, parsed with `ai_parse_document` |
# MAGIC | Past explanations | `gold_llm_explanations` (once approved) | Same, so last quarter's answers become searchable history |
# MAGIC | Chunks | `kb_chunks` (Delta, Change Data Feed on) | Same |
# MAGIC | Index | **AI Search** (formerly Vector Search) Delta Sync index, managed embeddings `databricks-gte-large-en` | Same, on a storage-optimised endpoint if large |
# MAGIC | Fallback | TF-IDF retriever in Python (no endpoint needed) | Not needed |
# MAGIC
# MAGIC **Free Edition limit:** one AI Search endpoint with one search unit, and no Direct Vector Access. A Delta Sync index with managed embeddings works within this limit.
# MAGIC If you already used the endpoint in another project, reuse it: set `AI_SEARCH_ENDPOINT` in `00_config` to its name.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import pandas as pd, json, re

docs = spark.table(fqn("kb_documents")).toPandas()
expl = spark.table(fqn("gold_llm_explanations")).toPandas()

# Past explanations become documents too, so the agent can answer "has this happened before?"
hist_docs = pd.DataFrame({
    "doc_id": "EXPL-" + expl.issue_id.str.replace("|", "-", regex=False),
    "title": "Variance explanation: " + expl.headline,
    "doc_type": "Variance explanation (" + expl.review_status + ")",
    "effective_date": pd.to_datetime(expl.issue_id.str[:7] + "-01").dt.date,
    "scope": expl.issue_id.str.split("|").str[2],
    "body": expl.what_happened + " Drivers: " + expl.drivers_json.apply(lambda j: " ".join(d["statement"] for d in json.loads(j))),
})
all_docs = pd.concat([docs, hist_docs], ignore_index=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Chunking
# MAGIC Memos are short, so chunks are about 700 characters on sentence boundaries, with one sentence of overlap.
# MAGIC The title is prefixed to every chunk so each chunk still makes sense on its own when it is retrieved.

# COMMAND ----------

def chunk(text, size=700):
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    out, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s])) > size:
            out.append(" ".join(cur)); cur = cur[-1:]          # one-sentence overlap
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out

rows = []
for d in all_docs.itertuples():
    for k, c in enumerate(chunk(d.body)):
        rows.append(dict(chunk_id=f"{d.doc_id}-{k:02d}", doc_id=d.doc_id, title=d.title, doc_type=d.doc_type,
                         effective_date=d.effective_date, scope=d.scope if isinstance(d.scope, str) else "All",
                         chunk_text=f"{d.title}. {c}"))
chunks = pd.DataFrame(rows)
save_table(chunks, "kb_chunks", "Retrieval chunks from memos and past explanations")
try:   # Delta Sync indexes need Change Data Feed on the source table
    spark.sql(f"ALTER TABLE {fqn('kb_chunks')} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
except Exception as e:
    print("CDF not set (expected in the local test run):", type(e).__name__)
print(len(chunks), "chunks from", len(all_docs), "documents")

# COMMAND ----------

# DATABRICKS-ONLY: create (or reuse) the AI Search endpoint and a Delta Sync index with managed embeddings
# %pip install databricks-vectorsearch   ← run once in a cell above if the import fails; the package name may change after the AI Search rename
from databricks.vector_search.client import VectorSearchClient
vsc = VectorSearchClient(disable_notice=True)
if AI_SEARCH_ENDPOINT not in [e["name"] for e in vsc.list_endpoints().get("endpoints", [])]:
    vsc.create_endpoint_and_wait(name=AI_SEARCH_ENDPOINT, endpoint_type="STANDARD")
INDEX = fqn("kb_chunks_index")
try:
    idx = vsc.get_index(AI_SEARCH_ENDPOINT, INDEX)
    idx.sync()
except Exception:
    idx = vsc.create_delta_sync_index_and_wait(
        endpoint_name=AI_SEARCH_ENDPOINT, index_name=INDEX, source_table_name=fqn("kb_chunks"),
        pipeline_type="TRIGGERED", primary_key="chunk_id", embedding_source_column="chunk_text",
        embedding_model_endpoint_name=EMBEDDING_ENDPOINT)
res = idx.similarity_search(query_text="Why did Central risk scores drop?", columns=["chunk_id", "title", "chunk_text"], num_results=3)
for r in res["result"]["data_array"]:
    print(r[1], "→", r[2][:160])

# COMMAND ----------

# DATABRICKS-ONLY: the same search from SQL — this is what the agent's UC function will wrap
display(spark.sql(f"""
SELECT chunk_id, title, search_score
FROM vector_search(index => '{fqn('kb_chunks_index')}', query_text => 'Part B drug spend increase', num_results => 3)
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Fallback retriever (TF-IDF)
# MAGIC Used by the local test run, and as a backup when the Free Edition search endpoint has hit its daily quota.
# MAGIC It is less accurate than embeddings on paraphrased questions, but fine for a demo with 9 memos.

# COMMAND ----------

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit(chunks.chunk_text)
_mat = _vec.transform(chunks.chunk_text)

def retrieve_tfidf(query, k=3):
    sims = cosine_similarity(_vec.transform([query]), _mat).ravel()
    top = sims.argsort()[::-1][:k]
    return [dict(chunk_id=chunks.chunk_id.iloc[i], title=chunks.title.iloc[i], score=round(float(sims[i]), 3),
                 text=chunks.chunk_text.iloc[i]) for i in top]

for q in ["Why did Central risk scores drop?", "Part B drug spend increase", "Is the October saving real?"]:
    print(f"\nQ: {q}")
    for r in retrieve_tfidf(q):
        print(f"  {r['score']:.2f}  {r['title']}")
