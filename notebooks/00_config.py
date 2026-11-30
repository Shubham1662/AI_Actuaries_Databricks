# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Config — Forecast Intelligence (FI)
# MAGIC Shared settings for every notebook. Each notebook starts with `%run ./00_config`.
# MAGIC
# MAGIC | Setting | Free Edition default | Client workspace |
# MAGIC |---|---|---|
# MAGIC | `CATALOG` | `workspace` (Free Edition's default catalog) | e.g. `actuarial_prod` |
# MAGIC | `SCHEMA` | `forecast_intel` | e.g. `forecast_intel` |
# MAGIC | `LLM_ENDPOINT` | `databricks-meta-llama-3-3-70b-instruct` | the client's approved model |
# MAGIC
# MAGIC Model endpoint names change often. Check **Serving** in the left menu and paste a name that is listed there.

# COMMAND ----------

import os, json, math
import pandas as pd
from datetime import date

# Running inside Databricks? (False when the local test runner executes these notebooks.)
IS_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ

CATALOG = os.environ.get("FI_CATALOG", "workspace")
SCHEMA = os.environ.get("FI_SCHEMA", "forecast_intel")

# LLM settings. Phase 1 uses the LLM only for an optional one-line rewrite.
USE_LLM = IS_DATABRICKS
LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"   # alternative: "databricks-gpt-oss-120b"
EMBEDDING_ENDPOINT = "databricks-gte-large-en"
AI_SEARCH_ENDPOINT = "fi-search-endpoint"   # Free Edition allows one endpoint

# Reporting period. The latest closed month in the synthetic data is Oct 2026.
REPORT_MONTH = "2026-10-01"
LATEST_FORECAST = "RF2026Q3"   # Q3 reforecast (covers Jul 2026 - Jun 2027)
BUDGET_VERSION = "BUD2026"

# Claims younger than this completion level are "preliminary" (paid claims still developing).
MIN_CLAIMS_COMPLETION = 0.97

def fqn(name: str) -> str:
    """Fully qualified Unity Catalog name: catalog.schema.table"""
    return f"{CATALOG}.{SCHEMA}.{name}"

def save_table(df, name: str, comment: str = None):
    """Overwrite a managed table (Delta on Databricks). Works with Spark or pandas input."""
    if not hasattr(df, "write"):                     # pandas → Spark (all-empty columns become STRING)
        from pyspark.sql import functions as F
        df = df.copy()
        for c in df.columns:                         # keep missing text as NULL (not the string "NaN")
            if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
                df[c] = df[c].astype(object).where(df[c].notna(), None)
        cols = list(df.columns)
        empty = [c for c in cols if df[c].isna().all()]
        sdf = spark.createDataFrame(df.drop(columns=empty))
        for c in empty:
            sdf = sdf.withColumn(c, F.lit(None).cast("string"))
        df = sdf.select(*cols)
    (df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fqn(name)))
    if comment:
        try:
            spark.sql(f"ALTER TABLE {fqn(name)} SET TBLPROPERTIES ('comment' = {json.dumps(comment)})")
        except Exception:
            pass
    return fqn(name)

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"USE {CATALOG}.{SCHEMA}")
print(f"FI config loaded → {CATALOG}.{SCHEMA} | LLM: {LLM_ENDPOINT if USE_LLM else 'off (local run)'}")
