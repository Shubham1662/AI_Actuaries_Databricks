# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Config — Forecast Intelligence (FI)  · v2 (enterprise-ready)
# MAGIC Shared settings for every notebook. Each notebook starts with `%run ./00_config`.
# MAGIC
# MAGIC **v2 changes:** settings come from **notebook widgets** (or job parameters) instead of being hard-coded,
# MAGIC the reporting month and forecast versions are **derived from the data**, and schema creation no longer fails when you lack `CREATE SCHEMA`.
# MAGIC
# MAGIC | Widget / job parameter | Free Edition | Company workspace (example) |
# MAGIC |---|---|---|
# MAGIC | `catalog` | `workspace` | `actuarial_dev` (a catalog you were granted) |
# MAGIC | `schema` | `forecast_intel` | `forecast_intel` (often pre-created by the platform team) |
# MAGIC | `llm_endpoint` | `databricks-meta-llama-3-3-70b-instruct` | the endpoint your AI policy approves (see **Serving**) |
# MAGIC | `use_llm` | `true` | `false` until the LLM is approved |
# MAGIC | `report_month` | blank = latest month in the data | blank, or `YYYY-MM-01` to re-run a past month |

# COMMAND ----------

import os, json, math
import pandas as pd
from datetime import date

# Running inside Databricks? (False when the local test runner executes these notebooks.)
IS_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ

def _param(name, default):
    """Read a notebook widget / job parameter; fall back to env var, then default."""
    try:
        dbutils.widgets.text(name, default)
        v = dbutils.widgets.get(name).strip()
        return v if v != "" else default
    except NameError:                       # local runner: no dbutils
        return os.environ.get(f"FI_{name.upper()}", default)

CATALOG = _param("catalog", "workspace")
SCHEMA = _param("schema", "forecast_intel")

# LLM settings. Phase 1 uses the LLM only for an optional rewording step.
USE_LLM = IS_DATABRICKS and _param("use_llm", "true").lower() == "true"
LLM_ENDPOINT = _param("llm_endpoint", "databricks-meta-llama-3-3-70b-instruct")   # alternative: databricks-gpt-oss-120b
EMBEDDING_ENDPOINT = _param("embedding_endpoint", "databricks-gte-large-en")
AI_SEARCH_ENDPOINT = _param("ai_search_endpoint", "fi-search-endpoint")
MLFLOW_EXPERIMENT = _param("mlflow_experiment", "")   # blank = /Users/<you>/forecast_intel

# Claims younger than this completion level are "preliminary" (paid claims still developing).
MIN_CLAIMS_COMPLETION = float(_param("min_claims_completion", "0.97"))

def fqn(name: str) -> str:
    """Fully qualified Unity Catalog name: catalog.schema.table"""
    return f"{CATALOG}.{SCHEMA}.{name}"

def save_table(df, name: str, comment: str = None, types: dict = None):
    """Overwrite a managed (Delta) table. Accepts Spark or pandas input.
    `types` forces column types, e.g. {"decision_ts": "timestamp"}; otherwise all-empty columns become STRING."""
    from pyspark.sql import functions as F
    if not hasattr(df, "write"):
        df = df.copy()
        for c in df.columns:                         # keep missing text as NULL (not the string "NaN")
            if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
                df[c] = df[c].astype(object).where(df[c].notna(), None)
        cols = list(df.columns)
        empty = [c for c in cols if df[c].isna().all()]
        sdf = spark.createDataFrame(df.drop(columns=empty))
        for c in empty:
            sdf = sdf.withColumn(c, F.lit(None).cast((types or {}).get(c, "string")))
        df = sdf.select(*cols)
    for c, t in (types or {}).items():
        if c in df.columns:
            df = df.withColumn(c, F.col(c).cast(t))
    (df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fqn(name)))
    if comment:
        try:
            spark.sql(f"COMMENT ON TABLE {fqn(name)} IS {json.dumps(comment)}")
        except Exception:
            try:
                spark.sql(f"ALTER TABLE {fqn(name)} SET TBLPROPERTIES ('comment' = {json.dumps(comment)})")
            except Exception:
                pass                                 # comments are nice-to-have; never fail the run for them
    return fqn(name)

# Schema: create it if allowed; otherwise expect the platform team to have created it.
try:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
except Exception as e:
    print(f"Could not create schema {CATALOG}.{SCHEMA} ({type(e).__name__}); assuming it already exists.")
spark.sql(f"USE CATALOG {CATALOG}") if CATALOG != "spark_catalog" else None
spark.sql(f"USE SCHEMA {SCHEMA}") if CATALOG != "spark_catalog" else spark.sql(f"USE {CATALOG}.{SCHEMA}")

# Reporting period and forecast versions: derived from the data when the tables exist.
REPORT_MONTH, LATEST_FORECAST, BUDGET_VERSION = _param("report_month", ""), None, None
def refresh_periods():
    """Sets REPORT_MONTH (latest actual month unless overridden), LATEST_FORECAST and BUDGET_VERSION."""
    global REPORT_MONTH, LATEST_FORECAST, BUDGET_VERSION
    try:
        if not REPORT_MONTH:
            REPORT_MONTH = str(spark.sql(f"SELECT MAX(month) m FROM {fqn('fact_actual_drivers')}").first().m)
        fv = spark.table(fqn("dim_forecast_version")).toPandas()
        LATEST_FORECAST = fv.sort_values("created_month").forecast_version.iloc[-1]
        bud = fv[fv.version_type.str.startswith("Budget")].sort_values("created_month")
        BUDGET_VERSION = bud.forecast_version.iloc[-1] if len(bud) else LATEST_FORECAST
    except Exception:
        pass                                        # tables not built yet (first run of 01)
refresh_periods()

print(f"FI config → {CATALOG}.{SCHEMA} | report month {REPORT_MONTH or '(after data load)'} | "
      f"latest forecast {LATEST_FORECAST} | LLM {LLM_ENDPOINT if USE_LLM else 'off'}")
