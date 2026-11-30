# Forecast Intelligence (FI) — code package (v2, enterprise-ready)

AI insights layer on top of a Medicare Advantage + Part D forecast (Power BI "Forecast Summary"), built on Databricks.
All data is synthetic. See the handbook doc for the full walkthrough.

## Contents

```
notebooks/                       Databricks notebook sources (.py) — import via Workspace → Import
  00_config.py                   catalog/schema, model endpoints, thresholds, save_table helper
  02_map_company_tables.py       v2: template views mapping company tables into the 9 input shapes + validation checks
  01_generate_synthetic_data.py  9 tables: dim_plan, dim_component, dim_forecast_version, fact_actual_drivers,
                                 fact_actual_components, fact_forecast_drivers, fact_forecast_components,
                                 fact_business_events, kb_documents
  10_phase1_variance_and_alerts  roll-up map, gold_component_monthly, gold_forecast_variance, gold_variance_trend, gold_alerts
  11_phase1_insight_cards        gold_insight_cards (+ optional ai_query rewrite)
  20_phase2_driver_analysis      margin bridge, volume/mix/rate, revenue & inpatient drivers, contributors, correlations
  21_phase2_risk_and_priority    error history, Isolation Forest, 3-month outlook, event matches, issue priority
  22_phase2_llm_explanations     evidence packages → LLM (JSON schema) → validator → gold_llm_explanations
  30_phase3_knowledge_base       kb_chunks, AI Search (Vector Search) index, TF-IDF fallback
  31_phase3_tools_and_agents     what-if simulator (Python + SQL), UC function tools, specialist agents + supervisor, MCP
  32_phase3_exec_summary_and_hitl recommendations, approval + audit, executive summary, MLflow evaluation
  33_phase3_app                  deploy steps and grants for the Databricks App
  40_powerbi_semantic_views      pbi_* views for Power BI
app/                             Streamlit Databricks App (Issues · Ask · What-if · Approvals)
resources/forecast_intel_job.yml Lakeflow Job (Asset Bundle) for the monthly refresh
databricks.yml                   Asset Bundle targets: free / client
samples/                         evidence package, illustrative LLM output, validator results
tools/local_run.py               runs the notebooks locally with PySpark (used to test this package)
```

## v2 changes (enterprise workspace)
Widgets/job parameters for catalog, schema and LLM settings; periods and versions derived from data; pandas 1.5 compatibility;
SQL-function parameter fix (fi_what_if p_* parameters); QUALIFY instead of LIMIT on a parameter; generic scenarios and
recommendation playbook; typed approval columns and parameter markers; LLM JSON fallbacks; explicit MLflow experiment;
app run() for writes; company_dev / company_prod bundle targets. Details: Enterprise Deployment Handbook, Section 2.

## Run order (Databricks Free Edition)

1. Import `notebooks/` into a workspace folder. Attach each notebook to **Serverless**.
2. Run `01` once, then `10 → 11 → 20 → 21 → 22 → 30 → 31 → 32 → 40`.
3. Phase 3 extras: the AI Search index (in `30`), UC functions (in `31`), the app (in `33`), the job (`databricks bundle deploy`).

Cells whose first line contains `DATABRICKS-ONLY` need workspace services (LLM endpoints, AI Search, UC functions, MCP, Delta UPDATE).
Everything else also runs locally: `python tools/local_run.py 01_generate_synthetic_data.py 10_phase1_variance_and_alerts.py ...`
(needs Java 17+, `pip install pyspark pandas numpy scipy scikit-learn`).

## Tested

Full local run (01 → 40) completes in about 90 seconds with no errors. Built-in checks:
- member months reconcile between the drivers table and the gold layer
- the margin bridge and the volume/mix/rate split add back exactly to the variance
- the SQL what-if function matches the Python simulator
- every explanation passes the number-grounding validator
