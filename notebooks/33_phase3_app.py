# Databricks notebook source
# MAGIC %md
# MAGIC # 33 · Phase 3 — Deploy the Forecast Intelligence app (Databricks Apps)
# MAGIC
# MAGIC The `app/` folder in the code package contains a Streamlit app with four tabs:
# MAGIC **Issues & explanations** (with evidence labels), **Ask** (questions answered from governed tools), **What-if** (sliders over `fi_what_if`) and **Approvals** (human-in-the-loop).
# MAGIC
# MAGIC ### Steps (UI)
# MAGIC 1. Workspace → **Import** the `app` folder (or sync it with a Git folder).
# MAGIC 2. **Compute → Apps → Create app → Custom**. Name it `forecast-intel`.
# MAGIC 3. Add resources: the **SQL warehouse** (key `sql-warehouse`, permission *Can use*) and the **serving endpoint** in `FI_LLM_ENDPOINT` (*Can query*).
# MAGIC 4. Deploy from the `app` folder. The first deploy takes a few minutes.
# MAGIC 5. Grant the app's service principal access (run the next cell, replacing the principal name shown on the app's *Authorization* tab).
# MAGIC
# MAGIC **Free Edition limits:** up to 3 apps per account, and an app stops automatically 24 hours after it was started or deployed. Restart it before a demo.
# MAGIC In the client workspace, use on-behalf-of-user authorisation so each user sees only what Unity Catalog allows them to see.

# COMMAND ----------

# DATABRICKS-ONLY: grants for the app's service principal (replace the name)
SP = "app-forecast-intel-service-principal"
for stmt in [f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `{SP}`",
             f"GRANT USE SCHEMA, SELECT, EXECUTE ON SCHEMA {CATALOG}.{SCHEMA} TO `{SP}`",
             f"GRANT MODIFY ON TABLE {fqn('gold_recommendations')} TO `{SP}`",
             f"GRANT MODIFY ON TABLE {fqn('recommendation_audit')} TO `{SP}`"]:
    spark.sql(stmt)
