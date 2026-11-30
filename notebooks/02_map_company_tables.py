# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Map company tables into the FI input shapes (use instead of `01` for real data)
# MAGIC
# MAGIC Notebooks `10`–`40` only read the nine input tables below. To run on real data, **do not change those notebooks**:
# MAGIC create the nine inputs here as views (or tables) over your company's forecast tables, run the validation cell, then run `10` onward.
# MAGIC
# MAGIC | Input | Grain | Required columns |
# MAGIC |---|---|---|
# MAGIC | `dim_plan` | lowest forecast tier | plan_id, tier1_region, tier2_market, tier3_contract, tier4_plan, product |
# MAGIC | `dim_component` | P&L line | component_code, component_name, parent_code, level, sort_order, statement, favorable_direction, is_calculated, materiality_pct, materiality_abs_usd, benefit |
# MAGIC | `dim_forecast_version` | version | forecast_version, version_type ('Budget…' or 'Reforecast'), created_month, horizon_start, horizon_end, is_latest, description |
# MAGIC | `fact_actual_drivers` | plan × month | month, plan_id, member_months, county_rate, risk_score, inpatient_admits, claims_completion_pct, is_preliminary |
# MAGIC | `fact_actual_components` | plan × month × leaf line | month, plan_id, component_code, amount (USD, total not PMPM) |
# MAGIC | `fact_forecast_drivers` | version × plan × month | forecast_version, forecast_created_month + the driver columns |
# MAGIC | `fact_forecast_components` | version × plan × month × leaf line | forecast_version, forecast_created_month, month, plan_id, component_code, amount |
# MAGIC | `fact_business_events` | event | event_id, event_month, tier1_region, tier2_market, product, event_type, description, related_components, source |
# MAGIC | `kb_documents` | document | doc_id, title, doc_type, effective_date, scope, body |
# MAGIC
# MAGIC Every `<…>` below is a placeholder. Replace it with your source table and column names.
# MAGIC Keep **amounts as totals in USD** (the pipeline computes PMPM), and **month as the first day of the coverage month** (DATE).

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

SRC = "<source_catalog>.<source_schema>"     # where the company's actuarial forecast tables live (read-only is enough)

# COMMAND ----------

# MAGIC %md ## 1 · Hierarchy and versions

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW {fqn('dim_plan')} AS
SELECT CAST(<plan_key> AS STRING)      AS plan_id,
       <tier1_col>                     AS tier1_region,
       <tier2_col>                     AS tier2_market,
       <tier3_col>                     AS tier3_contract,
       <tier4_col>                     AS tier4_plan,
       <product_col>                   AS product
FROM {SRC}.<plan_hierarchy_table>
""")

spark.sql(f"""
CREATE OR REPLACE VIEW {fqn('dim_forecast_version')} AS
SELECT <version_col> AS forecast_version,
       CASE WHEN <is_budget_flag> THEN 'Budget' ELSE 'Reforecast' END AS version_type,
       CAST(<created_date_col> AS DATE) AS created_month,
       CAST(<horizon_start_col> AS DATE) AS horizon_start,
       CAST(<horizon_end_col> AS DATE)   AS horizon_end,
       <is_latest_flag> AS is_latest,
       <description_col> AS description
FROM {SRC}.<forecast_version_table>
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Component catalogue and roll-up
# MAGIC Build `dim_component` from the Power BI matrix definition, **with the actuarial team**. Start from the synthetic `dim_component` (`01` builds it) and edit codes, names, parents, sort order and thresholds.
# MAGIC Leaf lines (`is_calculated = false`) must match the `component_code` values in the fact tables. Subtotals and KPIs are rebuilt by notebook `10`.
# MAGIC If the client's KPI definitions differ (for example, admin inside underwriting margin), edit the `kpis` dictionary in `10`, step 1.

# COMMAND ----------

# Option A: maintain the catalogue as a CSV in the repo and load it
# comp = pd.read_csv("../config/dim_component.csv"); save_table(comp, "dim_component", "P&L component catalogue (client)")
# Option B: a governed table owned by the actuarial team
# spark.sql(f"CREATE OR REPLACE VIEW {fqn('dim_component')} AS SELECT * FROM {SRC}.<component_catalogue_table>")

# COMMAND ----------

# MAGIC %md ## 3 · Facts (actuals and forecasts)

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW {fqn('fact_actual_components')} AS
SELECT CAST(date_trunc('MONTH', <coverage_month_col>) AS DATE) AS month,
       CAST(<plan_key> AS STRING) AS plan_id,
       <component_code_col>       AS component_code,      -- map source line names to component codes (CASE or a mapping table)
       CAST(SUM(<amount_total_col>) AS DOUBLE) AS amount     -- totals, not PMPM
FROM {SRC}.<actuals_table>
WHERE <basis_col> = 'Coverage Month'                     -- match the dashboard's "Column Choice"
GROUP BY ALL
""")

spark.sql(f"""
CREATE OR REPLACE VIEW {fqn('fact_actual_drivers')} AS
SELECT CAST(date_trunc('MONTH', <coverage_month_col>) AS DATE) AS month,
       CAST(<plan_key> AS STRING) AS plan_id,
       CAST(<member_months_col> AS BIGINT) AS member_months,
       <county_rate_col>  AS county_rate,                 -- NULL if not available (revenue driver split is then skipped)
       <risk_score_col>   AS risk_score,
       <inpatient_admits_col> AS inpatient_admits,        -- NULL if not available
       COALESCE(<completion_factor_col>, 1.0) AS claims_completion_pct,   -- from reserving/IBNR completion factors
       COALESCE(<completion_factor_col>, 1.0) < 1.0 AS is_preliminary
FROM {SRC}.<membership_and_drivers_table>
""")

spark.sql(f"""
CREATE OR REPLACE VIEW {fqn('fact_forecast_components')} AS
SELECT <version_col> AS forecast_version, CAST(<created_date_col> AS DATE) AS forecast_created_month,
       CAST(date_trunc('MONTH', <coverage_month_col>) AS DATE) AS month, CAST(<plan_key> AS STRING) AS plan_id,
       <component_code_col> AS component_code, CAST(SUM(<amount_total_col>) AS DOUBLE) AS amount
FROM {SRC}.<forecast_table>
GROUP BY ALL
""")

spark.sql(f"""
CREATE OR REPLACE VIEW {fqn('fact_forecast_drivers')} AS
SELECT <version_col> AS forecast_version, CAST(<created_date_col> AS DATE) AS forecast_created_month,
       CAST(date_trunc('MONTH', <coverage_month_col>) AS DATE) AS month, CAST(<plan_key> AS STRING) AS plan_id,
       CAST(<member_months_col> AS BIGINT) AS member_months, <county_rate_col> AS county_rate,
       <risk_score_col> AS risk_score, <inpatient_admits_col> AS inpatient_admits
FROM {SRC}.<forecast_drivers_table>
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Context (optional at first)
# MAGIC Start with empty tables and fill them over time from the contracting tracker, CMS notices, PBM reports and finance journals.
# MAGIC Without them, explanations rely on data splits only, which is still valid.

# COMMAND ----------

spark.sql(f"""CREATE TABLE IF NOT EXISTS {fqn('fact_business_events')} (event_id STRING, event_month DATE, tier1_region STRING,
              tier2_market STRING, product STRING, event_type STRING, description STRING, related_components STRING, source STRING)""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {fqn('kb_documents')} (doc_id STRING, title STRING, doc_type STRING, effective_date DATE,
              scope STRING, body STRING)""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Validate before running `10`
# MAGIC Every check must pass. The last one is the most important: it reconciles one month to the number on the Power BI dashboard.

# COMMAND ----------

checks = {
 "leaf codes in facts are all in dim_component":
   f"SELECT COUNT(DISTINCT component_code) FROM {fqn('fact_actual_components')} WHERE component_code NOT IN (SELECT component_code FROM {fqn('dim_component')})",
 "every fact plan exists in dim_plan":
   f"SELECT COUNT(DISTINCT plan_id) FROM {fqn('fact_actual_components')} WHERE plan_id NOT IN (SELECT plan_id FROM {fqn('dim_plan')})",
 "no duplicate driver rows":
   f"SELECT COUNT(*) FROM (SELECT month, plan_id, COUNT(*) c FROM {fqn('fact_actual_drivers')} GROUP BY ALL HAVING c > 1)",
 "months are first-of-month":
   f"SELECT COUNT(*) FROM {fqn('fact_actual_components')} WHERE day(month) <> 1",
 "every forecast version is in dim_forecast_version":
   f"SELECT COUNT(DISTINCT forecast_version) FROM {fqn('fact_forecast_components')} WHERE forecast_version NOT IN (SELECT forecast_version FROM {fqn('dim_forecast_version')})",
 "member months are positive":
   f"SELECT COUNT(*) FROM {fqn('fact_actual_drivers')} WHERE member_months <= 0",
}
bad = {name: spark.sql(q).first()[0] for name, q in checks.items()}
for name, n in bad.items():
    print(("OK   " if n == 0 else "FAIL ") + f"{name}: {n}")
assert all(n == 0 for n in bad.values()), "Fix the failed checks before running notebook 10"

# COMMAND ----------

# Dashboard tie-out: put one month's Total membership and Total revenue PMPM from the Power BI matrix here, then run notebook 10
# and compare with gold_component_monthly (Section 7 of the deployment handbook).
DASHBOARD_MONTH, DASHBOARD_MEMBER_MONTHS = "<YYYY-MM-01>", None
if DASHBOARD_MEMBER_MONTHS:
    mm = spark.sql(f"SELECT SUM(member_months) FROM {fqn('fact_actual_drivers')} WHERE month = DATE'{DASHBOARD_MONTH}'").first()[0]
    print(f"Member months: data {mm:,.0f} vs dashboard {DASHBOARD_MEMBER_MONTHS:,.0f}")
