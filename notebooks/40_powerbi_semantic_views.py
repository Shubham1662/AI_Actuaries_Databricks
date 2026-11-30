# Databricks notebook source
# MAGIC %md
# MAGIC # 40 · Power BI views
# MAGIC Stable, business-named views for Power BI. Power BI connects to these views, never to the raw gold tables, so the gold tables can change without breaking reports.
# MAGIC
# MAGIC | View | Power BI use | Join keys to the existing model |
# MAGIC |---|---|---|
# MAGIC | `pbi_variance` | Variance columns next to the existing Forecast Summary matrix | month, level, member, component_code |
# MAGIC | `pbi_insight_cards` | "Insights" page: card list filtered by category | report_month |
# MAGIC | `pbi_alerts` | Alert matrix with severity colours; drill-through source | month, level, member, component_code |
# MAGIC | `pbi_margin_bridge` | Waterfall visual | basis, period, level, member |
# MAGIC | `pbi_issue_explanations` | Drill-through "Why?" page | issue_id, component_code |
# MAGIC | `pbi_explanation_drivers` | One row per driver, with its evidence label | issue_id |
# MAGIC | `pbi_recommendations` | "Actions" page: **approved only** by default (`is_visible_to_leadership`) | issue_id |
# MAGIC | `pbi_exec_summary` | Smart-narrative style text box | report_month |

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

views = {
 "pbi_variance": f"""SELECT month, basis, forecast_version, level, member, component_code, component_name, statement, benefit,
       actual_total, forecast_total, variance_total, variance_pct, actual_pmpm, forecast_pmpm, variance_pmpm, variance_points,
       favorability, volume_effect, rate_effect, is_preliminary, claims_completion_pct, sort_order
     FROM {fqn('gold_forecast_variance')}""",
 "pbi_insight_cards": f"""SELECT report_month, period, basis, category, category_order, priority, level, member, component_code,
       component_name, favorability, coalesce(insight_text_ai, insight_text) AS insight, insight_text AS insight_template, evidence_type
     FROM {fqn('gold_insight_cards')}""",
 "pbi_alerts": f"""SELECT alert_id, month, level, member, component_code, component_name, favorability, severity, sev_rank, alert_types,
       variance_total, variance_pct, variance_points, streak_months, is_preliminary FROM {fqn('gold_alerts')}""",
 "pbi_margin_bridge": f"""SELECT basis, period, level, member, step_order, step_name, margin_impact,
       CASE WHEN step_code IN ('FORECAST_MARGIN','ACTUAL_MARGIN') THEN 'Total' WHEN margin_impact >= 0 THEN 'Increase' ELSE 'Decrease' END AS step_type
     FROM {fqn('gold_margin_bridge')}""",
 "pbi_issue_explanations": f"""SELECT p.issue_id, p.month, p.level, p.member, p.component_code, p.component_name, p.issue_role, p.priority,
       p.priority_score, p.impact_usd, e.headline, e.what_happened, e.business_impact, e.confidence, e.generated_by, e.grounding_pass, e.review_status
     FROM {fqn('gold_issue_priority')} p JOIN {fqn('gold_llm_explanations')} e USING (issue_id)""",
 "pbi_explanation_drivers": f"""SELECT issue_id, d.statement, d.evidence_type,
       CASE d.evidence_type WHEN 'DATA_SUPPORTED' THEN 1 WHEN 'POSSIBLE_EXPLANATION' THEN 2 ELSE 3 END AS evidence_rank
     FROM {fqn('gold_llm_explanations')}
     LATERAL VIEW explode(from_json(drivers_json, 'array<struct<statement:string,evidence_type:string,evidence_refs:array<string>>>')) t AS d""",
 "pbi_recommendations": f"""SELECT rec_id, issue_id, title, action, owner, rationale, expected_impact_usd, impact_type, assumptions,
       status, reviewer, decision_ts, decision_comment, status = 'Approved' AS is_visible_to_leadership
     FROM {fqn('gold_recommendations')}""",
 "pbi_exec_summary": f"""SELECT report_month, latest_complete_month, summary_markdown, generated_by, grounding_pass, created_ts
     FROM {fqn('gold_exec_summary')}""",
}
for name, body in views.items():
    spark.sql(f"CREATE OR REPLACE VIEW {fqn(name)} AS {body}")
    print(f"{name:26s} {spark.table(fqn(name)).count():>7,} rows")
