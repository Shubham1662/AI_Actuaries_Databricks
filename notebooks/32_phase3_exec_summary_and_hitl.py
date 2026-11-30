# Databricks notebook source
# MAGIC %md
# MAGIC # 32 · Phase 3 — Recommendations, human approval, executive summary, evaluation
# MAGIC
# MAGIC | Table | Purpose |
# MAGIC |---|---|
# MAGIC | `gold_recommendations` | Proposed actions with owner, evidence, $ exposure or benefit, assumptions, and approval status |
# MAGIC | `recommendation_audit` | Append-only log of every decision: who, when, what, why |
# MAGIC | `gold_exec_summary` | Monthly executive summary (markdown), built only from approved or calculated facts |
# MAGIC
# MAGIC **Human-in-the-loop rule:** a recommendation is visible to leadership (Power BI "Actions" page, executive summary) only after an owner marks it *Approved*.
# MAGIC Rejected items stay in the audit log with the reason, which becomes feedback for the next cycle.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import pandas as pd, numpy as np, json
from datetime import datetime

T = lambda n: spark.table(fqn(n)).toPandas()
pri, expl, scen, cards = T("gold_issue_priority"), T("gold_llm_explanations"), T("gold_scenarios"), T("gold_insight_cards")
var = T("gold_forecast_variance")
var["month"] = pd.to_datetime(var.month)
LATEST_COMPLETE = pd.Timestamp(spark.sql(f"SELECT MAX(month) m FROM {fqn('fact_actual_drivers')} WHERE claims_completion_pct >= {MIN_CLAIMS_COMPLETION}").first().m)
REPORT = pd.Timestamp(REPORT_MONTH)
S = scen.set_index("scenario")
def M(x): return f"${abs(x)/1e6:,.1f}M"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Recommendation candidates (rules → optional LLM wording)
# MAGIC A playbook maps each *type* of driver to an action and an owner. The $ figure is always taken from a scenario in `gold_scenarios` and labelled either:
# MAGIC * **Exposure if unaddressed**: what the issue costs over the reforecast horizon if the current run-rate persists
# MAGIC * **Estimated benefit (assumption-based)**: what the action could recover, with its assumption stated

# COMMAND ----------

P = pri[pri.issue_role.str.startswith("Driver") & pri.priority.isin(["P1", "P2"])]
def issue(code, member=None):
    x = P[(P.component_code == code) & ((P.member == member) if member else True)]
    return x.issue_id.iloc[0] if len(x) else None

recs = []
def rec(rid, issue_id, title, action, owner, rationale, impact, impact_type, assumptions, evidence):
    if issue_id is None:
        return
    recs.append(dict(rec_id=rid, issue_id=issue_id, title=title, action=action, owner=owner, rationale=rationale,
                     expected_impact_usd=float(impact), impact_type=impact_type, assumptions=assumptions,
                     evidence_refs=evidence, created_by="rules playbook", created_ts=datetime(2026, 11, 12, 7, 0),
                     status="Pending review", reviewer=None, decision_ts=None, decision_comment=None))

rec("R1", issue("FFS_INPATIENT", "Central"), "Reflect the Central hospital contract in the next reforecast",
    "Provider contracting to confirm the effective rate change; actuarial to load it into the December reforecast and test the 2027 value-based terms.",
    "Provider Contracting + Actuarial", "Central inpatient cost per admit is up about 9% while admissions are not up (DATA_SUPPORTED); timing matches contract EV04 (POSSIBLE_EXPLANATION).",
    S.loc["B. Central inpatient contract", "margin_change"], "Exposure if unaddressed", "September unit-cost gap persists Nov 2026 - Jun 2027", "gold_inpatient_drivers; EV04; DOC04")
rec("R2", issue("MA_RAR_COMPUTED", "Central"), "Close the Central risk-score gap before the final sweep",
    "Risk adjustment to review documentation and chart-review coverage for new Central members; actuarial to carry the lower score in the reforecast until recovered.",
    "Risk Adjustment + Actuarial", "Central risk score is 2.6% below forecast; the whole MA revenue miss is a risk-score effect (DATA_SUPPORTED); timing matches the mid-year sweep EV05 (POSSIBLE_EXPLANATION).",
    S.loc["A. Central risk-score gap persists", "margin_change"], "Exposure if unaddressed", "September risk-score gap persists Nov 2026 - Jun 2027", "gold_revenue_drivers; EV05; DOC03")
rec("R3", issue("PARTB_NET_PAID"), "Site-of-care steering and prior authorisation for new Part B infusions",
    "Clinical pharmacy to update prior-authorisation criteria and steer infusions to lower-cost sites; actuarial to raise the Part B trend in the reforecast.",
    "Clinical Pharmacy + Utilisation Management", "Part B net paid doubled vs forecast in September across all regions (DATA_SUPPORTED); timing matches new infusion launches EV06 (POSSIBLE_EXPLANATION).",
    S.loc["E. Half of the Part B surge reversed by site-of-care steering", "margin_change"] - S.loc["C. Part B drug run-rate persists", "margin_change"],
    "Estimated benefit (assumption-based)", "Steering reverses half of the September Part B surge; full exposure if nothing is done is in scenario C", "gold_scenarios C and E; EV06; DOC05")
rec("R4", issue("PD_BRAND"), "Re-base Part D brand and specialty trend and review GLP-1 utilisation management",
    "PBM and pharmacy to review GLP-1 and specialty utilisation-management options; actuarial to re-base Part D in the reforecast, net of the risk-share offset.",
    "Pharmacy (PBM) + Actuarial", "Part D brand and specialty are 5.1% above the reforecast and the miss is rate-driven (DATA_SUPPORTED); Part D risk share moves with it (association, r = 0.77) and offsets part.",
    S.loc["D. Part D brand+specialty run-rate", "margin_change"], "Exposure if unaddressed", "September Part D run-rate persists; risk-share offset approximated", "gold_volume_mix_rate; gold_metric_correlations; EV02; DOC06")
oct_um = var[(var.month == REPORT) & (var.level == "Total") & (var.basis == "vs Latest Forecast") & (var.component_code == "UNDERWRITING_MARGIN")]
if len(oct_um):
    recs.append(dict(rec_id="R5", issue_id=f"{REPORT:%Y-%m}|Total|Summit Medicare|UNDERWRITING_MARGIN",
                     title="Do not book the October margin 'gain' yet",
                     action="Finance to hold the October favourable variance out of the outlook until claims are at least 97% complete (expected after December run-out).",
                     owner="Finance + Actuarial",
                     rationale=f"October claims are {oct_um.claims_completion_pct.iloc[0]:.0%} complete; FFS lines are below forecast by about the same amount (DATA_SUPPORTED).",
                     expected_impact_usd=float(oct_um.variance_total.iloc[0]), impact_type="Provisional (data maturity)",
                     assumptions="Completion pattern per methodology memo DOC01", evidence_refs="gold_forecast_variance; EV07; DOC01",
                     created_by="rules playbook", created_ts=datetime(2026, 11, 12, 7, 0), status="Pending review",
                     reviewer=None, decision_ts=None, decision_comment=None))
recs_df = pd.DataFrame(recs)
save_table(recs_df, "gold_recommendations", "Proposed actions awaiting human review")
print(recs_df[["rec_id", "title", "owner", "impact_type"]].assign(impact=recs_df.expected_impact_usd.map(M)).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Human-in-the-loop decision function
# MAGIC The Databricks App (notebook 33) calls the same logic from its *Approvals* tab. In production, restrict who can approve with a Unity Catalog group, for example `GRANT MODIFY ON TABLE gold_recommendations TO actuarial_approvers`.

# COMMAND ----------

def decide(rec_id, decision, reviewer, comment=""):
    assert decision in ("Approved", "Rejected", "Needs more evidence")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    spark.sql(f"""UPDATE {fqn('gold_recommendations')} SET status = '{decision}', reviewer = '{reviewer}',
                  decision_ts = TIMESTAMP'{now}', decision_comment = {json.dumps(comment)} WHERE rec_id = '{rec_id}'""")
    audit = pd.DataFrame([dict(rec_id=rec_id, decision=decision, reviewer=reviewer, comment=comment, decision_ts=pd.Timestamp(now))])
    spark.createDataFrame(audit).write.mode("append").saveAsTable(fqn("recommendation_audit"))

# COMMAND ----------

# DATABRICKS-ONLY: example decisions (UPDATE needs a Delta table)
decide("R1", "Approved", "chief.actuary@summit.example", "Contract confirmed by provider contracting.")
decide("R3", "Needs more evidence", "pharmacy.director@summit.example", "Need drug-level split before committing to a site-of-care target.")
display(spark.table(fqn("gold_recommendations")).select("rec_id", "title", "status", "reviewer", "decision_comment"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Executive summary
# MAGIC Built from a **facts block** that is fully calculated. The template version always exists; on Databricks an LLM rewrites it into flowing prose and must pass the same number-grounding check as notebook 22.

# COMMAND ----------

def kpi(code, basis, month=LATEST_COMPLETE, col="variance_total"):
    x = var[(var.month == month) & (var.level == "Total") & (var.basis == basis) & (var.component_code == code)]
    return x.iloc[0] if len(x) else None

um_m, um_b = kpi("UNDERWRITING_MARGIN", "vs Latest Forecast"), kpi("UNDERWRITING_MARGIN", "vs Budget")
ytd = spark.table(fqn("gold_variance_trend")).filter(
    f"month = DATE'{LATEST_COMPLETE.date()}' AND level = 'Total' AND basis = 'vs Budget' AND component_code = 'UNDERWRITING_MARGIN'").first()
mer = kpi("MER", "vs Latest Forecast")
top = expl.merge(pri[["issue_id", "priority", "priority_score", "issue_role"]], on="issue_id")
top = top[top.issue_role.str.startswith("Driver")].sort_values("priority_score", ascending=False).head(4)
went_well = cards[cards.category == "Went well"].insight_text.head(3).tolist()
scen_lines = [f"{k[3:]}: margin {'lower' if v < 0 else 'higher'} by {M(v)} over {S.loc[k, 'horizon']}"
              for k, v in S.margin_change.sort_values().items() if not k.startswith("E.")]

facts = {
  "latest_complete_month": f"{LATEST_COMPLETE:%B %Y}",
  "margin_vs_latest_forecast": f"{'-' if um_m.variance_total < 0 else '+'}{M(um_m.variance_total)} ({um_m.variance_pct:+.1%})",
  "margin_ytd_vs_budget": f"{'-' if ytd.ytd_variance < 0 else '+'}{M(ytd.ytd_variance)} ({ytd.ytd_variance_pct:+.1%})",
  "mer_actual": f"{mer.actual_total:.1%}", "mer_forecast": f"{mer.forecast_total:.1%}",
  "top_issues": [r.headline for r in top.itertuples()],
  "went_well": went_well,
  "outlook_if_run_rates_persist": scen_lines,
  "not_yet_actionable": f"{REPORT:%B %Y} margin shows {M(oct_um.variance_total.iloc[0])} favourable but claims are only {oct_um.claims_completion_pct.iloc[0]:.0%} complete." if len(oct_um) else "",
  "decisions_requested": [f"{r.rec_id}: {r.title} ({r.owner})" for r in recs_df.itertuples()],
}

md = [f"# Forecast Intelligence — executive summary, {facts['latest_complete_month']}",
      f"**Bottom line:** underwriting margin was {facts['margin_vs_latest_forecast']} vs the latest forecast in {facts['latest_complete_month']}, "
      f"and {facts['margin_ytd_vs_budget']} vs budget year to date. MER was {facts['mer_actual']} against {facts['mer_forecast']} forecast.",
      "## What needs attention"] + [f"- {t}" for t in facts["top_issues"]] + \
     ["## What went well"] + [f"- {t}" for t in facts["went_well"]] + \
     ["## Outlook if September run-rates persist (deterministic scenarios)"] + [f"- {t}" for t in facts["outlook_if_run_rates_persist"]] + \
     ["## Not yet actionable", f"- {facts['not_yet_actionable']}", "## Decisions requested"] + [f"- {t}" for t in facts["decisions_requested"]]
summary_md = "\n".join(md)
print(summary_md)

save_table(pd.DataFrame([dict(report_month=REPORT.date(), latest_complete_month=LATEST_COMPLETE.date(), summary_markdown=summary_md,
                              facts_json=json.dumps(facts), generated_by="template", grounding_pass=True,
                              created_ts=pd.Timestamp("2026-11-12 07:05"))]), "gold_exec_summary", "Monthly executive summary")

# COMMAND ----------

# DATABRICKS-ONLY: LLM rewrite of the summary (same facts, prose style), with grounding check
from databricks.sdk import WorkspaceClient
import re
client = WorkspaceClient().serving_endpoints.get_open_ai_client()
prose = client.chat.completions.create(model=LLM_ENDPOINT, temperature=0.0, max_tokens=700, messages=[
    {"role": "system", "content": "Write a 200-word executive summary for a health plan CFO from the facts below. Keep the section headings. "
     "Copy numbers exactly; add no numbers, causes or advice that are not in the facts. Mention that October is provisional."},
    {"role": "user", "content": json.dumps(facts)}]).choices[0].message.content
nums = lambda t: {n.replace(",", "") for n in re.findall(r"\$?\d[\d,]*\.?\d*[MK%]?", t) if not re.fullmatch(r"20\d\d|\d{1,2}", n)}
missing = nums(prose) - nums(json.dumps(facts))
spark.sql(f"""INSERT INTO {fqn('gold_exec_summary')} VALUES (DATE'{REPORT.date()}', DATE'{LATEST_COMPLETE.date()}', {json.dumps(prose)},
              {json.dumps(json.dumps(facts))}, '{LLM_ENDPOINT}', {str(not missing).lower()}, current_timestamp())""")
print("ungrounded numbers:", missing or "none")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Evaluation (MLflow GenAI)
# MAGIC Before showing explanations to leadership, score them on a small labelled set:
# MAGIC * **grounding**: no number outside the evidence (code scorer, from notebook 22)
# MAGIC * **label correctness**: event-based statements are not marked DATA_SUPPORTED (code scorer)
# MAGIC * **guidelines**: plain English, mentions preliminary data when present (LLM judge)
# MAGIC
# MAGIC Re-run this whenever the prompt, the model endpoint or the evidence builder changes.

# COMMAND ----------

# DATABRICKS-ONLY: evaluation with mlflow.genai (API names can change between MLflow versions; see the MLflow GenAI docs)
import mlflow
from mlflow.genai.scorers import scorer, Guidelines
eval_rows = [{"inputs": {"issue_id": r.issue_id}, "outputs": {"text": r.what_happened + " " + r.drivers_json, "evidence": r.evidence_json,
              "drivers": json.loads(r.drivers_json)}} for r in expl.itertuples()]

@scorer
def grounded(outputs):
    import re, json as j
    nums = lambda t: {n.replace(",", "").lstrip("+-") for n in re.findall(r"[-+]?\$?\d[\d,]*\.?\d*[MK%]?", t) if not re.fullmatch(r"20\d\d|\d{1,2}", n)}
    return len(nums(outputs["text"]) - nums(outputs["evidence"])) == 0

@scorer
def labels_ok(outputs):
    return all(not (d["evidence_type"] == "DATA_SUPPORTED" and any(str(x).startswith("EV") for x in d["evidence_refs"])) for d in outputs["drivers"])

results = mlflow.genai.evaluate(data=eval_rows, scorers=[grounded, labels_ok,
           Guidelines(name="plain_english", guidelines="The text is understandable by a non-technical executive and avoids unexplained jargon.")])
display(results.tables["eval_results"])
