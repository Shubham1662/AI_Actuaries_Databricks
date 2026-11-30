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

# v2: generic playbook keyed by line, applied to whatever P1/P2 drivers the data produces (no hard-coded regions or stories).
PLAYBOOK = {
  "FFS_INPATIENT":   ("Explain and re-base inpatient unit cost ({where})",
                      "Provider contracting to confirm rate changes; actuarial to reflect them in the next reforecast.", "Provider Contracting + Actuarial"),
  "MA_RAR_COMPUTED": ("Close the risk-score gap ({where})",
                      "Risk adjustment to review documentation and chart-review coverage; actuarial to carry the lower score until recovered.", "Risk Adjustment + Actuarial"),
  "PARTB_NET_PAID":  ("Manage Part B drug cost growth ({where})",
                      "Clinical pharmacy to review prior authorisation and site-of-care steering; actuarial to update the Part B trend.", "Clinical Pharmacy + Utilisation Management"),
  "PD_BRAND":        ("Re-base Part D brand and specialty trend ({where})",
                      "PBM/pharmacy to review utilisation management for the fastest-growing drugs; actuarial to re-base Part D net of risk share.", "Pharmacy (PBM) + Actuarial"),
}
PLAYBOOK["PD_SPECIALTY"] = PLAYBOOK["PD_BRAND"]
DEFAULT = ("Investigate the {line} variance ({where})", "Line owner to confirm the cause; actuarial to decide whether to reforecast.", "Actuarial")

ev = spark.table(fqn("gold_event_matches")).toPandas()
P = pri[pri.issue_role.str.startswith("Driver") & pri.priority.isin(["P1", "P2"]) & pri.level.isin(["Total", "Region"])]
P = P.sort_values("priority_score", ascending=False)
recs, used = [], set()
for r in P.itertuples():
    title_t, action, owner = PLAYBOOK.get(r.component_code, DEFAULT)
    where = "all regions" if r.level == "Total" else r.member
    key = (title_t, where)
    if key in used or len(recs) >= 6:
        continue
    used.add(key)
    sc = scen[scen.issue_id == r.issue_id] if "issue_id" in scen else scen.iloc[0:0]
    persist = sc[sc.scenario_kind == "persists"]
    half = sc[sc.scenario_kind == "half recovered"]
    if len(persist):
        impact, itype = float(persist.margin_change.iloc[0]), "Exposure if unaddressed"
        assume = f"Latest measured gap persists over {persist.horizon.iloc[0]}; half recovery is worth {M(float(half.margin_change.iloc[0]) - impact)}" if len(half) else "Latest measured gap persists"
    else:
        impact, itype, assume = float(r.impact_usd or 0), "Exposure (full-year run-rate)", "Rolling 3-month run-rate to year end plus YTD"
    evs = ev[ev.issue_id.eq(r.issue_id)] if "issue_id" in ev else ev[(ev.component_code == r.component_code) & (ev.member == r.member)]
    evs = evs.sort_values("match_score", ascending=False)
    ev_txt = f"; may relate to {evs.event_id.iloc[0]} (POSSIBLE_EXPLANATION)" if len(evs) and evs.match_score.iloc[0] >= 0.5 else ""
    rationale = (f"{r.component_name} {where}: {M(r.variance_total)} {'above' if r.variance_total > 0 else 'below'} the latest forecast in "
                 f"{pd.Timestamp(r.month):%B %Y}, {int(abs(r.streak_months))} month(s) in a row (DATA_SUPPORTED){ev_txt}.")
    recs.append(dict(rec_id=f"R{len(recs)+1}", issue_id=r.issue_id, title=title_t.format(where=where, line=r.component_name), action=action,
                     owner=owner, rationale=rationale, expected_impact_usd=impact, impact_type=itype, assumptions=assume,
                     evidence_refs="gold_issue_priority; gold_scenarios; gold_event_matches", created_by="rules playbook",
                     created_ts=pd.Timestamp.now(), status="Pending review", reviewer=None, decision_ts=None, decision_comment=None))

oct_um = var[(var.month == REPORT) & (var.level == "Total") & (var.basis == "vs Latest Forecast") & (var.component_code == "UNDERWRITING_MARGIN")]
if len(oct_um) and bool(oct_um.is_preliminary.iloc[0]) and oct_um.variance_total.iloc[0] > 0:
    recs.append(dict(rec_id=f"R{len(recs)+1}", issue_id=f"{REPORT:%Y-%m}|Total|{oct_um.member.iloc[0]}|UNDERWRITING_MARGIN",
                     title=f"Do not book the {REPORT:%B} margin gain yet",
                     action="Finance to hold the favourable variance out of the outlook until claims are at least 97% complete.",
                     owner="Finance + Actuarial",
                     rationale=f"{REPORT:%B %Y} claims are {oct_um.claims_completion_pct.iloc[0]:.0%} complete (DATA_SUPPORTED).",
                     expected_impact_usd=float(oct_um.variance_total.iloc[0]), impact_type="Provisional (data maturity)",
                     assumptions="Claims completion pattern per the methodology", evidence_refs="gold_forecast_variance",
                     created_by="rules playbook", created_ts=pd.Timestamp.now(), status="Pending review",
                     reviewer=None, decision_ts=None, decision_comment=None))
recs_df = pd.DataFrame(recs)
save_table(recs_df, "gold_recommendations", "Proposed actions awaiting human review",
           types={"reviewer": "string", "decision_ts": "timestamp", "decision_comment": "string", "created_ts": "timestamp"})
print(recs_df[["rec_id", "title", "owner", "impact_type"]].assign(impact=recs_df.expected_impact_usd.map(M)).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Human-in-the-loop decision function
# MAGIC The Databricks App (notebook 33) calls the same logic from its *Approvals* tab. In production, restrict who can approve with a Unity Catalog group, for example `GRANT MODIFY ON TABLE gold_recommendations TO actuarial_approvers`.

# COMMAND ----------

def decide(rec_id, decision, reviewer, comment=""):
    """Record a human decision. v2: parameter markers instead of string formatting (safe with quotes in comments)."""
    assert decision in ("Approved", "Rejected", "Needs more evidence")
    spark.sql(f"""UPDATE {fqn('gold_recommendations')}
                  SET status = :d, reviewer = :u, decision_ts = current_timestamp(), decision_comment = :c
                  WHERE rec_id = :r""", args={"d": decision, "u": reviewer, "c": comment, "r": rec_id})
    spark.sql(f"""INSERT INTO {fqn('recommendation_audit')} (rec_id, decision, reviewer, comment, decision_ts)
                  VALUES (:r, :d, :u, :c, current_timestamp())""", args={"d": decision, "u": reviewer, "c": comment, "r": rec_id})

# v2: create the audit table up front with explicit types (the app inserts into it too)
spark.sql(f"""CREATE TABLE IF NOT EXISTS {fqn('recommendation_audit')}
              (rec_id STRING, decision STRING, reviewer STRING, comment STRING, decision_ts TIMESTAMP)""")

# COMMAND ----------

# DATABRICKS-ONLY: example decisions (UPDATE needs a Delta table)
decide("R1", "Approved", spark.sql("SELECT current_user() u").first().u, "Demo approval: cause confirmed by the line owner.")
decide("R2", "Needs more evidence", spark.sql("SELECT current_user() u").first().u, "Demo: need a drug- or provider-level split first.")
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
persist = scen[scen.scenario_kind == "persists"].sort_values("margin_change") if "scenario_kind" in scen else scen
scen_lines = [f"{r.scenario}: margin {'lower' if r.margin_change < 0 else 'higher'} by {M(r.margin_change)} over {r.horizon}"
              for r in persist.itertuples()]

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
     [f"## Outlook if {LATEST_COMPLETE:%B} run-rates persist (deterministic scenarios)"] + [f"- {t}" for t in facts["outlook_if_run_rates_persist"]] + \
     ["## Not yet actionable", f"- {facts['not_yet_actionable']}", "## Decisions requested"] + [f"- {t}" for t in facts["decisions_requested"]]
summary_md = "\n".join(md)
print(summary_md)

save_table(pd.DataFrame([dict(report_month=REPORT.date(), latest_complete_month=LATEST_COMPLETE.date(), summary_markdown=summary_md,
                              facts_json=json.dumps(facts), generated_by="template", grounding_pass=True,
                              created_ts=pd.Timestamp.now())]), "gold_exec_summary", "Monthly executive summary",
           types={"created_ts": "timestamp"})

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
spark.sql(f"""INSERT INTO {fqn('gold_exec_summary')}
              VALUES (:rm, :lc, :md, :facts, :gen, :ok, current_timestamp())""",
          args={"rm": REPORT.date(), "lc": LATEST_COMPLETE.date(), "md": prose, "facts": json.dumps(facts),
                "gen": LLM_ENDPOINT, "ok": not missing})          # v2: parameter markers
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
