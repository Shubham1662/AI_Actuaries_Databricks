# Databricks notebook source
# MAGIC %md
# MAGIC # 31 · Phase 3 — Tools, what-if simulator and multi-agent analysis
# MAGIC
# MAGIC ```
# MAGIC                         ┌─────────────── Supervisor ("Finance lead") ───────────────┐
# MAGIC  question ──► routes ──►│ Revenue & Risk Adj. agent │ Medical & Pharmacy Cost agent │ Membership & Mix agent │
# MAGIC                         └─────────────── each calls governed tools ─────────────────┘
# MAGIC   tools = Unity Catalog functions over the Phase 1–2 gold tables + document search + what-if simulator
# MAGIC   exposed to the agents directly (notebook) or through Databricks managed MCP servers (app / other clients)
# MAGIC ```
# MAGIC
# MAGIC **Why agents only now?** Phases 1–2 already compute every number. Agents add value when a question needs *several* of those results combined:
# MAGIC "Why is Central margin down, is it going to get worse, and what would a 50% recovery of the risk-score gap be worth?"
# MAGIC Every number an agent quotes still comes from a tool, never from the model.
# MAGIC
# MAGIC **Why hand-written agents, not a low-code builder?** Databricks' agent products are being renamed and reorganised in 2026 (Supervisor Agent is now legacy; Genie spaces are now *Genie Agents*; Agent Bricks is not in Free Edition).
# MAGIC About 150 lines of plain Python using an OpenAI-compatible client run the same way on Free Edition and in the client workspace, and are easy to audit.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import pandas as pd, numpy as np, json

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · What-if simulator
# MAGIC Starting point: the latest reforecast (RF2026Q3) for **Nov 2026 – Jun 2027**, by region, product and component.
# MAGIC Levers (each optional, applied to a region or to all):
# MAGIC
# MAGIC | Lever | Lines it moves |
# MAGIC |---|---|
# MAGIC | `members_pct` | every line, in proportion |
# MAGIC | `risk_score_pct` | MA Risk Adjusted Revenue (Computed) and the MA sequestration on it (2%) |
# MAGIC | `inpatient_cost_pct` | FFS Inpatient |
# MAGIC | `partb_pct` | Part B Net Paid, with its rebates (ARGUS, CAS) moving in proportion |
# MAGIC | `pd_claims_pct` | Part D Brand + Specialty, with an approximate Part D risk-share offset: 50% of the increase beyond 5% |
# MAGIC
# MAGIC Results are **deterministic** and show the baseline and the scenario side by side. The risk-share offset is an approximation of the CMS corridor (it ignores the year-to-date position) and says so in its output.

# COMMAND ----------

save_table(spark.sql(f"""
SELECT f.month, p.tier1_region AS region, p.product, f.component_code, SUM(f.amount) AS amount
FROM {fqn('fact_forecast_components')} f JOIN {fqn('dim_plan')} p USING (plan_id)
WHERE f.forecast_version = '{LATEST_FORECAST}' AND f.month > DATE'{REPORT_MONTH}'
GROUP BY ALL"""), "whatif_baseline", "Reforecast baseline for the what-if simulator (remaining horizon)")

base = spark.table(fqn("whatif_baseline")).toPandas()
comp = spark.table(fqn("dim_component")).toPandas()
REV = set(comp[(~comp.is_calculated) & (comp.statement == "Revenue")].component_code)
EXP = set(comp[(~comp.is_calculated) & (comp.statement == "Expense")].component_code)

def simulate(region=None, members_pct=0.0, risk_score_pct=0.0, inpatient_cost_pct=0.0, partb_pct=0.0, pd_claims_pct=0.0):
    """Returns a dict with baseline and scenario revenue, expense, margin and MER for the remaining horizon."""
    b = base.copy()
    s = b.copy()
    sel = (s.region == region) if region else np.ones(len(s), bool)
    s.loc[sel, "amount"] *= (1 + members_pct)
    s.loc[sel & (s.component_code == "MA_RAR_COMPUTED"), "amount"] *= (1 + risk_score_pct)
    ma_rar_delta = (s.loc[sel & (s.component_code == "MA_RAR_COMPUTED"), "amount"].sum()
                    - b.loc[sel & (b.component_code == "MA_RAR_COMPUTED"), "amount"].sum() * (1 + members_pct))
    s.loc[sel & (s.component_code == "FFS_INPATIENT"), "amount"] *= (1 + inpatient_cost_pct)
    s.loc[sel & s.component_code.isin(["PARTB_NET_PAID", "PARTB_PHARM_REBATES", "PARTB_RX_MED_REBATES"]), "amount"] *= (1 + partb_pct)
    pd_sel = sel & s.component_code.isin(["PD_BRAND", "PD_SPECIALTY"])
    pd_base = s.loc[pd_sel, "amount"].sum()
    s.loc[pd_sel, "amount"] *= (1 + pd_claims_pct)
    extra_pd = pd_base * pd_claims_pct
    risk_share_offset = 0.5 * max(0.0, extra_pd - 0.05 * pd_base) if pd_claims_pct > 0 else 0.0
    def kpis(df, extra_rev=0.0):
        rev = df[df.component_code.isin(REV)].amount.sum() + extra_rev
        exp = df[df.component_code.isin(EXP)].amount.sum()
        return rev, exp, rev - exp, exp / rev
    rb, eb, mb, merb = kpis(b)
    rs, es, ms, mers = kpis(s, extra_rev=-0.02 * ma_rar_delta + risk_share_offset)
    return {"horizon": f"{base.month.min():%b %Y} – {base.month.max():%b %Y}", "region": region or "All",
            "levers": dict(members_pct=members_pct, risk_score_pct=risk_score_pct, inpatient_cost_pct=inpatient_cost_pct,
                           partb_pct=partb_pct, pd_claims_pct=pd_claims_pct),
            "baseline_margin": mb, "scenario_margin": ms, "margin_change": ms - mb,
            "baseline_mer": merb, "scenario_mer": mers, "mer_change_pts": (mers - merb) * 100,
            "pd_risk_share_offset": risk_share_offset,
            "note": f"Deterministic scenario on the {LATEST_FORECAST} baseline; the Part D risk-share offset is approximate."}

# COMMAND ----------

# MAGIC %md
# MAGIC ### "If current run-rates persist": the predictive-risk scenarios
# MAGIC v2: scenarios are built **automatically from the top P1/P2 driver issues** (no hard-coded region or line).
# MAGIC Each lever value is the **measured** gap in the latest complete month, taken from the Phase 2 tables. Each scenario also gets a "half recovered" twin, so actions can be sized.
# MAGIC
# MAGIC | Driver line | Lever | Measured value used |
# MAGIC |---|---|---|
# MAGIC | MA_RAR_COMPUTED | risk_score_pct | risk-score % gap (region) from `gold_revenue_drivers`, else the line's % variance |
# MAGIC | FFS_INPATIENT | inpatient_cost_pct | cost-per-admit % gap (region) from `gold_inpatient_drivers`, else the line's % variance |
# MAGIC | PARTB_NET_PAID | partb_pct | the line's % variance |
# MAGIC | PD_BRAND / PD_SPECIALTY | pd_claims_pct | combined brand + specialty % variance |

# COMMAND ----------

LATEST_COMPLETE = spark.sql(f"SELECT MAX(month) m FROM {fqn('fact_actual_drivers')} WHERE claims_completion_pct >= {MIN_CLAIMS_COMPLETION}").first().m
rd = spark.table(fqn("gold_revenue_drivers")).filter(f"month = DATE'{LATEST_COMPLETE}' AND basis = 'vs Latest Forecast'").toPandas()
ipd = spark.table(fqn("gold_inpatient_drivers")).filter(f"month = DATE'{LATEST_COMPLETE}' AND basis = 'vs Latest Forecast'").toPandas()
vv = spark.table(fqn("gold_forecast_variance")).filter(
    f"month = DATE'{LATEST_COMPLETE}' AND basis = 'vs Latest Forecast' AND level IN ('Total','Region')").toPandas()
pri = spark.table(fqn("gold_issue_priority")).toPandas()

LEVER = {"MA_RAR_COMPUTED": ("risk_score_pct", "Risk-score gap"), "FFS_INPATIENT": ("inpatient_cost_pct", "Inpatient unit cost"),
         "PARTB_NET_PAID": ("partb_pct", "Part B drug run-rate"), "PD_BRAND": ("pd_claims_pct", "Part D brand + specialty run-rate"),
         "PD_SPECIALTY": ("pd_claims_pct", "Part D brand + specialty run-rate")}

def measured(code, level, member):
    """Lever value = the measured gap for this line at this place, in the latest complete month."""
    reg = member if level == "Region" else None
    if code == "MA_RAR_COMPUTED" and reg is not None and (rd.tier1_region == reg).any():
        return float(rd[rd.tier1_region == reg].risk_score_var_pct.iloc[0])
    if code == "FFS_INPATIENT" and reg is not None and (ipd.tier1_region == reg).any():
        return float(ipd[ipd.tier1_region == reg].unit_cost_var_pct.iloc[0])
    x = vv[(vv.level == level) & (vv.member == member)].set_index("component_code")
    if code in ("PD_BRAND", "PD_SPECIALTY"):
        return float((x.loc["PD_BRAND", "variance_total"] + x.loc["PD_SPECIALTY", "variance_total"]) /
                     (x.loc["PD_BRAND", "forecast_total"] + x.loc["PD_SPECIALTY", "forecast_total"]))
    return float(x.loc[code, "variance_pct"])

cands = pri[pri.issue_role.str.startswith("Driver") & pri.priority.isin(["P1", "P2"]) & pri.level.isin(["Total", "Region"])
            & pri.component_code.isin(list(LEVER))].sort_values("priority_score", ascending=False)
rows, seen = [], set()
for r in cands.itertuples():
    lever, label = LEVER[r.component_code]
    key = (lever, r.level, r.member)
    if key in seen or len(seen) >= 6:
        continue
    seen.add(key)
    val = measured(r.component_code, r.level, r.member)
    region = r.member if r.level == "Region" else None
    where = r.member if region else "all regions"
    for kind, factor in (("persists", 1.0), ("half recovered", 0.5)):
        res = simulate(region, **{lever: val * factor})
        rows.append({"scenario": f"{label} {kind} ({where})", "scenario_kind": kind, "issue_id": r.issue_id,
                     "component_code": r.component_code, **{x: y for x, y in res.items() if x != "levers"},
                     "levers": json.dumps(res["levers"])})
scen_df = pd.DataFrame(rows)
save_table(scen_df, "gold_scenarios", "What-if scenarios derived from the top driver issues")
print(scen_df[["scenario", "margin_change", "mer_change_pts", "pd_risk_share_offset"]]
      .assign(margin_change=lambda d: (d.margin_change / 1e6).round(1), pd_risk_share_offset=lambda d: (d.pd_risk_share_offset / 1e6).round(1))
      .round(2).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Governed tools as Unity Catalog functions
# MAGIC Each tool is a SQL function in the project schema, so:
# MAGIC * Unity Catalog permissions apply (`GRANT EXECUTE`), and calls are audited
# MAGIC * the same function works from the notebook agent, from a **managed MCP server** (`/api/2.0/mcp/functions/{catalog}/{schema}`), and as a trusted asset in a **Genie Agent**
# MAGIC
# MAGIC The what-if function repeats the Python simulator's maths in SQL. The next cell runs that SQL with literal values and checks it against the Python result.

# COMMAND ----------

WHATIF_SQL = """
WITH b AS (SELECT * FROM {baseline}),
s AS (
  SELECT month, region, product, component_code,
         amount * (1 + IF(sel, {members_pct}, 0))
                * (1 + IF(sel AND component_code = 'MA_RAR_COMPUTED', {risk_score_pct}, 0))
                * (1 + IF(sel AND component_code = 'FFS_INPATIENT', {inpatient_cost_pct}, 0))
                * (1 + IF(sel AND component_code IN ('PARTB_NET_PAID','PARTB_PHARM_REBATES','PARTB_RX_MED_REBATES'), {partb_pct}, 0))
                * (1 + IF(sel AND component_code IN ('PD_BRAND','PD_SPECIALTY'), {pd_claims_pct}, 0)) AS amount,
         amount * (1 + IF(sel, {members_pct}, 0)) AS amount_members_only, sel
  FROM (SELECT *, ({region} IS NULL OR region = {region}) AS sel FROM b)),
k AS (
  SELECT
    SUM(IF(c.statement = 'Revenue', b.amount, 0)) AS base_rev, SUM(IF(c.statement = 'Expense', b.amount, 0)) AS base_exp,
    SUM(IF(c.statement = 'Revenue', s.amount, 0)) AS scen_rev, SUM(IF(c.statement = 'Expense', s.amount, 0)) AS scen_exp,
    SUM(IF(s.component_code = 'MA_RAR_COMPUTED', s.amount - s.amount_members_only, 0)) AS rar_delta,
    SUM(IF(s.sel AND s.component_code IN ('PD_BRAND','PD_SPECIALTY'), b.amount * (1 + {members_pct}), 0)) AS pd_base
  FROM b JOIN s USING (month, region, product, component_code)
  JOIN {dim_component} c USING (component_code)
  WHERE NOT c.is_calculated)
SELECT base_rev - base_exp AS baseline_margin,
       scen_rev - 0.02 * rar_delta + IF({pd_claims_pct} > 0, 0.5 * GREATEST(0, pd_base * {pd_claims_pct} - 0.05 * pd_base), 0) - scen_exp AS scenario_margin,
       base_exp / base_rev AS baseline_mer,
       scen_exp / (scen_rev - 0.02 * rar_delta + IF({pd_claims_pct} > 0, 0.5 * GREATEST(0, pd_base * {pd_claims_pct} - 0.05 * pd_base), 0)) AS scenario_mer
FROM k
"""
TEST_REGION = sorted(base.region.unique())[0]          # v2: any region in your data; levers are arbitrary test values
lit = WHATIF_SQL.format(baseline=fqn("whatif_baseline"), dim_component=fqn("dim_component"), region=f"'{TEST_REGION}'",
                        members_pct=0.01, risk_score_pct=-0.02, inpatient_cost_pct=0.05, partb_pct=0.3, pd_claims_pct=0.08)
sql_res = spark.sql(lit).first()
py_res = simulate(TEST_REGION, members_pct=0.01, risk_score_pct=-0.02, inpatient_cost_pct=0.05, partb_pct=0.3, pd_claims_pct=0.08)
print(f"SQL margin change {(sql_res.scenario_margin - sql_res.baseline_margin)/1e6:,.3f}M | Python {py_res['margin_change']/1e6:,.3f}M")
assert abs((sql_res.scenario_margin - sql_res.baseline_margin) - py_res["margin_change"]) < 1_000, "SQL and Python simulators disagree"

# COMMAND ----------

# DATABRICKS-ONLY: register the tool functions in Unity Catalog
spark.sql(f"""
CREATE OR REPLACE FUNCTION {fqn('fi_top_issues')}(n INT COMMENT 'How many issues to return')
RETURNS TABLE (priority STRING, issue_id STRING, line STRING, where_ STRING, direction STRING, impact_usd DOUBLE, months_in_a_row INT)
COMMENT 'Ranked forecast issues (drivers) from the Forecast Intelligence priority table. Use first for "what matters most".'
RETURN SELECT priority, issue_id, component_name, concat(level, ': ', member), favorability, impact_usd, CAST(abs(streak_months) AS INT)
       FROM {fqn('gold_issue_priority')} WHERE issue_role LIKE 'Driver%' AND priority IN ('P1','P2','P3')
       QUALIFY row_number() OVER (ORDER BY priority, priority_score DESC) <= fi_top_issues.n   -- v2: no LIMIT on a parameter
       ORDER BY priority, priority_score DESC
""")
spark.sql(f"""
CREATE OR REPLACE FUNCTION {fqn('fi_variance')}(line_code STRING COMMENT 'Component code, e.g. UNDERWRITING_MARGIN, PARTB_NET_PAID',
                                                level_name STRING COMMENT 'Total, Region, Market, Contract, Plan or Product',
                                                member_name STRING COMMENT 'e.g. Summit Medicare, Central, OH, H2001, OH HMO, DSNP')
RETURNS TABLE (month DATE, basis STRING, actual DOUBLE, forecast DOUBLE, variance DOUBLE, variance_pct DOUBLE, actual_pmpm DOUBLE, forecast_pmpm DOUBLE, ytd_variance DOUBLE)
COMMENT 'Monthly actual vs forecast for one line at one level, all months, both bases.'
RETURN SELECT CAST(month AS DATE), basis, actual_total, forecast_total, variance_total, variance_pct, actual_pmpm, forecast_pmpm, ytd_variance
       FROM {fqn('gold_variance_trend')} WHERE component_code = line_code AND level = level_name AND member = member_name
       ORDER BY month, basis
""")
spark.sql(f"""
CREATE OR REPLACE FUNCTION {fqn('fi_explanation')}(issue STRING COMMENT 'issue_id from fi_top_issues')
RETURNS TABLE (headline STRING, what_happened STRING, drivers_json STRING, business_impact STRING, caveats STRING, evidence_json STRING)
COMMENT 'Validated explanation and full evidence package for one issue.'
RETURN SELECT headline, what_happened, drivers_json, business_impact, caveats, evidence_json FROM {fqn('gold_llm_explanations')} WHERE issue_id = issue
""")
spark.sql(f"""
CREATE OR REPLACE FUNCTION {fqn('fi_margin_bridge')}(level_name STRING, member_name STRING, period_name STRING COMMENT 'Month or YTD')
RETURNS TABLE (step_order INT, step STRING, margin_impact DOUBLE)
COMMENT 'Underwriting margin bridge vs latest forecast: which P&L lines moved margin.'
RETURN SELECT CAST(step_order AS INT), step_name, margin_impact FROM {fqn('gold_margin_bridge')}
       WHERE basis = 'vs Latest Forecast' AND level = level_name AND member = member_name AND period = period_name ORDER BY step_order
""")
# v2: if your runtime does not allow vector_search() inside a SQL function, this one statement fails;
# the other tools still register, and agents can use the AI Search managed MCP server for documents instead.
try:
  spark.sql(f"""
CREATE OR REPLACE FUNCTION {fqn('fi_search_docs')}(question STRING COMMENT 'Natural-language search over memos and past explanations')
RETURNS TABLE (title STRING, chunk_text STRING, score DOUBLE)
COMMENT 'Retrieves business context (contracting, CMS, pharmacy, methodology memos) relevant to a question.'
RETURN SELECT title, chunk_text, search_score FROM vector_search(index => '{fqn('kb_chunks_index')}', query_text => question, num_results => 4)
""")
except Exception as e:
  print("fi_search_docs not created:", str(e)[:300])
# What-if as a SQL table function; parameters become the {placeholders} in WHATIF_SQL
spark.sql(f"""
CREATE OR REPLACE FUNCTION {fqn('fi_what_if')}(
  p_region STRING COMMENT 'Region name, or NULL for all', p_members_pct DOUBLE, p_risk_score_pct DOUBLE,
  p_inpatient_cost_pct DOUBLE, p_partb_pct DOUBLE, p_pd_claims_pct DOUBLE)
RETURNS TABLE (baseline_margin DOUBLE, scenario_margin DOUBLE, baseline_mer DOUBLE, scenario_mer DOUBLE)
COMMENT 'Deterministic what-if on the {LATEST_FORECAST} baseline (months after {REPORT_MONTH}). Percentages as decimals, e.g. -0.025.'
RETURN {WHATIF_SQL.format(baseline=fqn('whatif_baseline'), dim_component=fqn('dim_component'), region='fi_what_if.p_region',
                          members_pct='fi_what_if.p_members_pct', risk_score_pct='fi_what_if.p_risk_score_pct',
                          inpatient_cost_pct='fi_what_if.p_inpatient_cost_pct', partb_pct='fi_what_if.p_partb_pct',
                          pd_claims_pct='fi_what_if.p_pd_claims_pct')}
""")
# v2: parameters are prefixed p_ and qualified with the function name. A table column with the same name as a parameter
# (here `region`) would otherwise win, and the region filter would silently compare the column with itself.
display(spark.sql(f"SELECT * FROM {fqn('fi_what_if')}('{TEST_REGION}', 0, -0.02, 0.05, 0, 0)"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Agents
# MAGIC Each specialist = a system prompt + a subset of tools. The supervisor picks specialists, collects their findings and writes the answer.
# MAGIC Recommendations the supervisor proposes are written to `gold_recommendations` as **Pending review**; nothing is acted on until a person approves it (notebook 32).
# MAGIC MLflow tracing records every model call and tool call, so a reviewer can see exactly where each number came from.

# COMMAND ----------

# DATABRICKS-ONLY: agent runtime (OpenAI-compatible client to a Databricks-hosted model, tools = UC functions)
import mlflow
from databricks.sdk import WorkspaceClient
mlflow.openai.autolog()   # trace every LLM call
w = WorkspaceClient()
client = w.serving_endpoints.get_open_ai_client()

def sql_tool(fn, *args):
    lits = ", ".join("NULL" if a is None else (str(a) if isinstance(a, (int, float)) else "'" + str(a).replace("'", "''") + "'") for a in args)
    return spark.sql(f"SELECT * FROM {fqn(fn)}({lits})").limit(40).toPandas().to_json(orient="records", date_format="iso")

TOOLS = {
  "top_issues":    (lambda n=8: sql_tool("fi_top_issues", int(n)), {"n": {"type": "integer"}}, "Ranked forecast issues."),
  "variance":      (lambda line_code, level_name, member_name: sql_tool("fi_variance", line_code, level_name, member_name),
                    {"line_code": {"type": "string"}, "level_name": {"type": "string"}, "member_name": {"type": "string"}}, "Monthly actual vs forecast for one line."),
  "explanation":   (lambda issue: sql_tool("fi_explanation", issue), {"issue": {"type": "string"}}, "Validated explanation + evidence for an issue_id."),
  "margin_bridge": (lambda level_name, member_name, period_name="Month": sql_tool("fi_margin_bridge", level_name, member_name, period_name),
                    {"level_name": {"type": "string"}, "member_name": {"type": "string"}, "period_name": {"type": "string"}}, "Margin bridge."),
  "search_docs":   (lambda question: sql_tool("fi_search_docs", question), {"question": {"type": "string"}}, "Search memos for business context."),
  "what_if":       (lambda region="All", members_pct=0, risk_score_pct=0, inpatient_cost_pct=0, partb_pct=0, pd_claims_pct=0:
                        sql_tool("fi_what_if", None if str(region).lower() in ("all", "none", "") else region, float(members_pct),
                                 float(risk_score_pct), float(inpatient_cost_pct), float(partb_pct), float(pd_claims_pct)),
                    {"region": {"type": "string", "description": "Region name or 'All'"}, "members_pct": {"type": "number"}, "risk_score_pct": {"type": "number"},
                     "inpatient_cost_pct": {"type": "number"}, "partb_pct": {"type": "number"}, "pd_claims_pct": {"type": "number"}},
                    "Deterministic what-if on the reforecast; percentages as decimals."),
}
def schema(name):
    fn, props, desc = TOOLS[name]
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props}}}

RULES = ("Use tools for every number and copy numbers exactly. Label each statement DATA_SUPPORTED (from a tool's calculated output), "
         "POSSIBLE_EXPLANATION (from a memo or event) or HYPOTHESIS (your reasoning). Do not treat preliminary-month savings or one-time "
         "adjustments as trends. Be brief.")
SPECIALISTS = {
  "revenue":    ("You are the Revenue & Risk Adjustment analyst for a Medicare Advantage + Part D plan. You cover MA risk-adjusted revenue, "
                 "county rates, risk scores, sweeps, MA rebates, sequestration, Part D subsidy and risk share. " + RULES,
                 ["top_issues", "variance", "explanation", "search_docs", "what_if"]),
  "cost":       ("You are the Medical & Pharmacy Cost analyst. You cover FFS inpatient/outpatient/professional, unit cost vs utilisation, "
                 "provider contracts, Part B drugs, Part D brand/specialty/generic, MSBs and capitation. " + RULES,
                 ["top_issues", "variance", "explanation", "search_docs", "what_if"]),
  "membership": ("You are the Membership & Mix analyst. You cover enrollment by product (HMO, PPO, D-SNP), regional mix and how mix moves PMPMs. " + RULES,
                 ["variance", "explanation", "search_docs"]),
}

@mlflow.trace(span_type="AGENT")
def run_agent(system, question, tool_names, max_steps=6):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    for _ in range(max_steps):
        r = client.chat.completions.create(model=LLM_ENDPOINT, messages=msgs, tools=[schema(t) for t in tool_names], temperature=0.0)
        msg = r.choices[0].message
        if not msg.tool_calls:
            return msg.content
        msgs.append(msg.model_dump(exclude_none=True))
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            with mlflow.start_span(name=f"tool:{tc.function.name}", span_type="TOOL") as sp:
                sp.set_inputs(args)
                try:
                    out = TOOLS[tc.function.name][0](**args)
                except Exception as ex:
                    out = json.dumps({"error": str(ex)[:300]})
                sp.set_outputs(out[:2000])
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": out[:12000]})
    return "Stopped after the step limit; partial findings: " + (msgs[-1].get("content") or "")

@mlflow.trace(span_type="AGENT")
def supervisor(question):
    route = client.chat.completions.create(model=LLM_ENDPOINT, temperature=0.0, messages=[
        {"role": "system", "content": "Pick which analysts are needed: revenue, cost, membership. Reply with a JSON list only, e.g. [\"revenue\",\"cost\"]."},
        {"role": "user", "content": question}]).choices[0].message.content
    try:
        team = [t for t in json.loads(route) if t in SPECIALISTS] or list(SPECIALISTS)
    except Exception:
        team = list(SPECIALISTS)
    findings = {t: run_agent(SPECIALISTS[t][0], question, SPECIALISTS[t][1]) for t in team}
    final = client.chat.completions.create(model=LLM_ENDPOINT, temperature=0.0, messages=[
        {"role": "system", "content": "You are the finance lead. Combine the analysts' findings into one answer for an executive: "
         "1) answer, 2) evidence with labels, 3) up to 3 recommendations, each with owner, expected $ impact ONLY if an analyst quoted one, "
         "and the evidence it rests on. Never add numbers. End with JSON on the last line: "
         "{\"recommendations\": [{\"title\":..., \"owner\":..., \"rationale\":..., \"expected_impact\":..., \"evidence\":...}]}"},
        {"role": "user", "content": f"Question: {question}\n\nFindings: {json.dumps(findings)}"}]).choices[0].message.content
    return {"team": team, "findings": findings, "answer": final}

result = supervisor("Why is Central underwriting margin below forecast, will it get worse, and what is a 50% recovery of the risk-score gap worth?")
print(result["answer"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · The same tools through managed MCP (for the app and other MCP clients)
# MAGIC A workspace admin enables **Managed MCP Servers** under *Previews*. The servers then sit at:
# MAGIC * UC functions: `https://<workspace>/api/2.0/mcp/functions/{catalog}/{schema}`
# MAGIC * AI Search: `https://<workspace>/api/2.0/mcp/ai-search/{catalog}/{schema}/{index}` (older `/mcp/vector-search/` URLs still work)
# MAGIC * Genie Agent: `https://<workspace>/api/2.0/mcp/genie/{genie_space_id}`
# MAGIC
# MAGIC Unity Catalog permissions are enforced on every call. URLs and preview status change often; check *Agents → MCP Servers* in your workspace.

# COMMAND ----------

# DATABRICKS-ONLY: list and call the UC-function tools via the managed MCP server
# %pip install databricks-mcp
from databricks_mcp import DatabricksMCPClient
mcp = DatabricksMCPClient(server_url=f"{w.config.host}/api/2.0/mcp/functions/{CATALOG}/{SCHEMA}", workspace_client=w)
print([t.name for t in mcp.list_tools()])
print(mcp.call_tool(f"{CATALOG}__{SCHEMA}__fi_top_issues", {"n": 5}).content[0].text[:800])
