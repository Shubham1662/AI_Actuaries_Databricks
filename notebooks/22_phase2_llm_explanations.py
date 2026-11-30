# Databricks notebook source
# MAGIC %md
# MAGIC # 22 · Phase 2 — Grounded LLM explanations
# MAGIC
# MAGIC The LLM is used for **one job**: turning an evidence package that is already calculated into a clear explanation.
# MAGIC It never queries data and never does arithmetic.
# MAGIC
# MAGIC ```
# MAGIC gold tables ──► evidence package (JSON, every number pre-formatted) ──► LLM (JSON output) ──► validator ──► gold_llm_explanations
# MAGIC ```
# MAGIC
# MAGIC Every driver the LLM writes must carry one of three labels:
# MAGIC
# MAGIC | Label | Allowed when | Example |
# MAGIC |---|---|---|
# MAGIC | `DATA_SUPPORTED` | It restates a calculated decomposition | "The risk-score effect is −$3.1M; members and county rate are on forecast." |
# MAGIC | `POSSIBLE_EXPLANATION` | It cites a matched business event or memo | "Timing matches the July mid-year sweep (event EV05)." |
# MAGIC | `HYPOTHESIS` | It is reasoning beyond the evidence | "Lower chronic-condition capture in new members could explain part of it." |
# MAGIC
# MAGIC The validator then (1) checks every number in the text exists in the evidence and (2) downgrades any event-based driver mislabelled as `DATA_SUPPORTED`.
# MAGIC If no LLM is available (for example in the local test run), a **template narrative** built from the same evidence is stored instead.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# DATABRICKS-ONLY: v2 — make sure the OpenAI-compatible client is available (skip if your environment already has recent versions)
# %pip install -U "databricks-sdk>=0.40" "openai>=1.40"
# dbutils.library.restartPython()   # after a %pip install, then re-run %run ./00_config

# COMMAND ----------

import pandas as pd, numpy as np, json, re

T = lambda n: spark.table(fqn(n)).toPandas()
pri, vmr, rev, ip = T("gold_issue_priority"), T("gold_volume_mix_rate"), T("gold_revenue_drivers"), T("gold_inpatient_drivers")
contrib, em, hist = T("gold_variance_contributors"), T("gold_event_matches"), T("gold_forecast_error_history")
risk, corr, ml, bridge = T("gold_risk_outlook"), T("gold_metric_correlations"), T("gold_ml_anomalies"), T("gold_margin_bridge")
comp = T("dim_component")
_n = dict(zip(comp.component_code, comp.component_name))
LABEL = {r.component_code: (f"{_n[r.parent_code]}: {r.component_name}" if r.level >= 2 and pd.notna(r.parent_code) else r.component_name)
         for r in comp.itertuples()}
for d in (pri, rev, ip, em, ml):
    d["month"] = pd.to_datetime(d["month"])

def m(x):   # money, pre-formatted so the LLM copies rather than computes
    return None if pd.isna(x) else (f"-${abs(x)/1e6:,.1f}M" if x < 0 else f"${x/1e6:,.1f}M") if abs(x) >= 1e6 else (f"-${abs(x)/1e3:,.0f}K" if x < 0 else f"${x/1e3:,.0f}K")
def pc(x, d=1):
    return None if pd.isna(x) else f"{x*100:+.{d}f}%"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Pick the issues to explain
# MAGIC P1 and P2 **driver** issues, de-duplicated so each line is explained once, at Total if it is broad-based or at the region that carries it.
# MAGIC Plus the P1 **headline** issues, which are explained through the margin bridge.

# COMMAND ----------

drivers = pri[(pri.issue_role.str.startswith("Driver")) & pri.priority.isin(["P1", "P2"]) & pri.level.isin(["Total", "Region"])]
drivers = drivers.sort_values("priority_score", ascending=False).drop_duplicates("component_code").head(6)
heads = pri[(pri.issue_role.str.startswith("Headline")) & (pri.priority == "P1") & pri.level.isin(["Total", "Region"])
            & (pri.component_code == "UNDERWRITING_MARGIN")].head(2)
selected = pd.concat([drivers, heads], ignore_index=True)
print(selected[["issue_id", "priority", "issue_role", "priority_score"]].to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Build the evidence package
# MAGIC Each section is tagged with its analytical layer, so the LLM (and the reader) knows where each statement comes from.

# COMMAND ----------

def evidence(i):
    code, lvl, mem, mon = i.component_code, i.level, i.member, i.month
    e = {"issue": {"issue_id": i.issue_id, "line": LABEL[code], "line_code": code, "where": f"{lvl}: {mem}",
                   "month": mon.strftime("%B %Y"), "basis": "vs latest forecast", "direction": i.favorability,
                   "priority": i.priority, "role": i.issue_role},
         "facts [DETERMINISTIC]": {"variance_this_month": m(i.variance_total) if not i.is_ratio else f"{i.variance_total*100:+.1f} pts",
                                   "variance_pct_this_month": pc(i.variance_pct) if not i.is_ratio else None,
                                   "variance_ytd": m(i.ytd_variance), "months_in_a_row": int(abs(i.streak_months)),
                                   "estimated_full_year_impact": m(i.impact_usd)},
         "decomposition [DETERMINISTIC]": {}, "statistics [STATISTICAL]": {}, "ml [ML]": {},
         "candidate_events [POSSIBLE_EXPLANATION]": [], "caveats": []}
    d = e["decomposition [DETERMINISTIC]"]
    v = vmr[(vmr.component_code == code) & (vmr.basis == "vs Latest Forecast") & (vmr.period == "Month") & (vmr.member == mem)]
    if not v.empty:
        v = v.iloc[0]; d["volume_mix_rate"] = {"volume_effect": m(v.volume_effect), "mix_effect": m(v.mix_effect), "rate_effect": m(v.rate_effect)}
    if code in ("MA_RAR_COMPUTED", "MA_RISK_ADJ_REV", "MA_PREMIUM", "TOTAL_REVENUE") or (code == "UNDERWRITING_MARGIN" and lvl == "Region"):
        r = rev[(rev.month == mon) & (rev.basis == "vs Latest Forecast")]
        if lvl == "Region":
            r = r[r.tier1_region == mem]
        d["ma_revenue_drivers"] = {"membership_effect": m(r.membership_effect.sum()), "county_rate_effect": m(r.county_rate_effect.sum()),
                                   "risk_score_effect": m(r.risk_score_effect.sum())}
        if lvl == "Region" and len(r):
            d["ma_revenue_drivers"].update({"risk_score_actual": f"{r.a_risk.iloc[0]:.3f}", "risk_score_forecast": f"{r.f_risk.iloc[0]:.3f}",
                                            "risk_score_change": pc(r.risk_score_var_pct.iloc[0])})
    if code in ("FFS_INPATIENT", "FFS_CLAIMS", "MA_CLAIMS") or (code == "UNDERWRITING_MARGIN" and lvl == "Region"):
        x = ip[(ip.month == mon) & (ip.basis == "vs Latest Forecast")]
        if lvl == "Region":
            x = x[x.tier1_region == mem]
        d["inpatient_drivers"] = {"utilization_effect": m(x.utilization_effect.sum()), "unit_cost_effect": m(x.unit_cost_effect.sum()),
                                  "volume_effect": m(x.volume_effect.sum())}
        if lvl == "Region" and len(x):
            d["inpatient_drivers"].update({"admits_per_1000_change": pc(x.utilization_var_pct.iloc[0]), "cost_per_admit_change": pc(x.unit_cost_var_pct.iloc[0])})
    if code in ("UNDERWRITING_MARGIN",):
        b = bridge[(bridge.basis == "vs Latest Forecast") & (bridge.period == "Month") & (bridge.level == lvl) & (bridge.member == mem)
                   & ~bridge.step_code.isin(["FORECAST_MARGIN", "ACTUAL_MARGIN"])]
        b = b.reindex(b.margin_impact.abs().sort_values(ascending=False).index).head(5)
        d["margin_bridge_top_steps"] = {r.step_name: m(r.margin_impact) for r in b.itertuples()}
    c = contrib[(contrib.component_code == code) & (contrib.period == "Month") & (contrib.level == ("Region" if lvl == "Total" else "Market"))]
    if lvl == "Region":
        c = c[c.member.isin(spark.table(fqn("dim_plan")).filter(f"tier1_region = '{mem}'").toPandas().tier2_market)]
    if not c.empty:
        c = c.reindex(c.variance_total.abs().sort_values(ascending=False).index).head(4)
        d["where_it_sits"] = {r.member: m(r.variance_total) for r in c.itertuples()}
        if lvl == "Total":
            d["concentration_0_to_1 (0 = spread evenly, 1 = one region)"] = round(float(c.concentration.iloc[0]), 2)
    s = e["statistics [STATISTICAL]"]
    h = hist[(hist.level == lvl) & (hist.member == mem) & (hist.component_code == code)]
    if not h.empty and pd.notna(i.z_vs_history):
        s["typical_monthly_miss_pct"] = f"{h.hist_mape.iloc[0]:.1f}%"
        s["z_vs_history"] = round(float(i.z_vs_history), 1)
        s["unusual_vs_history"] = bool(abs(i.z_vs_history) >= 2)
    o = risk[(risk.level == lvl) & (risk.member == mem) & (risk.component_code == code) & (risk.horizon_months == 3)]
    if not o.empty:
        s["prob_material_unfavorable_miss_in_3_months"] = f"{o.prob_unfavorable_breach.iloc[0]:.0%}"
    rel = corr[(corr.relationship == "Cross-component") & (corr.pearson_r.abs() >= 0.6) & ((corr.component_a == code) | (corr.component_b == code))]
    if not rel.empty:
        s["moves_with (association only)"] = {(r.component_b if r.component_a == code else r.component_a): round(float(r.pearson_r), 2) for r in rel.itertuples()}
    a = ml[(ml.component_code == code) & (ml.month == mon)]
    if lvl == "Region":
        a = a[a.member.isin(spark.table(fqn("dim_plan")).filter(f"tier1_region = '{mem}'").toPandas().tier2_market.tolist() + [mem])]
    if not a.empty:
        e["ml [ML]"] = {"max_anomaly_score_0_to_1": round(float(a.anomaly_score.max()), 2), "flagged_by_isolation_forest": bool(a.is_ml_anomaly.any())}
    ev = em[(em.component_code == code) & (em.level == lvl) & (em.member == mem)].sort_values("match_score", ascending=False).drop_duplicates("event_id").head(3)
    e["candidate_events [POSSIBLE_EXPLANATION]"] = [{"event_id": r.event_id, "month": str(r.event_month), "description": r.event_description,
                                                     "source": r.event_source, "match_score": float(r.match_score)} for r in ev.itertuples()]
    if i.is_preliminary:
        e["caveats"].append(f"Claims for {mon:%B %Y} are only {i.claims_completion_pct:.0%} complete.")
    if code in ("REVENUE_ADJ", "PVR_REVENUE_ADJ", "FFS_CLAIMS_ADJ"):
        e["caveats"].append("Adjustment line: may be a one-time item.")
    return e

packages = {r.issue_id: evidence(r) for r in selected.itertuples()}
print(json.dumps(packages[selected.issue_id.iloc[0]], indent=2)[:3000])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Prompt and output contract

# COMMAND ----------

SYSTEM_PROMPT = """You are a Medicare Advantage forecasting analyst writing for business leaders.
You receive an evidence package about one forecast variance. Write an explanation using ONLY that evidence.
Rules:
1. Copy numbers exactly as written in the evidence. Never calculate, round differently or invent a number.
2. Each driver must have evidence_type:
   - DATA_SUPPORTED: restates a [DETERMINISTIC] decomposition or [STATISTICAL]/[ML] result.
   - POSSIBLE_EXPLANATION: based on a candidate event; say it "may" explain the variance and name the event_id.
   - HYPOTHESIS: your own reasoning not directly in the evidence. Keep at most one, and say how to test it.
3. Do not treat a variance as a business problem when the caveats say the data is preliminary or one-time.
4. Correlations are associations, not causes.
5. Recommended checks must be concrete and owned by a function (actuarial, finance, provider contracting, pharmacy, risk adjustment).
6. Plain English, no jargon without explanation, under 160 words in total across all text fields.
Return JSON only, matching the schema."""

RESPONSE_SCHEMA = {"type": "json_schema", "json_schema": {"name": "variance_explanation", "strict": True, "schema": {
    "type": "object", "additionalProperties": False,
    "required": ["headline", "what_happened", "drivers", "business_impact", "recommended_checks", "confidence", "caveats"],
    "properties": {
        "headline": {"type": "string"}, "what_happened": {"type": "string"},
        "drivers": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                    "required": ["statement", "evidence_type", "evidence_refs"],
                    "properties": {"statement": {"type": "string"},
                                   "evidence_type": {"type": "string", "enum": ["DATA_SUPPORTED", "POSSIBLE_EXPLANATION", "HYPOTHESIS"]},
                                   "evidence_refs": {"type": "array", "items": {"type": "string"}}}}},
        "business_impact": {"type": "string"}, "recommended_checks": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "string", "enum": ["High", "Medium", "Low"]}, "caveats": {"type": "array", "items": {"type": "string"}}}}}}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Validator (runs on every LLM answer)

# COMMAND ----------

NUM = re.compile(r"[-+]?\$?\d[\d,]*\.?\d*(?:\s?(?:pts|points)\b|[MK%](?![A-Za-z]))?")
def numbers_in(text):
    out = set()
    for t in NUM.findall(text or ""):
        t = t.strip().replace(" points", " pts").replace(",", "").rstrip(".")
        if re.fullmatch(r"[-+]?\d{1,2}", t):        # small bare integers (e.g. "3 months", "Q3") are allowed
            continue
        if re.fullmatch(r"20\d\d", t):              # years and contract numbers such as H2001
            continue
        out.add(t.lstrip("+"))
    return out

def validate(answer: dict, ev: dict):
    ev_text = json.dumps(ev)
    allowed = {n.lstrip("+-").replace(",", "") for n in numbers_in(ev_text)}
    text = " ".join([answer.get("headline", ""), answer.get("what_happened", ""), answer.get("business_impact", "")]
                    + [d["statement"] for d in answer.get("drivers", [])])
    ungrounded = sorted(n for n in numbers_in(text) if n.lstrip("-+") not in allowed)
    fixes = []
    for d in answer.get("drivers", []):
        if d["evidence_type"] == "DATA_SUPPORTED" and any(str(r).startswith("EV") for r in d.get("evidence_refs", [])):
            d["evidence_type"] = "POSSIBLE_EXPLANATION"; fixes.append("event-based driver relabelled POSSIBLE_EXPLANATION")
    n_h = sum(d["evidence_type"] == "HYPOTHESIS" for d in answer.get("drivers", []))
    return {"grounding_pass": len(ungrounded) == 0, "ungrounded_numbers": ungrounded, "label_fixes": fixes, "n_hypotheses": n_h}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Template narrative (fallback when no LLM is available, and a baseline to compare against)

# COMMAND ----------

def template(ev):
    i, f, d = ev["issue"], ev["facts [DETERMINISTIC]"], ev["decomposition [DETERMINISTIC]"]
    drivers = []
    if "ma_revenue_drivers" in d:
        x = d["ma_revenue_drivers"]
        drivers.append({"statement": f"Risk-score effect {x['risk_score_effect']}, membership effect {x['membership_effect']}, county-rate effect {x['county_rate_effect']}.",
                        "evidence_type": "DATA_SUPPORTED", "evidence_refs": ["ma_revenue_drivers"]})
    if "inpatient_drivers" in d:
        x = d["inpatient_drivers"]
        drivers.append({"statement": f"Inpatient unit-cost effect {x['unit_cost_effect']}, utilisation effect {x['utilization_effect']}.",
                        "evidence_type": "DATA_SUPPORTED", "evidence_refs": ["inpatient_drivers"]})
    if "volume_mix_rate" in d:
        x = d["volume_mix_rate"]
        drivers.append({"statement": f"Rate effect {x['rate_effect']}, volume {x['volume_effect']}, mix {x['mix_effect']}.",
                        "evidence_type": "DATA_SUPPORTED", "evidence_refs": ["volume_mix_rate"]})
    if "margin_bridge_top_steps" in d:
        steps = "; ".join(f"{k} {v}" for k, v in list(d["margin_bridge_top_steps"].items())[:3])
        drivers.append({"statement": f"Largest margin bridge steps: {steps}.", "evidence_type": "DATA_SUPPORTED", "evidence_refs": ["margin_bridge"]})
    for c in ev["candidate_events [POSSIBLE_EXPLANATION]"][:2]:
        if c["match_score"] >= 0.5:
            drivers.append({"statement": f"May relate to {c['event_id']}: {c['description']} ({c['month']}).",
                            "evidence_type": "POSSIBLE_EXPLANATION", "evidence_refs": [c["event_id"]]})
    where = "company-wide" if i["where"].startswith("Total") else "in " + i["where"].split(": ")[1]
    pct = f" ({f['variance_pct_this_month']})" if f.get("variance_pct_this_month") else ""
    key = ""
    if "inpatient_drivers" in d and d["inpatient_drivers"].get("cost_per_admit_change"):
        key = f"; cost per admit {d['inpatient_drivers']['cost_per_admit_change']}"
    elif "ma_revenue_drivers" in d and d["ma_revenue_drivers"].get("risk_score_change"):
        key = f"; risk score {d['ma_revenue_drivers']['risk_score_change']}"
    return {"headline": f"{i['line']} {where}: {f['variance_this_month']}{pct} vs forecast, {i['month']}{key}",
            "what_happened": f"{i['line']} was {f['variance_this_month']} vs the latest forecast in {i['month']}; {f['variance_ytd']} year to date; "
                             f"{f['months_in_a_row']} month(s) in a row.",
            "drivers": drivers, "business_impact": f"Estimated full-year impact {f['estimated_full_year_impact']}.",
            "recommended_checks": ["Confirm the candidate event with its owner before acting."],
            "confidence": "Medium", "caveats": ev["caveats"]}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6 · Generate, validate, store

# COMMAND ----------

_client = None
def call_llm(ev):
    """Calls a Databricks-hosted chat model through the OpenAI-compatible client. Returns None if unavailable.
    v2: tries strict JSON schema, then plain JSON mode, then free text, because model endpoints differ in what they support."""
    global _client
    if not USE_LLM:
        return None
    try:
        if _client is None:
            from databricks.sdk import WorkspaceClient          # needs databricks-sdk >= 0.40 and the openai package
            _client = WorkspaceClient().serving_endpoints.get_open_ai_client()
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Evidence package:\n" + json.dumps(ev, indent=1)}]
        for fmt in (RESPONSE_SCHEMA, {"type": "json_object"}, None):
            try:
                kw = {"response_format": fmt} if fmt else {}
                resp = _client.chat.completions.create(model=LLM_ENDPOINT, temperature=0.0, max_tokens=900, messages=msgs, **kw)
                txt = resp.choices[0].message.content.strip()
                txt = txt[txt.find("{"): txt.rfind("}") + 1]           # tolerate code fences around the JSON
                ans = json.loads(txt)
                if all(k in ans for k in ("headline", "what_happened", "drivers")):
                    return ans
            except Exception as inner:
                last = inner
        print("LLM returned no usable JSON, using template:", str(last)[:200])
        return None
    except Exception as ex:
        print("LLM call failed, using template:", type(ex).__name__, str(ex)[:200])
        return None

rows = []
for iid, ev in packages.items():
    ans = call_llm(ev)
    source = LLM_ENDPOINT if ans else "template"
    ans = ans or template(ev)
    chk = validate(ans, ev)
    if not chk["grounding_pass"] and source != "template":   # one retry, then fall back
        retry = call_llm({**ev, "validator_feedback": f"These numbers were not in the evidence: {chk['ungrounded_numbers']}. Use only evidence numbers."})
        if retry and validate(retry, ev)["grounding_pass"]:
            ans, chk = retry, validate(retry, ev)
        else:
            ans, source, chk = template(ev), "template (LLM failed validation)", validate(template(ev), ev)
    rows.append(dict(issue_id=iid, generated_by=source, headline=ans["headline"], what_happened=ans["what_happened"],
                     drivers_json=json.dumps(ans["drivers"]), business_impact=ans["business_impact"],
                     recommended_checks=json.dumps(ans["recommended_checks"]), confidence=ans["confidence"],
                     caveats=json.dumps(ans["caveats"]), evidence_json=json.dumps(ev), grounding_pass=chk["grounding_pass"],
                     ungrounded_numbers=json.dumps(chk["ungrounded_numbers"]), label_fixes=json.dumps(chk["label_fixes"]),
                     review_status="Pending review"))
expl = pd.DataFrame(rows)
save_table(expl, "gold_llm_explanations", "Explanations per priority issue with evidence, labels and validation results")
for r in expl.itertuples():
    print(f"\n[{r.generated_by}] {r.headline}\n  {r.what_happened}")
    for d in json.loads(r.drivers_json):
        print(f"  - ({d['evidence_type']}) {d['statement']}")
    print("  grounding_pass:", r.grounding_pass)
