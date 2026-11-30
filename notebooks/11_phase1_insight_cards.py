# Databricks notebook source
# MAGIC %md
# MAGIC # 11 · Phase 1 — Insight cards (rules first, optional AI rewrite)
# MAGIC
# MAGIC Turns the variance and alert tables into short, business-friendly statements in four groups:
# MAGIC
# MAGIC | Category | Meaning |
# MAGIC |---|---|
# MAGIC | **Needs attention** | Material and unfavourable in a complete month, or unfavourable and getting worse |
# MAGIC | **Went well** | Material and favourable, year to date vs budget, on complete data |
# MAGIC | **Watch** | Not yet material, but persistent drift or a sudden break in the trend |
# MAGIC | **Informational** | Probably timing or data maturity: incomplete claims or a one-time adjustment line |
# MAGIC
# MAGIC Every sentence is produced by a **template filled from table values**, so it can be traced back to a number.
# MAGIC The optional AI step (last cell) only rewrites the wording. It must not add numbers or causes; causes come in Phase 2.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import pandas as pd, numpy as np

trend = spark.table(fqn("gold_variance_trend")).toPandas()
alerts = spark.table(fqn("gold_alerts")).toPandas()
for df in (trend, alerts):
    df["month"] = pd.to_datetime(df["month"])

# Latest month whose claims are complete enough to act on
mat = spark.sql(f"SELECT month, MIN(claims_completion_pct) c FROM {fqn('fact_actual_drivers')} GROUP BY month").toPandas()
mat["month"] = pd.to_datetime(mat.month)
LATEST_COMPLETE = mat[mat.c >= MIN_CLAIMS_COMPLETION].month.max()
REPORT = pd.Timestamp(REPORT_MONTH)
print("Reporting month:", REPORT.date(), "| latest complete month:", LATEST_COMPLETE.date())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Helpers: number formatting and "where is it concentrated?"

# COMMAND ----------

def money(x):
    a = abs(x)
    s = f"${a/1e6:,.1f}M" if a >= 1e6 else f"${a/1e3:,.0f}K"
    return s

def mon(ts):
    return pd.Timestamp(ts).strftime("%B %Y")

def where(component, month, basis, col="variance_total"):
    """Which region carries most of this component's variance, and is the effect broad or concentrated?"""
    sub = trend[(trend.component_code == component) & (trend.month == month) & (trend.basis == basis) & (trend.level == "Region")]
    if sub.empty or sub[col].abs().sum() == 0:
        return ""
    total = sub[col].sum()
    same_sign = sub[np.sign(sub[col]) == np.sign(total)]
    top = sub.loc[sub[col].abs().idxmax()]
    share = top[col] / total if total else 0
    if len(same_sign) == len(sub) and share < 0.5:
        return f"All four regions moved the same way; the largest is {top.member} ({money(top[col])})."
    if share >= 0.6:
        return f"Concentrated in {top.member} ({share:.0%} of the variance)."
    return f"Largest in {top.member} ({money(top[col])})."

_c = spark.table(fqn("dim_component")).toPandas()
_name = dict(zip(_c.component_code, _c.component_name))
LABEL = {r.component_code: (f"{_name[r.parent_code]}: {r.component_name}" if r.level >= 2 and pd.notna(r.parent_code) else r.component_name)
         for r in _c.itertuples()}

def sentence(r, period_label, basis_label):
    name = LABEL.get(r.component_code, r.component_name)
    if r.is_ratio:
        return (f"{name} was {r.actual_total:.1%} in {period_label}, {abs(r.variance_total)*100:.1f} points "
                f"{'above' if r.variance_total > 0 else 'below'} {basis_label} ({r.forecast_total:.1%}).")
    if r.component_code == "MEMBERSHIP":
        return (f"Membership was {r.actual_total:,.0f} member months in {period_label}, {abs(r.variance_pct):.1%} "
                f"{'above' if r.variance_total > 0 else 'below'} {basis_label}.")
    pm = ""
    if pd.notna(r.get("actual_pmpm")) and pd.notna(r.get("forecast_pmpm")):
        pm = f" (${r.actual_pmpm:,.2f} vs ${r.forecast_pmpm:,.2f} PMPM)"
    if r.forecast_total < 0:      # credit lines (rebates, sequestration): talk about the size of the offset
        return (f"{name} offset was {money(r.variance_total)} {'smaller' if r.variance_total > 0 else 'larger'} than "
                f"{basis_label} in {period_label}{pm}.")
    return (f"{name} was {money(r.variance_total)} ({abs(r.variance_pct):.1%}) {'above' if r.variance_total > 0 else 'below'} "
            f"{basis_label} in {period_label}{pm}.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Card set 1 · Latest complete month vs latest forecast (what needs attention now)

# COMMAND ----------

cards = []
def add(category, scope, r, text, priority, period, basis):
    cards.append(dict(card_id=f"{scope}|{r.component_code}|{r.level}|{r.member}", report_month=REPORT.date(), period=period,
                      basis=basis, category=category, level=r.level, member=r.member, component_code=r.component_code,
                      component_name=r.component_name, favorability=r.favorability, severity=r.get("severity", None),
                      variance_total=None if r.is_ratio else float(r.variance_total),
                      variance_pct=None if r.is_ratio else float(r.variance_pct) if pd.notna(r.variance_pct) else None,
                      variance_points=float(r.variance_total * 100) if r.is_ratio else None,
                      insight_text=text, priority=priority, evidence_type="Deterministic (calculated)"))

KEY_KPIS = ["UNDERWRITING_MARGIN", "MER", "TOTAL_REVENUE", "TOTAL_EXPENSE", "MEMBERSHIP"]
m_alerts = alerts[(alerts.month == LATEST_COMPLETE) & (alerts.level == "Total")].copy()
# Avoid saying the same thing twice: drop a subtotal when one of its own children explains >= 80% of it
parent_of = dict(zip(*[spark.table(fqn("dim_component")).toPandas()[c] for c in ("component_code", "parent_code")]))
var_by = dict(zip(m_alerts.component_code, m_alerts.variance_total))
redundant = {parent_of[c] for c, v in var_by.items()
             if parent_of.get(c) in var_by and np.sign(v) == np.sign(var_by[parent_of[c]]) and abs(v) >= 0.8 * abs(var_by[parent_of[c]])}
m_alerts = m_alerts[~m_alerts.component_code.isin(redundant)]
for _, r in m_alerts.sort_values(["sev_rank", "variance_total"], key=lambda s: s if s.name == "sev_rank" else -s.abs()).iterrows():
    if not r.is_ratio and abs(r.variance_total) < 500_000:
        continue                                   # too small to put in front of executives
    if r.favorability == "Unfavorable" and (r.severity in ("High", "Medium") or abs(r.streak_months) >= 3):
        cat = "Needs attention"
    elif "ONE_TIME_CHECK" in r.alert_types:
        cat = "Informational"
    elif r.favorability == "Favorable" and r.severity in ("High", "Medium"):
        cat = "Went well"
    else:
        cat = "Watch"
    text = sentence(r, mon(r.month), "the latest forecast")
    if abs(r.streak_months) >= 2:
        text += f" It is the {abs(int(r.streak_months))}{'nd' if abs(r.streak_months)==2 else 'rd' if abs(r.streak_months)==3 else 'th'} month in a row {'above' if r.variance_total > 0 else 'below'} forecast."
    if "ANOMALY" in r.alert_types:
        text += " The month-on-month jump is far outside its normal range."
    if not r.is_ratio:
        text += " " + where(r.component_code, r.month, "vs Latest Forecast")
    text += f" {r.favorability} for margin."
    add(cat, "M", r, text.strip(), int(r.sev_rank), mon(r.month), "vs Latest Forecast")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Card set 2 · Year to date vs budget (what went well and what did not)
# MAGIC YTD runs to the latest **complete** month. Only leaf components and the headline KPIs are used, so a subtotal and its own children are not counted twice.

# COMMAND ----------

ytd = trend[(trend.month == LATEST_COMPLETE) & (trend.basis == "vs Budget") & (trend.level == "Total") & (~trend.is_ratio)].copy()
comp = spark.table(fqn("dim_component")).toPandas()
leaf = set(comp.loc[~comp.is_calculated, "component_code"])
ytd = ytd[ytd.component_code.isin(leaf | set(KEY_KPIS)) & (ytd.component_code != "MEMBERSHIP")]
ytd["abs_ytd"] = ytd.ytd_variance.abs()
floor_ytd = 3_000_000
for _, r in ytd[ytd.abs_ytd >= floor_ytd].sort_values("abs_ytd", ascending=False).head(12).iterrows():
    fav = "Favorable" if np.sign(r.ytd_variance) * r.favorable_direction > 0 else "Unfavorable"
    cat = "Went well" if fav == "Favorable" else "Needs attention"
    one_time = r.component_code in {"REVENUE_ADJ", "PVR_REVENUE_ADJ", "MA_RAR_NONESRD_ADJ", "FFS_CLAIMS_ADJ", "PARTB_PHARM_ADJ"}
    if one_time:
        cat = "Informational"
    text = (f"Year to date (Jan–{LATEST_COMPLETE.strftime('%b %Y')}), {LABEL.get(r.component_code)} is {money(r.ytd_variance)} "
            f"({abs(r.ytd_variance_pct):.1%}) {'above' if r.ytd_variance > 0 else 'below'} budget. {fav} for margin."
            + (" This is an adjustment line, so check whether it is a one-time item before treating it as a trend." if one_time else ""))
    rr = r.copy(); rr["favorability"] = fav; rr["severity"] = None
    add(cat, "YTD", rr, text, 2 if cat == "Needs attention" else 3, f"YTD {LATEST_COMPLETE.strftime('%b %Y')}", "vs Budget")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Card set 3 · The reporting month (preliminary): what *not* to act on yet

# COMMAND ----------

pre = alerts[(alerts.month == REPORT) & (alerts.level == "Total") & alerts.alert_types.str.contains("PRELIMINARY")]
um = pre[pre.component_code == "UNDERWRITING_MARGIN"]
if not um.empty:
    r = um.iloc[0]
    text = (f"{mon(REPORT)} shows underwriting margin {money(r.variance_total)} {'above' if r.variance_total > 0 else 'below'} forecast, "
            f"but claims for that month are only {r.claims_completion_pct:.0%} complete. Treat the apparent "
            f"{'saving' if r.variance_total > 0 else 'shortfall'} as provisional until claims run out.")
    add("Informational", "PRE", r, text, 4, mon(REPORT), "vs Latest Forecast")
pre_unfav = pre[(pre.favorability == "Unfavorable") & (pre.severity.isin(["High", "Medium"]))]
pv = dict(zip(pre_unfav.component_code, pre_unfav.variance_total))
pre_unfav = pre_unfav[~pre_unfav.component_code.isin({parent_of[c] for c, x in pv.items() if parent_of.get(c) in pv and abs(x) >= 0.8 * abs(pv[parent_of[c]])})]
for _, r in pre_unfav.iterrows():
    text = sentence(r, mon(REPORT), "the latest forecast") + (
        f" Claims are only {r.claims_completion_pct:.0%} complete, so the final overrun is likely to be larger.")
    add("Needs attention", "PRE", r, text, 1, mon(REPORT), "vs Latest Forecast")

cards_df = pd.DataFrame(cards).drop_duplicates("card_id")
cards_df["category_order"] = cards_df.category.map({"Needs attention": 1, "Went well": 2, "Watch": 3, "Informational": 4})
cards_df = cards_df.sort_values(["category_order", "priority"]).reset_index(drop=True)
cards_df["insight_text_ai"] = None
save_table(cards_df, "gold_insight_cards", "Phase 1 insight statements (template-based, traceable to gold tables)")
for c, grp in cards_df.groupby("category_order"):
    print(f"\n### {grp.category.iloc[0]}")
    for t in grp.insight_text:
        print(" •", t)

# COMMAND ----------

# DATABRICKS-ONLY: optional AI rewrite of each card with ai_query (needs a Foundation Model endpoint)
# The prompt forbids new numbers and causes. Section 3 of the handbook explains why: Phase 1 is "what", not "why".
# v2: compute into pandas first, then overwrite (avoids reading and replacing the same table in one statement)
if USE_LLM:
    rewritten = spark.sql(f"""
    SELECT * EXCEPT (insight_text_ai),
      ai_query('{LLM_ENDPOINT}',
        CONCAT('Rewrite this finding as one short sentence for a health-plan executive. ',
               'Keep every number exactly as written. Do not add causes, numbers or advice. Finding: ', insight_text),
        modelParameters => named_struct('temperature', 0.0, 'max_tokens', 120),
        failOnError => false).result AS insight_text_ai
    FROM {fqn('gold_insight_cards')}
    """).toPandas()
    save_table(rewritten, "gold_insight_cards", "Phase 1 insight statements (template-based, with AI rewording)")
display(spark.table(fqn("gold_insight_cards")).select("category", "insight_text", "insight_text_ai"))
