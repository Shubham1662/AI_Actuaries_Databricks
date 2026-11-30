# Databricks notebook source
# MAGIC %md
# MAGIC # 10 · Phase 1 — Variance, trend and alerts (deterministic analytics)
# MAGIC
# MAGIC **What this notebook produces** (all Unity Catalog tables, ready for Power BI):
# MAGIC
# MAGIC | Table | Grain | Purpose |
# MAGIC |---|---|---|
# MAGIC | `component_rollup_map` | ancestor × leaf | How leaf components add up to dashboard rows (MA Premium, Total Expense, Underwriting Margin…) |
# MAGIC | `plan_level_map` | plan × level | The 4 tiers plus Total and Product, so every number exists at every level |
# MAGIC | `gold_component_monthly` | scenario × month × level × member × component | Totals and PMPM for actuals and every forecast version |
# MAGIC | `gold_forecast_variance` | month × basis × level × member × component | Actual vs forecast, $ and %, PMPM, favourable / unfavourable |
# MAGIC | `gold_variance_trend` | same | Year-to-date, rolling 3 months, streak of same-direction misses, MoM and YoY |
# MAGIC | `gold_alerts` | alert | Threshold, persistence, anomaly and data-maturity alerts for the reporting month |
# MAGIC
# MAGIC Everything here is **deterministic**: arithmetic and rules. No model or LLM touches the numbers.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import pandas as pd, numpy as np
from pyspark.sql import functions as F

comp = spark.table(fqn("dim_component")).toPandas()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Roll-up map: how leaf components build every dashboard row
# MAGIC The parent links in `dim_component` give the revenue and expense subtotals.
# MAGIC The KPI rows (MA Premium, PD Premium, MA Claims, PD Claims, Underwriting Margin) are defined explicitly, with a sign.
# MAGIC At the client, this map is the one artefact you must agree with the actuarial team. Use it to reconcile one month to the Power BI matrix before going further.

# COMMAND ----------

parent = dict(zip(comp.component_code, comp.parent_code))
leaves = comp.loc[~comp.is_calculated, "component_code"].tolist()
rev_leaves = comp.loc[(~comp.is_calculated) & (comp.statement == "Revenue"), "component_code"].tolist()
exp_leaves = comp.loc[(~comp.is_calculated) & (comp.statement == "Expense"), "component_code"].tolist()

rows = []
for leaf in leaves:                       # hierarchy roll-up (each leaf counts in itself and all ancestors)
    node = leaf
    while node is not None and isinstance(node, str):
        rows.append((node, leaf, 1.0))
        node = parent.get(node)

PD_PREM = ["PD_MEMBER_PREMIUM", "PD_DIRECT_SUBSIDY", "PD_REBATES", "PD_RISK_SHARE", "PD_SEQUESTRATION"]
PD_CLM = ["PD_GENERIC", "PD_BRAND", "PD_SPECIALTY"]
kpis = {
    "MA_PREMIUM": [(l, 1.0) for l in rev_leaves if l not in PD_PREM],
    "PD_PREMIUM": [(l, 1.0) for l in PD_PREM],
    "PD_CLAIMS":  [(l, 1.0) for l in PD_CLM],
    "MA_CLAIMS":  [(l, 1.0) for l in exp_leaves if l not in PD_CLM],
    "UNDERWRITING_MARGIN": [(l, 1.0) for l in rev_leaves] + [(l, -1.0) for l in exp_leaves],
}
for k, lst in kpis.items():
    rows += [(k, l, s) for l, s in lst]
rollup = pd.DataFrame(rows, columns=["component_code", "leaf_code", "sign"]).drop_duplicates()
save_table(rollup, "component_rollup_map", "Ancestor/KPI to leaf mapping with sign")

RATIOS = {"MER": ("TOTAL_EXPENSE", "TOTAL_REVENUE"), "MA_MER": ("MA_CLAIMS", "MA_PREMIUM"), "PD_MER": ("PD_CLAIMS", "PD_PREMIUM")}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Level map: Total, the 4 tiers, and Product
# MAGIC Each plan belongs to one member at each level. Joining to this map lets a single `GROUP BY` produce every level at once.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW {fqn('v_plan_level_map')} AS
SELECT plan_id, 'Total'    AS level, 0 AS level_order, 'Summit Medicare' AS member FROM {fqn('dim_plan')} UNION ALL
SELECT plan_id, 'Region',   1, tier1_region   FROM {fqn('dim_plan')} UNION ALL
SELECT plan_id, 'Market',   2, tier2_market   FROM {fqn('dim_plan')} UNION ALL
SELECT plan_id, 'Contract', 3, tier3_contract FROM {fqn('dim_plan')} UNION ALL
SELECT plan_id, 'Plan',     4, tier4_plan     FROM {fqn('dim_plan')} UNION ALL
SELECT plan_id, 'Product',  5, product        FROM {fqn('dim_plan')}
""")
save_table(spark.table(fqn("v_plan_level_map")), "plan_level_map", "Plan to level/member mapping (Total, 4 tiers, Product)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · `gold_component_monthly`: every component at every level, for actuals and each forecast
# MAGIC Totals are summed first and PMPMs are calculated afterwards (amount ÷ member months at that level). Averaging plan-level PMPMs would give the wrong answer.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TEMP VIEW leaf_long AS
SELECT 'ACTUAL' AS scenario, month, plan_id, component_code, amount FROM {fqn('fact_actual_components')}
UNION ALL SELECT 'ACTUAL', month, plan_id, 'MEMBERSHIP', CAST(member_months AS DOUBLE) FROM {fqn('fact_actual_drivers')}
UNION ALL SELECT forecast_version, month, plan_id, component_code, amount FROM {fqn('fact_forecast_components')}
UNION ALL SELECT forecast_version, month, plan_id, 'MEMBERSHIP', CAST(member_months AS DOUBLE) FROM {fqn('fact_forecast_drivers')}
""")

gold = spark.sql(f"""
WITH rolled AS (
  SELECT l.scenario, l.month, l.plan_id, r.component_code, SUM(l.amount * r.sign) AS amount
  FROM leaf_long l JOIN {fqn('component_rollup_map')} r ON l.component_code = r.leaf_code
  GROUP BY ALL          -- MEMBERSHIP is a leaf that maps to itself, so member months come through here once
),
by_level AS (
  SELECT r.scenario, r.month, m.level, m.level_order, m.member, r.component_code, SUM(r.amount) AS amount_total
  FROM rolled r JOIN {fqn('plan_level_map')} m ON r.plan_id = m.plan_id
  GROUP BY ALL
),
mm AS (SELECT scenario, month, level, member, amount_total AS member_months FROM by_level WHERE component_code = 'MEMBERSHIP')
SELECT b.*, mm.member_months,
       CASE WHEN b.component_code = 'MEMBERSHIP' THEN b.amount_total ELSE b.amount_total / mm.member_months END AS amount_pmpm
FROM by_level b JOIN mm USING (scenario, month, level, member)
""")
save_table(gold, "gold_component_monthly", "Component totals and PMPM by scenario, month and level")
# Reconciliation check: member months at Total must equal the drivers table exactly
chk = spark.sql(f"""SELECT (SELECT SUM(amount_total) FROM {fqn('gold_component_monthly')} WHERE scenario='ACTUAL' AND level='Total' AND component_code='MEMBERSHIP')
                         - (SELECT SUM(member_months) FROM {fqn('fact_actual_drivers')}) AS diff""").first().diff
assert abs(chk) < 1, f"member months do not reconcile: {chk}"
print(spark.table(fqn("gold_component_monthly")).count(), "rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Actual vs forecast
# MAGIC Two comparison bases, as finance teams usually report:
# MAGIC * **vs Latest Forecast** — the most recently created version whose horizon covers that month (synthetic data: BUD2026 for Jan–Jun 2026, RF2026Q3 from Jul 2026)
# MAGIC * **vs Budget** — the most recently created *Budget* version covering that month
# MAGIC
# MAGIC v2: the mapping is built from `dim_forecast_version`, so new forecast versions are picked up without code changes.
# MAGIC
# MAGIC `favorable` uses the component's direction: revenue above forecast is favourable, expense above forecast is unfavourable.
# MAGIC Ratios (MER, MA MER, PD MER) are recalculated from totals at each level, and their variance is stated in percentage points.

# COMMAND ----------

fv = spark.table(fqn("dim_forecast_version")).toPandas()
for c in ["created_month", "horizon_start", "horizon_end"]:
    fv[c] = pd.to_datetime(fv[c])
compare = []
for m in pd.date_range(fv.horizon_start.min(), fv.horizon_end.max(), freq="MS"):
    cover = fv[(fv.horizon_start <= m) & (fv.horizon_end >= m)].sort_values("created_month")
    if cover.empty:
        continue
    budget = cover[cover.version_type.str.startswith("Budget")]
    compare.append((m.date(), "vs Latest Forecast", cover.forecast_version.iloc[-1]))
    compare.append((m.date(), "vs Budget", (budget if len(budget) else cover).forecast_version.iloc[-1]))
spark.createDataFrame(pd.DataFrame(compare, columns=["month", "basis", "forecast_version"])).createOrReplaceTempView("compare_map")

var_amt = spark.sql(f"""
SELECT a.month, c.basis, c.forecast_version, a.level, a.level_order, a.member, a.component_code,
       a.amount_total AS actual_total, f.amount_total AS forecast_total,
       a.amount_pmpm  AS actual_pmpm,  f.amount_pmpm  AS forecast_pmpm,
       a.member_months AS actual_mm,   f.member_months AS forecast_mm
FROM {fqn('gold_component_monthly')} a
JOIN compare_map c ON a.month = c.month
JOIN {fqn('gold_component_monthly')} f
  ON f.scenario = c.forecast_version AND f.month = a.month AND f.level = a.level
 AND f.member = a.member AND f.component_code = a.component_code
WHERE a.scenario = 'ACTUAL' AND a.month <= DATE'{REPORT_MONTH}'
""").toPandas()

# Ratio rows (MER family): recalculated from the totals
keys = ["month", "basis", "forecast_version", "level", "level_order", "member"]
wide = var_amt.pivot_table(index=keys, columns="component_code", values=["actual_total", "forecast_total"], aggfunc="sum")
ratio_rows = []
for code, (num, den) in RATIOS.items():
    r = pd.DataFrame({"actual_total": wide[("actual_total", num)] / wide[("actual_total", den)],
                      "forecast_total": wide[("forecast_total", num)] / wide[("forecast_total", den)]}).reset_index()
    r["component_code"] = code
    ratio_rows.append(r)
ratios = pd.concat(ratio_rows, ignore_index=True)
mm_lookup = var_amt[var_amt.component_code == "MEMBERSHIP"][keys + ["actual_mm", "forecast_mm"]]
ratios = ratios.merge(mm_lookup, on=keys, how="left")
var = pd.concat([var_amt, ratios], ignore_index=True)

var = var.merge(comp[["component_code", "component_name", "parent_code", "sort_order", "statement",
                      "favorable_direction", "materiality_pct", "benefit"]], on="component_code", how="left")
var["is_ratio"] = var.component_code.isin(RATIOS)
var["variance_total"] = var.actual_total - var.forecast_total
var["variance_pct"] = np.where(var.is_ratio, np.nan, var.variance_total / var.forecast_total.abs().replace(0, np.nan))
var["variance_pmpm"] = var.actual_pmpm - var.forecast_pmpm
var["variance_points"] = np.where(var.is_ratio, var.variance_total * 100, np.nan)        # ratios: percentage points
var["impact_direction"] = np.sign(var.variance_total) * var.favorable_direction
var["favorability"] = np.select([var.impact_direction > 0, var.impact_direction < 0], ["Favorable", "Unfavorable"], "On forecast")

# Volume vs rate split of the total variance (exact): volume = Δmembers × forecast PMPM, rate = ΔPMPM × actual members
amt = ~var.is_ratio & (var.component_code != "MEMBERSHIP")
var.loc[amt, "volume_effect"] = (var.actual_mm - var.forecast_mm)[amt] * var.forecast_pmpm[amt]
var.loc[amt, "rate_effect"] = (var.actual_pmpm - var.forecast_pmpm)[amt] * var.actual_mm[amt]

# Data maturity (claims run-out) from the drivers table
maturity = spark.sql(f"""SELECT month, MIN(claims_completion_pct) AS claims_completion_pct
                         FROM {fqn('fact_actual_drivers')} GROUP BY month""").toPandas()
var = var.merge(maturity, on="month", how="left")
claims_sensitive = set(comp.loc[comp.statement == "Expense", "component_code"]) | {"MA_CLAIMS", "PD_CLAIMS", "UNDERWRITING_MARGIN", "MER", "MA_MER"}
var["is_preliminary"] = var.component_code.isin(claims_sensitive) & (var.claims_completion_pct < MIN_CLAIMS_COMPLETION)

save_table(var.drop(columns=["parent_code"]), "gold_forecast_variance", "Actual vs forecast by month, basis, level and component")
print(len(var), "variance rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Trend features
# MAGIC * **YTD** variance (calendar year to the reporting month)
# MAGIC * **Rolling 3-month** variance, to smooth one-month noise
# MAGIC * **Streak**: consecutive months missing in the same direction by at least half the materiality threshold. Persistent drift is more important than one spike.
# MAGIC * **MoM** and **YoY** change in the actual PMPM (or ratio)

# COMMAND ----------

v = var.sort_values("month").copy()
g = v.groupby(["basis", "level", "member", "component_code"], sort=False)
v["year"] = pd.to_datetime(v.month).dt.year
v["ytd_actual"] = v.groupby(["basis", "level", "member", "component_code", "year"]).actual_total.cumsum()
v["ytd_forecast"] = v.groupby(["basis", "level", "member", "component_code", "year"]).forecast_total.cumsum()
v["ytd_variance"] = np.where(v.is_ratio, np.nan, v.ytd_actual - v.ytd_forecast)
v["ytd_variance_pct"] = v.ytd_variance / v.ytd_forecast.abs().replace(0, np.nan)
v["roll3_variance"] = g.variance_total.transform(lambda s: s.rolling(3, min_periods=1).sum())

def streak(df):
    thr = np.where(df.is_ratio, df.materiality_pct, df.materiality_pct * 0.5)
    measure = np.where(df.is_ratio, df.variance_total.abs(), df.variance_pct.abs())
    sgn = np.where(measure >= thr, np.sign(df.impact_direction), 0)
    out, run, prev = [], 0, 0
    for s in sgn:
        run = run + 1 if (s != 0 and s == prev) else (1 if s != 0 else 0)
        prev = s
        out.append(int(run * s))      # positive = favourable streak, negative = unfavourable streak
    return pd.Series(out, index=df.index)
# v2: plain loop instead of groupby.apply(include_groups=...), which needs pandas >= 2.2 (DBR 16.4 LTS ships 1.5.3)
v["streak_months"] = 0
for _, idx in v.groupby(["basis", "level", "member", "component_code"], sort=False).groups.items():
    v.loc[idx, "streak_months"] = streak(v.loc[idx]).values

base_val = np.where(v.is_ratio | (v.component_code == "MEMBERSHIP"), v.actual_total, v.actual_pmpm)
v["actual_level_value"] = base_val
v["mom_change_pct"] = g.actual_level_value.transform(lambda s: s.pct_change(fill_method=None))
save_table(v.drop(columns=["year"]), "gold_variance_trend", "Variance with YTD, rolling, streak and MoM features")

# Year-over-year needs history before 2025, so take it from gold_component_monthly
yoy = spark.sql(f"""
SELECT a.month, a.level, a.member, a.component_code,
       try_divide(a.amount_pmpm, p.amount_pmpm) - 1 AS yoy_pmpm_change
FROM {fqn('gold_component_monthly')} a
JOIN {fqn('gold_component_monthly')} p
  ON p.scenario = 'ACTUAL' AND p.month = add_months(a.month, -12) AND p.level = a.level
 AND p.member = a.member AND p.component_code = a.component_code
WHERE a.scenario = 'ACTUAL'
""")
save_table(yoy, "gold_yoy_change", "Year-over-year PMPM change of actuals")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 · Alerts for the reporting month
# MAGIC | Rule | Fires when | Why |
# MAGIC |---|---|---|
# MAGIC | `THRESHOLD` | variance ≥ the component's materiality % **and** ≥ the $ floor for that level | Material miss this month |
# MAGIC | `PERSISTENT` | streak ≥ 3 months (and not already a threshold alert) | Slow drift that one-month views miss |
# MAGIC | `ANOMALY` | robust z-score of this month's PMPM change vs the previous 24 months ≥ 3.5 | Sudden break in the actual series, whatever the forecast said |
# MAGIC | `ONE_TIME_CHECK` | the variance sits on an adjustment line | Probably timing or a one-off; confirm before acting |
# MAGIC | `PRELIMINARY` | claims completion < 97% | The month is not fully paid; an apparent saving may disappear |
# MAGIC
# MAGIC Severity: **High** = at least 2× both thresholds; **Medium** = material; **Low** = persistent or anomaly only.
# MAGIC In a preliminary month, a **favourable** claims variance is capped at Low because the saving may disappear as claims run out.
# MAGIC An **unfavourable** one keeps its severity, because the final number will probably be worse.

# COMMAND ----------

ABS_FLOOR = {"Total": 1_000_000, "Region": 400_000, "Product": 400_000, "Market": 200_000, "Contract": 200_000, "Plan": 100_000}
SKIP_ALERTS = {"PD_CLAIMS_DETAIL", "MA_RAR_NONESRD"}   # duplicates of PD_CLAIMS / MA_RAR_COMPUTED in the matrix
ADJ_LINES = {"REVENUE_ADJ", "PVR_REVENUE_ADJ", "MA_RAR_NONESRD_ADJ", "FFS_CLAIMS_ADJ", "PARTB_PHARM_ADJ"}

def robust_z(series):
    """z-score of the last value vs the previous 24 values, using median and MAD (robust to old spikes)."""
    s = series.dropna()
    if len(s) < 13:
        return np.nan
    hist, last = s.iloc[-25:-1], s.iloc[-1]
    mad = (hist - hist.median()).abs().median() * 1.4826
    return np.nan if mad == 0 else (last - hist.median()) / mad

hist = spark.sql(f"""SELECT month, level, member, component_code, amount_pmpm, amount_total
                     FROM {fqn('gold_component_monthly')} WHERE scenario = 'ACTUAL' ORDER BY month""").toPandas()
hist["val"] = np.where(hist.component_code == "MEMBERSHIP", hist.amount_total, hist.amount_pmpm)
hist["chg"] = hist.groupby(["level", "member", "component_code"]).val.transform(lambda s: s.pct_change(fill_method=None))
hist = hist[pd.to_datetime(hist.month) <= pd.Timestamp(REPORT_MONTH)]
z = hist.groupby(["level", "member", "component_code"]).chg.apply(robust_z).rename("anomaly_z").reset_index()

def build_alerts(month):
    cur = v[(v.month == pd.Timestamp(month).date()) & (v.basis == "vs Latest Forecast")].merge(
        z, on=["level", "member", "component_code"], how="left")
    floor = cur.level.map(ABS_FLOOR)
    pct_hit = np.where(cur.is_ratio, cur.variance_total.abs() >= cur.materiality_pct,
                       cur.variance_pct.abs() >= cur.materiality_pct)
    abs_hit = np.where(cur.is_ratio, True, cur.variance_total.abs() >= floor)
    big = np.where(cur.is_ratio, cur.variance_total.abs() >= 2 * cur.materiality_pct,
                   (cur.variance_pct.abs() >= 2 * cur.materiality_pct) & (cur.variance_total.abs() >= 2 * floor))
    out = []
    for i, r in cur.reset_index(drop=True).iterrows():
        if r.component_code in SKIP_ALERTS:
            continue
        types = []
        if pct_hit[i] and abs_hit[i]:
            types.append("THRESHOLD")
        if abs(r.streak_months) >= 3 and "THRESHOLD" not in types and (r.is_ratio or abs(r.variance_total) >= floor.iloc[i] / 2):
            types.append("PERSISTENT")
        if pd.notna(r.anomaly_z) and abs(r.anomaly_z) >= 3.5 and r.level in ("Total", "Region", "Product"):
            types.append("ANOMALY")
        if not types:
            continue
        if r.component_code in ADJ_LINES:
            types.append("ONE_TIME_CHECK")
        if r.is_preliminary:
            types.append("PRELIMINARY")
        sev = "High" if (big[i] and "THRESHOLD" in types) else ("Medium" if "THRESHOLD" in types else "Low")
        if r.is_preliminary and r.impact_direction > 0:
            sev = "Low"          # an apparent saving on incomplete claims may disappear as claims run out
        out.append({**r.to_dict(), "alert_types": ",".join(types), "severity": sev})
    return pd.DataFrame(out)

ALERT_MONTHS = [(pd.Timestamp(REPORT_MONTH) - pd.DateOffset(months=k)).strftime("%Y-%m-%d") for k in (2, 1, 0)]
alerts = pd.concat([build_alerts(m) for m in ALERT_MONTHS], ignore_index=True)
alerts["alert_id"] = (alerts.month.astype(str) + "|" + alerts.level + "|" + alerts.member + "|" + alerts.component_code)
alerts["sev_rank"] = alerts.severity.map({"High": 1, "Medium": 2, "Low": 3})
alerts = alerts.sort_values(["month", "sev_rank", "level_order"], ascending=[False, True, True])
keep = ["alert_id", "month", "basis", "forecast_version", "level", "level_order", "member", "component_code", "component_name",
        "statement", "benefit", "favorability", "severity", "sev_rank", "alert_types", "actual_total", "forecast_total",
        "variance_total", "variance_pct", "variance_points", "actual_pmpm", "forecast_pmpm", "variance_pmpm",
        "volume_effect", "rate_effect", "ytd_variance", "ytd_variance_pct", "streak_months", "anomaly_z",
        "is_ratio", "is_preliminary", "claims_completion_pct", "impact_direction"]
save_table(alerts[keep], "gold_alerts", "Rule-based alerts for the latest three months")

print(alerts[alerts.month == pd.Timestamp(REPORT_MONTH).date()].groupby(["severity", "level"]).size().unstack(fill_value=0))
