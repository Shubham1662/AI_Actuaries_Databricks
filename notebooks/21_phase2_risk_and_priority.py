# Databricks notebook source
# MAGIC %md
# MAGIC # 21 · Phase 2 — Is it unusual, how big is the risk, what comes first?
# MAGIC
# MAGIC | Table | Layer | What it adds |
# MAGIC |---|---|---|
# MAGIC | `gold_forecast_error_history` | Statistical | Normal forecast error per component (2025 back-test + 2026 H1), so a miss is judged against history |
# MAGIC | `gold_ml_anomalies` | ML | Isolation Forest score across all tiers: unusual *combinations* of size, trend and persistence |
# MAGIC | `gold_risk_outlook` | Statistical | Trend of each variance projected 3 months ahead, with the chance of breaching materiality |
# MAGIC | `gold_event_matches` | Rule-based | Business events that fit the issue's place, line and timing: *possible* explanations |
# MAGIC | `gold_issue_priority` | Deterministic score | One ranked list combining $ impact, persistence, unusualness and data confidence |

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import pandas as pd, numpy as np
from scipy import stats

trend = spark.table(fqn("gold_variance_trend")).toPandas()
trend["month"] = pd.to_datetime(trend.month)
comp = spark.table(fqn("dim_component")).toPandas()
mat = spark.sql(f"SELECT month, MIN(claims_completion_pct) c FROM {fqn('fact_actual_drivers')} GROUP BY month").toPandas()
LATEST_COMPLETE = pd.to_datetime(mat[mat.c >= MIN_CLAIMS_COMPLETION].month).max()
REPORT = pd.Timestamp(REPORT_MONTH)
lf = trend[trend.basis == "vs Latest Forecast"].copy()
lf["measure"] = np.where(lf.is_ratio, lf.variance_total * 100, lf.variance_pct * 100)   # % or points

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Forecast-error history: "is this miss normal for this line?"
# MAGIC Uses months **before** the current issue window (2025 back-test against BUD2025, plus Jan–Jun 2026), so the benchmark is not contaminated by the issue itself.
# MAGIC `z_vs_history` = (this month's miss − typical miss) ÷ typical spread. |z| ≥ 2 means unusual for this line.

# COMMAND ----------

fv = spark.table(fqn("dim_forecast_version")).toPandas()
HISTORY_END = pd.Timestamp(fv.loc[fv.forecast_version == LATEST_FORECAST, "horizon_start"].iloc[0])   # v2: no hard-coded date
base = lf[(lf.month < HISTORY_END) & lf.level.isin(["Total", "Region", "Product"])]
hist = base.groupby(["level", "member", "component_code"]).measure.agg(hist_mean="mean", hist_std="std", hist_n="count").reset_index()
hist["hist_mape"] = base.assign(a=base.measure.abs()).groupby(["level", "member", "component_code"]).a.mean().values
save_table(hist, "gold_forecast_error_history", "Typical forecast error by component and level (2025 back-test + 2026 H1)")

cur = lf[lf.month.isin([LATEST_COMPLETE, REPORT]) & lf.level.isin(["Total", "Region", "Product"])].merge(
    hist, on=["level", "member", "component_code"], how="left")
cur["z_vs_history"] = (cur.measure - cur.hist_mean) / cur.hist_std.replace(0, np.nan)
print(cur[(cur.level == "Total") & (cur.month == LATEST_COMPLETE) & (cur.z_vs_history.abs() >= 2)]
      [["component_code", "measure", "hist_mean", "hist_std", "z_vs_history"]].round(2).sort_values("z_vs_history").to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · ML anomaly score (Isolation Forest)
# MAGIC Threshold rules look at one number at a time. Isolation Forest looks at the **combination**: size of miss, month-on-month change, rolling miss and streak.
# MAGIC It is trained per run on all tiers and months (about 40,000 rows), so it needs no labels.
# MAGIC Output: `anomaly_score` from 0 to 1 (higher = more unusual) and a flag for the top 2%. On Databricks the run is logged to MLflow.

# COMMAND ----------

from sklearn.ensemble import IsolationForest

feat = lf[(~lf.is_ratio) & lf.level.isin(["Region", "Market", "Product", "Contract"]) & (lf.component_code != "MEMBERSHIP")].copy()
feat["roll3_pct"] = feat.roll3_variance / (feat.forecast_total.abs() * 3).replace(0, np.nan)
X = feat[["variance_pct", "mom_change_pct", "roll3_pct", "streak_months"]].replace([np.inf, -np.inf], np.nan).fillna(0).clip(-5, 5)
iso = IsolationForest(n_estimators=300, contamination=0.02, random_state=42).fit(X)
raw = -iso.score_samples(X)
feat["anomaly_score"] = (raw - raw.min()) / (raw.max() - raw.min())
feat["is_ml_anomaly"] = iso.predict(X) == -1
ml = feat[["month", "level", "member", "component_code", "component_name", "variance_total", "variance_pct",
           "mom_change_pct", "streak_months", "anomaly_score", "is_ml_anomaly"]]
save_table(ml, "gold_ml_anomalies", "Isolation Forest anomaly scores for component variances by tier and month")

try:  # MLflow tracking (works on Databricks; skipped if MLflow is not installed locally)
    import mlflow
    user = spark.sql("SELECT current_user() u").first().u
    mlflow.set_experiment(MLFLOW_EXPERIMENT or f"/Users/{user}/forecast_intel")   # v2: explicit experiment (needed in jobs / Git folders)
    with mlflow.start_run(run_name="fi_isolation_forest"):
        mlflow.log_params({"n_estimators": 300, "contamination": 0.02, "features": "variance_pct,mom_change_pct,roll3_pct,streak"})
        mlflow.log_metric("n_flagged", int(feat.is_ml_anomaly.sum()))
except Exception as e:
    print("MLflow logging skipped:", type(e).__name__)

top = ml[ml.month == LATEST_COMPLETE].sort_values("anomaly_score", ascending=False).head(8)
print(top[["level", "member", "component_code", "variance_pct", "anomaly_score"]].round(3).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Three-month risk outlook (statistical projection)
# MAGIC For each Total/Region line: fit a straight line to the last 6 months of % miss, project 3 months ahead, and use the residual spread to estimate the **probability that the miss exceeds materiality** in the unfavourable direction.
# MAGIC This is an early-warning signal, not a forecast replacement. It assumes the recent trend continues.

# COMMAND ----------

out = []
OUTLOOK = ["UNDERWRITING_MARGIN", "MER", "MA_MER", "PD_MER", "TOTAL_REVENUE", "TOTAL_EXPENSE", "MA_PREMIUM", "PD_PREMIUM",
           "MA_CLAIMS", "PD_CLAIMS", "MA_RAR_COMPUTED", "FFS_INPATIENT", "FFS_OUTPATIENT", "FFS_PROFESSIONAL",
           "PARTB_NET_PAID", "PD_BRAND", "PD_SPECIALTY", "CAPITATED_MSBS", "MEMBERSHIP"]
for (lvl, mem, code), g in lf[lf.level.isin(["Total", "Region"]) & (lf.month <= LATEST_COMPLETE) & lf.component_code.isin(OUTLOOK)].groupby(["level", "member", "component_code"]):
    g = g.sort_values("month").tail(6)
    if len(g) < 6 or g.measure.isna().any():
        continue
    x = np.arange(6); y = g.measure.values
    slope, intercept, r, pval, se = stats.linregress(x, y)
    resid_sd = max(np.std(y - (intercept + slope * x), ddof=2), 0.25)
    fdir = g.favorable_direction.iloc[0]; thr = g.materiality_pct.iloc[0] * 100
    for h in (1, 2, 3):
        mu = intercept + slope * (5 + h)
        # unfavourable side: above for costs (fdir=-1), below for revenue/margin (fdir=+1)
        p_breach = stats.norm.sf(thr, mu, resid_sd) if fdir < 0 else stats.norm.cdf(-thr, mu, resid_sd)
        out.append(dict(level=lvl, member=mem, component_code=code, component_name=g.component_name.iloc[0],
                        horizon_months=h, projected_month=(LATEST_COMPLETE + pd.DateOffset(months=h)).date(),
                        projected_miss=mu, slope_per_month=slope, trend_r2=r ** 2, prob_unfavorable_breach=p_breach,
                        materiality=thr, unit="points" if g.is_ratio.iloc[0] else "%"))
risk = pd.DataFrame(out)
save_table(risk, "gold_risk_outlook", "3-month projection of variance trend and probability of breaching materiality")
print(risk[(risk.horizon_months == 3) & (risk.prob_unfavorable_breach >= 0.6) & (risk.level == "Total")]
      .sort_values("prob_unfavorable_breach", ascending=False)[["component_code", "projected_miss", "slope_per_month", "prob_unfavorable_breach"]]
      .round(2).head(10).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Candidate explanations from the business-event log
# MAGIC An event is a **candidate** for an issue when it matches on:
# MAGIC * **Place**: same region, market and product, or company-wide
# MAGIC * **Line**: the event lists the component, one of its parents or one of its children
# MAGIC * **Timing**: the event happened 0–9 months before the issue month, and ideally within 1 month of when the miss *started*
# MAGIC
# MAGIC The score ranks candidates. A match is still only a **possible explanation** until someone confirms it.

# COMMAND ----------

ev = spark.table(fqn("fact_business_events")).toPandas()
ev["event_month"] = pd.to_datetime(ev.event_month)
rm = spark.table(fqn("component_rollup_map")).toPandas()
leaves_of = rm.groupby("component_code").leaf_code.apply(set).to_dict()
lv = lambda c: leaves_of.get(c, {c})
def contains(a, b):                     # does line a contain line b (or equal it)?
    return a == b or (lv(b) <= lv(a) and a in leaves_of)
def specific(codes):                    # drop listed lines that merely contain another listed line
    return {c for c in codes if not any(o != c and contains(c, o) for o in codes)}
def related(issue_code, event_codes):
    return any(contains(issue_code, e) or contains(e, issue_code) for e in specific(event_codes))

plan = spark.table(fqn("dim_plan")).toPandas()
def in_scope(e, level, member):
    if level == "Total":
        return 1.0 if pd.isna(e["tier1_region"]) and pd.isna(e["product"]) else 0.6
    if level == "Region":
        return 1.0 if e.tier1_region == member else (0.7 if pd.isna(e.tier1_region) else 0.0)
    if level == "Product":
        return 1.0 if e["product"] == member else (0.7 if pd.isna(e["product"]) else 0.0)
    return 0.5

issues = cur[(cur.month == LATEST_COMPLETE) | ((cur.month == REPORT) & (cur.favorability == "Unfavorable"))].copy()
issues = issues[(issues.is_ratio & (issues.variance_total.abs() * 100 >= issues.materiality_pct * 100)) |
                (~issues.is_ratio & (issues.variance_pct.abs() >= issues.materiality_pct) & (issues.variance_total.abs() >= 400_000))]
issues = issues[~issues.component_code.isin(["PD_CLAIMS_DETAIL", "MA_RAR_NONESRD"])]
issues = (issues.assign(_pref=(issues.month != LATEST_COMPLETE).astype(int))
          .sort_values("_pref").drop_duplicates(["level", "member", "component_code"]).drop(columns="_pref"))
# when did the miss start? first month of the current streak
lf_sorted = lf.sort_values("month")
def start_month(r):
    s = int(abs(r.streak_months)) if pd.notna(r.streak_months) else 0
    return r.month - pd.DateOffset(months=max(s - 1, 0))
issues["miss_started"] = issues.apply(start_month, axis=1)

matches = []
for _, i in issues.iterrows():
    for _, e in ev.iterrows():
        comps = set(str(e.related_components).split(",")) - {"", "None"}
        if not comps or not related(i.component_code, comps):
            continue
        sc = in_scope(e, i.level, i.member)
        lag = (i.month.year - e.event_month.year) * 12 + i.month.month - e.event_month.month
        if sc == 0 or lag < 0 or lag > 9:
            continue
        start_gap = abs((i.miss_started.year - e.event_month.year) * 12 + i.miss_started.month - e.event_month.month)
        timing = 1.0 if start_gap <= 1 else (0.6 if start_gap <= 3 else 0.3)
        matches.append(dict(month=i.month.date(), level=i.level, member=i.member, component_code=i.component_code,
                            event_id=e.event_id, event_month=e.event_month.date(), event_type=e.event_type,
                            event_description=e.description, event_source=e.source,
                            scope_score=sc, timing_score=timing, match_score=round(sc * timing, 2),
                            evidence_type="Possible explanation (event log)"))
em = pd.DataFrame(matches)
save_table(em, "gold_event_matches", "Business events matched to issues by place, line and timing")
print(em[(em.level == "Total")].sort_values("match_score", ascending=False)
      .drop_duplicates(["component_code", "event_id"])[["month", "component_code", "event_id", "match_score", "event_description"]].head(10).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Issue priority
# MAGIC ```
# MAGIC priority_score = impact_$ (run-rate to year end + YTD, in $M)
# MAGIC                × persistence (1 + 0.15 × streak months, max 2)
# MAGIC                × unusualness (1 + 0.25 × |z vs history|, max 2)
# MAGIC                × confidence  (0.5 if claims are preliminary and the variance is favourable, else 1)
# MAGIC ```
# MAGIC Issues are ranked in two lists: **drivers** (line items such as Part B Net Paid) and **headlines** (subtotals and KPIs such as Central Underwriting Margin), so a subtotal never pushes its own cause off the list.
# MAGIC Only unfavourable issues compete for P1–P3. Favourable ones are ranked separately as "what is working".
# MAGIC **P1** = top 3 or score ≥ 20 · **P2** ≥ 8 · **P3** ≥ 3 · **P4** the rest.

# COMMAND ----------

pr = issues.copy()
months_left = 12 - LATEST_COMPLETE.month
dollar = np.where(pr.is_ratio, np.nan, pr.roll3_variance / 3 * months_left + pr.ytd_variance)
pr["impact_usd"] = dollar
# ratios borrow the $ impact of their numerator line at the same level
num = {"MER": "TOTAL_EXPENSE", "MA_MER": "MA_CLAIMS", "PD_MER": "PD_CLAIMS"}
lookup = pr.set_index(["month", "level", "member", "component_code"]).impact_usd
pr.loc[pr.is_ratio, "impact_usd"] = [lookup.get((r.month, r.level, r.member, num[r.component_code]), np.nan) for r in pr[pr.is_ratio].itertuples()]
pr["persistence_w"] = np.minimum(1 + 0.15 * pr.streak_months.abs().fillna(0), 2.0)
pr["unusual_w"] = np.minimum(1 + 0.25 * pr.z_vs_history.abs().fillna(0), 2.0)
pr["confidence_w"] = np.where(pr.is_preliminary & (pr.favorability == "Favorable"), 0.5, 1.0)
pr["priority_score"] = (pr.impact_usd.abs() / 1e6) * pr.persistence_w * pr.unusual_w * pr.confidence_w
best = em.groupby(["month", "level", "member", "component_code"]).match_score.max().rename("best_event_match") if len(em) else None
if best is not None:
    pr = pr.merge(best.reset_index().assign(month=lambda d: pd.to_datetime(d.month)), on=["month", "level", "member", "component_code"], how="left")
calc = set(comp.loc[comp.is_calculated, "component_code"])
pr["issue_role"] = np.where(pr.component_code.isin(calc), "Headline (subtotal or KPI)", "Driver (line item)")
parts = []
for role, g in pr.groupby("issue_role"):
    unf = g[g.favorability == "Unfavorable"].sort_values("priority_score", ascending=False).copy()
    unf["rank"] = range(1, len(unf) + 1)
    unf["priority"] = np.select([(unf["rank"] <= 3) | (unf.priority_score >= 20), unf.priority_score >= 8,
                                 unf.priority_score >= 3], ["P1", "P2", "P3"], "P4")
    fav = g[g.favorability == "Favorable"].sort_values("priority_score", ascending=False).copy()
    fav["rank"] = range(1, len(fav) + 1); fav["priority"] = "Working"
    parts += [unf, fav]
pri = pd.concat(parts, ignore_index=True)
pri["issue_id"] = pri.month.dt.strftime("%Y-%m") + "|" + pri.level + "|" + pri.member + "|" + pri.component_code
cols = ["issue_id", "month", "level", "member", "component_code", "component_name", "issue_role", "favorability", "priority", "rank",
        "priority_score", "impact_usd", "variance_total", "variance_pct", "ytd_variance", "streak_months", "z_vs_history",
        "is_preliminary", "claims_completion_pct", "best_event_match", "is_ratio"]
save_table(pri[cols], "gold_issue_priority", "Ranked issues: $ impact x persistence x unusualness x confidence")
print(pri[pri.priority.isin(["P1", "P2"]) & (pri.issue_role.str.startswith("Driver"))][["priority", "level", "member", "component_code", "impact_usd", "streak_months", "z_vs_history", "priority_score"]]
      .assign(impact_usd=lambda d: (d.impact_usd / 1e6).round(1)).round(2).head(15).to_string(index=False))
