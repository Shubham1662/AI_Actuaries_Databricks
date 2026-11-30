# Databricks notebook source
# MAGIC %md
# MAGIC # 20 · Phase 2 — Driver analysis (why did it move?)
# MAGIC
# MAGIC Phase 1 said **what** moved. This notebook breaks each material variance into **exact, additive parts**, so "why" is answered with arithmetic before any LLM is involved.
# MAGIC
# MAGIC | Table | Question it answers | Method |
# MAGIC |---|---|---|
# MAGIC | `gold_margin_bridge` | Which P&L lines moved underwriting margin? | Sum of component variances (revenue +, expense −) |
# MAGIC | `gold_volume_mix_rate` | Was it more members, a different plan mix, or higher cost per member? | Volume / mix / rate split across the 24 plans |
# MAGIC | `gold_revenue_drivers` | Did MA revenue move because of members, county rates or risk scores? | Sequential driver substitution |
# MAGIC | `gold_inpatient_drivers` | Did inpatient cost move because of more admissions or costlier ones? | Utilisation vs unit-cost split |
# MAGIC | `gold_variance_contributors` | Where in the 4 tiers is it concentrated? | Share of the Total variance by region, market, contract, plan, product |
# MAGIC | `gold_metric_correlations` | Which variances move together? | Pearson correlation across regions and months (association only) |
# MAGIC
# MAGIC Each split is **exact**: the parts add back to the variance shown in Power BI. That makes them *data-supported findings*.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import pandas as pd, numpy as np

comp = spark.table(fqn("dim_component")).toPandas()
NAME = dict(zip(comp.component_code, comp.component_name))
var = spark.table(fqn("gold_forecast_variance")).toPandas()
var["month"] = pd.to_datetime(var.month)
mat = spark.sql(f"SELECT month, MIN(claims_completion_pct) c FROM {fqn('fact_actual_drivers')} GROUP BY month").toPandas()
LATEST_COMPLETE = pd.to_datetime(mat[mat.c >= MIN_CLAIMS_COMPLETION].month).max()
YEAR_START = LATEST_COMPLETE.replace(month=1)

# Periods analysed: the latest complete month, and year to date through it
PERIODS = {"Month": (LATEST_COMPLETE, LATEST_COMPLETE), "YTD": (YEAR_START, LATEST_COMPLETE)}
def in_period(df, p):
    a, b = PERIODS[p]
    return df[(df.month >= a) & (df.month <= b)]
print("Latest complete month:", LATEST_COMPLETE.date())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Underwriting-margin bridge
# MAGIC Margin variance = Σ revenue-line variances − Σ expense-line variances. The steps are the level-1 rows under Total Revenue and Total Expense in the dashboard, so the bridge reads like the matrix.
# MAGIC In Power BI, draw it as a waterfall: forecast margin → each step → actual margin.

# COMMAND ----------

lvl1 = comp[(comp.level == 1) & comp.parent_code.isin(["TOTAL_REVENUE", "TOTAL_EXPENSE"])]
rows = []
for basis in ["vs Latest Forecast", "vs Budget"]:
    for p in PERIODS:
        d = in_period(var[(var.basis == basis) & var.level.isin(["Total", "Region", "Product"])], p)
        g = d.groupby(["level", "member", "component_code"])[["actual_total", "forecast_total", "variance_total"]].sum().reset_index()
        for (lvl, mem), grp in g.groupby(["level", "member"]):
            um = grp[grp.component_code == "UNDERWRITING_MARGIN"]
            if um.empty:
                continue
            rows.append(dict(basis=basis, period=p, level=lvl, member=mem, step_order=0, step_code="FORECAST_MARGIN",
                             step_name="Forecast margin", margin_impact=float(um.forecast_total.iloc[0])))
            for _, c in lvl1.sort_values("sort_order").iterrows():
                x = grp[grp.component_code == c.component_code]
                if x.empty:
                    continue
                sign = 1 if c.parent_code == "TOTAL_REVENUE" else -1
                rows.append(dict(basis=basis, period=p, level=lvl, member=mem, step_order=int(c.sort_order),
                                 step_code=c.component_code, step_name=c.component_name,
                                 margin_impact=float(sign * x.variance_total.iloc[0])))
            rows.append(dict(basis=basis, period=p, level=lvl, member=mem, step_order=999, step_code="ACTUAL_MARGIN",
                             step_name="Actual margin", margin_impact=float(um.actual_total.iloc[0])))
bridge = pd.DataFrame(rows)

# Check: the steps must add back exactly
chk = bridge[~bridge.step_code.isin(["FORECAST_MARGIN", "ACTUAL_MARGIN"])].groupby(["basis", "period", "level", "member"]).margin_impact.sum()
ends = bridge.pivot_table(index=["basis", "period", "level", "member"], columns="step_code", values="margin_impact")
assert np.allclose(chk, (ends.ACTUAL_MARGIN - ends.FORECAST_MARGIN).loc[chk.index], atol=1.0), "bridge does not reconcile"
save_table(bridge, "gold_margin_bridge", "Underwriting margin bridge (waterfall) by basis, period and level")

show = bridge[(bridge.basis == "vs Latest Forecast") & (bridge.period == "Month") & (bridge.level == "Total")].copy()
show["impact_$M"] = (show.margin_impact / 1e6).round(2)
print(show[show.margin_impact.abs() > 2e5][["step_name", "impact_$M"]].to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Volume / mix / rate
# MAGIC For a component at any level, the variance splits exactly into:
# MAGIC * **Volume**: more or fewer member months, priced at the forecast PMPM
# MAGIC * **Mix**: members landing in different plans than forecast (for example more D-SNP, which has higher revenue *and* cost PMPM)
# MAGIC * **Rate**: each plan's own PMPM differs from forecast. This is the "true" performance change.
# MAGIC
# MAGIC Mix matters for this client because the dashboard can be viewed as PMPM *or* Total. A PMPM can move only because of mix, even when every plan is on target.

# COMMAND ----------

plan_level = spark.sql(f"""
SELECT v.month, v.basis, v.forecast_version, v.member AS plan, v.component_code,
       v.actual_total, v.forecast_total, v.actual_mm, v.forecast_mm, p.tier1_region, p.product
FROM {fqn('gold_forecast_variance')} v JOIN {fqn('dim_plan')} p ON v.member = p.tier4_plan
WHERE v.level = 'Plan' AND NOT v.is_ratio AND v.component_code <> 'MEMBERSHIP'
""").toPandas()
plan_level["month"] = pd.to_datetime(plan_level.month)

def vmr(df):
    """Exact volume / mix / rate split over the plans in df (one component, one period)."""
    A_mm_p = df.groupby("plan").actual_mm.sum(); F_mm_p = df.groupby("plan").forecast_mm.sum()
    A_p = df.groupby("plan").actual_total.sum() / A_mm_p; F_p = df.groupby("plan").forecast_total.sum() / F_mm_p
    A_mm, F_mm = A_mm_p.sum(), F_mm_p.sum()
    F_bar = (F_p * F_mm_p).sum() / F_mm
    volume = (A_mm - F_mm) * F_bar
    mix = A_mm * ((A_mm_p / A_mm - F_mm_p / F_mm) * F_p).sum()
    rate = (A_mm_p * (A_p - F_p)).sum()
    return pd.Series(dict(variance=(A_p * A_mm_p).sum() - (F_p * F_mm_p).sum(), volume_effect=volume, mix_effect=mix, rate_effect=rate))

KEY = ["MA_PREMIUM", "PD_PREMIUM", "TOTAL_REVENUE", "MA_CLAIMS", "PD_CLAIMS", "TOTAL_EXPENSE", "UNDERWRITING_MARGIN",
       "FFS_INPATIENT", "PARTB_NET_PAID", "PD_SPECIALTY", "PD_BRAND", "MA_RAR_COMPUTED"]
out = []
for basis in ["vs Latest Forecast", "vs Budget"]:
    for p in PERIODS:
        d = in_period(plan_level[(plan_level.basis == basis) & plan_level.component_code.isin(KEY)], p)
        for (code), grp in d.groupby("component_code"):
            out.append(dict(basis=basis, period=p, level="Total", member="Summit Medicare", component_code=code, **vmr(grp)))
            for r, g2 in grp.groupby("tier1_region"):
                out.append(dict(basis=basis, period=p, level="Region", member=r, component_code=code, **vmr(g2)))
vmr_df = pd.DataFrame(out)
assert np.allclose(vmr_df.variance, vmr_df.volume_effect + vmr_df.mix_effect + vmr_df.rate_effect, atol=1.0)
vmr_df["component_name"] = vmr_df.component_code.map(NAME)
save_table(vmr_df, "gold_volume_mix_rate", "Exact volume / mix / rate split of component variances")
print((vmr_df[(vmr_df.basis == "vs Budget") & (vmr_df.period == "YTD") & (vmr_df.level == "Total")]
       .set_index("component_code")[["variance", "volume_effect", "mix_effect", "rate_effect"]] / 1e6).round(1))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · MA revenue drivers: members × county rate × risk score
# MAGIC `MA Risk Adjusted Revenue (Computed) ≈ member months × county rate × risk score`. Substituting one driver at a time gives:
# MAGIC * **Membership effect**: Δ member months at forecast rate and score
# MAGIC * **County-rate effect**: Δ average county rate (which moves with geographic mix)
# MAGIC * **Risk-score effect**: Δ average risk score (coding, sweeps, new-member mix). This is the effect a mid-year sweep shows up in.

# COMMAND ----------

drv = spark.sql(f"""
WITH a AS (SELECT d.month, p.tier1_region, SUM(member_months) mm, SUM(member_months*county_rate) cr_x, SUM(member_months*county_rate*risk_score) crs_x
           FROM {fqn('fact_actual_drivers')} d JOIN {fqn('dim_plan')} p USING (plan_id) GROUP BY ALL),
     f AS (SELECT d.forecast_version, d.month, p.tier1_region, SUM(member_months) mm, SUM(member_months*county_rate) cr_x, SUM(member_months*county_rate*risk_score) crs_x
           FROM {fqn('fact_forecast_drivers')} d JOIN {fqn('dim_plan')} p USING (plan_id) GROUP BY ALL)
SELECT a.month, f.forecast_version, a.tier1_region,
       a.mm AS a_mm, a.cr_x / a.mm AS a_county, a.crs_x / a.cr_x AS a_risk,
       f.mm AS f_mm, f.cr_x / f.mm AS f_county, f.crs_x / f.cr_x AS f_risk
FROM a JOIN f ON a.month = f.month AND a.tier1_region = f.tier1_region
""").toPandas()
drv["month"] = pd.to_datetime(drv.month)
cmp_map = var[["month", "basis", "forecast_version"]].drop_duplicates()
drv = drv.merge(cmp_map, on=["month", "forecast_version"])
K = 0.998
drv["membership_effect"] = (drv.a_mm - drv.f_mm) * drv.f_county * drv.f_risk * K
drv["county_rate_effect"] = drv.a_mm * (drv.a_county - drv.f_county) * drv.f_risk * K
drv["risk_score_effect"] = drv.a_mm * drv.a_county * (drv.a_risk - drv.f_risk) * K
drv["risk_score_var_pct"] = drv.a_risk / drv.f_risk - 1
save_table(drv, "gold_revenue_drivers", "MA revenue split into membership, county-rate and risk-score effects, by region and month")
print(drv[(drv.month == LATEST_COMPLETE) & (drv.basis == "vs Latest Forecast")]
      [["tier1_region", "a_risk", "f_risk", "risk_score_var_pct", "risk_score_effect"]].round(4).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Inpatient: more admissions, or costlier admissions?
# MAGIC * **Volume**: Δ members at forecast inpatient PMPM
# MAGIC * **Utilisation**: Δ admits per 1,000 at forecast cost per admit
# MAGIC * **Unit cost**: Δ cost per admit on actual admits. A provider-contract change shows up here.

# COMMAND ----------

ip = spark.sql(f"""
WITH a AS (SELECT d.month, p.tier1_region, SUM(d.member_months) mm, SUM(d.inpatient_admits) adm, SUM(c.amount) cost
           FROM {fqn('fact_actual_drivers')} d JOIN {fqn('dim_plan')} p USING (plan_id)
           JOIN {fqn('fact_actual_components')} c ON c.plan_id = d.plan_id AND c.month = d.month AND c.component_code = 'FFS_INPATIENT'
           GROUP BY ALL),
     f AS (SELECT d.forecast_version, d.month, p.tier1_region, SUM(d.member_months) mm, SUM(d.inpatient_admits) adm, SUM(c.amount) cost
           FROM {fqn('fact_forecast_drivers')} d JOIN {fqn('dim_plan')} p USING (plan_id)
           JOIN {fqn('fact_forecast_components')} c ON c.plan_id = d.plan_id AND c.month = d.month
            AND c.forecast_version = d.forecast_version AND c.component_code = 'FFS_INPATIENT'
           GROUP BY ALL)
SELECT a.month, f.forecast_version, a.tier1_region,
       a.adm * 12000 / a.mm AS a_admits_per_1000, f.adm * 12000 / f.mm AS f_admits_per_1000,
       a.cost / a.adm AS a_cost_per_admit, f.cost / f.adm AS f_cost_per_admit,
       (a.mm - f.mm) * f.cost / f.mm AS volume_effect,
       (a.adm - f.adm / f.mm * a.mm) * f.cost / f.adm AS utilization_effect,
       a.adm * (a.cost / a.adm - f.cost / f.adm) AS unit_cost_effect
FROM a JOIN f ON a.month = f.month AND a.tier1_region = f.tier1_region
""").toPandas()
ip["month"] = pd.to_datetime(ip.month)
ip = ip.merge(cmp_map, on=["month", "forecast_version"])
ip["unit_cost_var_pct"] = ip.a_cost_per_admit / ip.f_cost_per_admit - 1
ip["utilization_var_pct"] = ip.a_admits_per_1000 / ip.f_admits_per_1000 - 1
save_table(ip, "gold_inpatient_drivers", "Inpatient variance split into volume, utilisation and unit cost by region and month")
print(ip[(ip.month == LATEST_COMPLETE) & (ip.basis == "vs Latest Forecast")]
      [["tier1_region", "utilization_var_pct", "unit_cost_var_pct", "unit_cost_effect"]].round(3).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Where is it concentrated? (4-tier contributors)
# MAGIC For each Total-level component, each member's share of the Total variance at every tier.
# MAGIC A **concentration** score near 1 means one place explains it (for example a contract issue). Near 0 means it is broad-based (for example a drug trend).

# COMMAND ----------

contrib = []
for p in PERIODS:
    d = in_period(var[(var.basis == "vs Latest Forecast") & (~var.is_ratio)], p)
    g = d.groupby(["level", "member", "component_code"]).variance_total.sum().reset_index()
    tot = g[g.level == "Total"].set_index("component_code").variance_total
    for lvl in ["Region", "Market", "Contract", "Plan", "Product"]:
        x = g[g.level == lvl].copy()
        x["total_variance"] = x.component_code.map(tot)
        x["share_of_total"] = x.variance_total / x.total_variance.replace(0, np.nan)
        x["rank_in_level"] = x.groupby("component_code").variance_total.transform(lambda s: s.abs().rank(ascending=False))
        hhi = x.groupby("component_code").variance_total.apply(lambda s: ((s.abs() / s.abs().sum()) ** 2).sum() if s.abs().sum() else np.nan)
        n = x.groupby("component_code").size()
        x["concentration"] = x.component_code.map((hhi - 1 / n) / (1 - 1 / n))   # 0 = even spread, 1 = one member
        x["period"] = p
        contrib.append(x)
contrib = pd.concat(contrib, ignore_index=True)
save_table(contrib, "gold_variance_contributors", "Share of each Total-level variance by tier member")
c = contrib[(contrib.period == "Month") & (contrib.level == "Region") & contrib.component_code.isin(
    ["UNDERWRITING_MARGIN", "PARTB_NET_PAID", "MA_RAR_COMPUTED", "FFS_INPATIENT", "PD_SPECIALTY"])]
print(c.pivot_table(index="component_code", columns="member", values="share_of_total").round(2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6 · Which variances move together? (statistical association)
# MAGIC Correlation of monthly variances across the 4 regions × 2026 months (36 observations).
# MAGIC Strong correlation is **not** causation. It is used to (a) find offsets, such as Part D risk share partly absorbing Part D claim overruns, and (b) avoid double-counting the same issue in two alerts.

# COMMAND ----------

PAIRS = ["PD_CLAIMS", "PD_RISK_SHARE", "PD_SPECIALTY", "PD_BRAND", "PARTB_NET_PAID", "PARTB_PHARM_REBATES",
         "FFS_INPATIENT", "MA_RAR_COMPUTED", "MEMBERSHIP", "MA_CLAIMS", "UNDERWRITING_MARGIN", "REVENUE_ADJ"]
d = var[(var.basis == "vs Latest Forecast") & (var.level == "Region") & (var.month.dt.year == LATEST_COMPLETE.year)
        & (var.month <= LATEST_COMPLETE) & var.component_code.isin(PAIRS)]
wide = d.pivot_table(index=["month", "member"], columns="component_code", values="variance_total")
corr = wide.corr()
corr.index.name, corr.columns.name = "component_a", "component_b"
pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().rename("pearson_r").reset_index()
# Flag pairs where one line contains the other (e.g. PD Brand inside PD Claims): their correlation is arithmetic, not insight
rm = spark.table(fqn("component_rollup_map")).toPandas()
leaves_of = rm.groupby("component_code").leaf_code.apply(set).to_dict()
lv = lambda c: leaves_of.get(c, {c})
pairs["relationship"] = np.where([bool(lv(a) & lv(b)) for a, b in zip(pairs.component_a, pairs.component_b)],
                                 "Structural (one line contains the other)", "Cross-component")
pairs["n_obs"] = len(wide)
pairs["strength"] = pd.cut(pairs.pearson_r.abs(), [0, 0.3, 0.6, 0.8, 1.0], labels=["weak", "moderate", "strong", "very strong"])
pairs["interpretation"] = "Statistical association only; confirm the mechanism before treating it as a cause"
pairs["strength"] = pairs.strength.astype(str)
save_table(pairs, "gold_metric_correlations", "Pairwise correlation of regional monthly variances")
cross = pairs[pairs.relationship == "Cross-component"]
print(cross.reindex(cross.pearson_r.abs().sort_values(ascending=False).index).head(8)[["component_a", "component_b", "pearson_r", "strength"]].round(2).to_string(index=False))
