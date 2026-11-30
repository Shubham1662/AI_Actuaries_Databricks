# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Generate synthetic Medicare Advantage + Part D forecast data
# MAGIC
# MAGIC Builds a **fully synthetic** dataset that mirrors the client's Power BI "Forecast Summary":
# MAGIC a component P&L (Membership → Total Revenue → Total Expense → Underwriting Margin → MER) by coverage month,
# MAGIC shown as PMPM or Total, at a 4-tier forecast granularity.
# MAGIC
# MAGIC * Fictional insurer **Summit Health Plan – Medicare**: 24 plans across 4 regions, 8 markets, 8 contracts
# MAGIC * Monthly actuals Jan 2023 – Oct 2026 (Oct 2026 = latest closed coverage month)
# MAGIC * Forecast versions: BUD2025 (back-testing), BUD2026 (budget/bid), RF2026Q3 (reforecast on actuals through Jun 2026)
# MAGIC * A business-event log and a memo library used later for explanations (Phase 2) and RAG (Phase 3)
# MAGIC
# MAGIC Seven 2026 **stories** are built in. The analysis notebooks never read this list; they must find the stories from the data.
# MAGIC
# MAGIC | # | Story | Where | Starts | Type |
# MAGIC |---|---|---|---|---|
# MAGIC | S1 | D-SNP enrollment grows faster than planned (monthly dual-eligible SEP) | South D-SNP plans | Jan 2026 | Favourable volume, mix shift |
# MAGIC | S2 | Mid-year risk-score sweep: Central down 2.5%, East up 1.0%, with a one-time retro catch-up | Central, East | Jul 2026 | Revenue: run-rate + one-off |
# MAGIC | S3 | Hospital contract renewal raises inpatient unit cost 10% | Central | Jul 2026 | Unfavourable unit cost |
# MAGIC | S4 | New Part B infusion / oncology drugs drive Part B pharmacy up sharply | All | Aug 2026 | Unfavourable, emerging |
# MAGIC | S5 | GLP-1 and specialty uptake raises Part D claims; Part D risk share partly offsets | All | Mar 2026 | Unfavourable, partly offset |
# MAGIC | S6 | Capitation rates fixed; capitated MSB savings from vendor change | All HMO | Apr 2026 | Favourable |
# MAGIC | S7 | Latest coverage months not fully paid (claims run-out) | All | Sep–Oct 2026 | Data maturity, not a business change (Oct ≈ 92%, Sep ≈ 98.5% complete) |

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)

# ---------- Tier structure: Region (T1) > Market (T2) > Contract (T3) > Plan (T4) ----------
MARKETS = {   # market: (region, contract, county rate 2026 PMPM, base members, admit-cost factor)
    "NY": ("East",    "H1001", 1092.0, 1.15, 1.18),
    "PA": ("East",    "H1002",  931.0, 0.95, 1.00),
    "OH": ("Central", "H2001",  889.0, 0.90, 0.93),
    "MI": ("Central", "H2002",  951.0, 1.00, 0.98),
    "FL": ("South",   "H3001", 1061.0, 1.30, 1.02),
    "TX": ("South",   "H3002",  968.0, 1.10, 0.95),
    "AZ": ("West",    "H4001",  905.0, 0.80, 0.97),
    "CA": ("West",    "H4002", 1012.0, 1.20, 1.12),
}
PRODUCTS = {  # product: (member scale, risk score 2026, MA rebate % of rev, MA member premium, capitation PMPM, admits/1000 factor)
    "HMO":  (1.00, 1.08, 0.150,  0.0, 210.0, 0.95),
    "PPO":  (0.70, 1.02, 0.095, 12.0,   0.0, 1.00),
    "DSNP": (0.35, 1.52, 0.160,  0.0, 140.0, 1.35),
}
BASE_MEMBERS = 26_000

plans = []
for mk, (reg, contract, *_r) in MARKETS.items():
    for i, pr in enumerate(PRODUCTS):
        plans.append(dict(plan_id=f"{contract}-{i+1:03d}", tier1_region=reg, tier2_market=mk,
                          tier3_contract=contract, tier4_plan=f"{mk} {pr}", product=pr))
dim_plan = pd.DataFrame(plans)

ACTUAL_END = pd.Timestamp("2026-10-01")
def mi(ts): return (ts.year - 2023) * 12 + ts.month - 1

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Component hierarchy (mirrors the Power BI matrix rows)
# MAGIC `is_calculated = True` rows are subtotals or KPIs computed from their children in the gold layer and are never stored.
# MAGIC `favorable_direction`: +1 means higher than forecast is good for margin, -1 means lower is good.

# COMMAND ----------

C = [  # code, display name, parent, level, sort, statement, favorable_direction, is_calculated, materiality_pct
 ("MEMBERSHIP",            "Membership",                                None,           0,  10, "Volume",  1, False, 0.010),
 ("UNDERWRITING_MARGIN",   "Underwriting Margin",                       None,           0,  20, "KPI",     1, True,  0.100),
 ("MA_PREMIUM",            "MA Premium",                                None,           0,  30, "KPI",     1, True,  0.010),
 ("PD_PREMIUM",            "PD Premium",                                None,           0,  40, "KPI",     1, True,  0.030),
 ("MA_CLAIMS",             "MA Claims",                                 None,           0,  50, "KPI",    -1, True,  0.020),
 ("PD_CLAIMS",             "PD Claims",                                 None,           0,  60, "KPI",    -1, True,  0.040),
 ("MER",                   "MER",                                       None,           0,  70, "KPI",    -1, True,  0.010),
 ("MA_MER",                "MA MER",                                    "MER",          1,  71, "KPI",    -1, True,  0.010),
 ("PD_MER",                "PD MER",                                    "MER",          1,  72, "KPI",    -1, True,  0.020),
 ("TOTAL_REVENUE",         "Total Revenue",                             None,           0, 100, "Revenue", 1, True,  0.010),
 ("MA_RISK_ADJ_REV",       "MA Risk Adjusted Revenue",                  "TOTAL_REVENUE",1, 110, "Revenue", 1, True,  0.010),
 ("MA_RAR_NONESRD",        "MA Risk Adjusted Revenue non-ESRD",         "MA_RISK_ADJ_REV",2,111,"Revenue", 1, True,  0.010),
 ("MA_RAR_COMPUTED",       "Computed",                                  "MA_RAR_NONESRD",3,112, "Revenue", 1, False, 0.010),
 ("PVR_SCALAR_IMPACT",     "Impact of PVR Scalar",                      "MA_RAR_NONESRD",3,113, "Revenue", 1, False, 0.200),
 ("MA_RAR_NONESRD_ADJ",    "MA Risk Adj Revenue Non-ESRD Adjustments",  "MA_RAR_NONESRD",3,114, "Revenue", 1, False, 0.200),
 ("MA_RAR_ESRD",           "MA Risk Adjusted Revenue ESRD",             "MA_RISK_ADJ_REV",2,115,"Revenue", 1, False, 0.030),
 ("MA_REBATES",            "MA Rebates",                                "TOTAL_REVENUE",1, 120, "Revenue", 1, False, 0.020),
 ("MSP",                   "Medicare Secondary Payer",                  "TOTAL_REVENUE",1, 130, "Revenue", 1, False, 0.100),
 ("SEQUESTRATION",         "Sequestration",                             "TOTAL_REVENUE",1, 140, "Revenue", 1, True,  0.020),
 ("MA_SEQUESTRATION",      "MA Sequestration",                          "SEQUESTRATION",2, 141, "Revenue", 1, False, 0.020),
 ("PD_SEQUESTRATION",      "Part D Sequestration",                      "SEQUESTRATION",2, 142, "Revenue", 1, False, 0.020),
 ("MA_MEMBER_PREMIUM",     "MA Member Premium",                         "TOTAL_REVENUE",1, 150, "Revenue", 1, False, 0.050),
 ("PD_MEMBER_PREMIUM",     "Part D Member Premium",                     "TOTAL_REVENUE",1, 160, "Revenue", 1, False, 0.050),
 ("PD_DIRECT_SUBSIDY",     "Part D Direct Subsidy",                     "TOTAL_REVENUE",1, 170, "Revenue", 1, False, 0.020),
 ("PD_REBATES",            "Part D Rebates (AB Rebates for Part D)",    "TOTAL_REVENUE",1, 180, "Revenue", 1, False, 0.030),
 ("PD_RISK_SHARE",         "Part D Risk Share",                         "TOTAL_REVENUE",1, 190, "Revenue", 1, False, 0.250),
 ("PVR_REVENUE_ADJ",       "PVR Revenue Adjustments",                   "TOTAL_REVENUE",1, 200, "Revenue", 1, False, 0.250),
 ("REVENUE_ADJ",           "Revenue Adjustments",                       "TOTAL_REVENUE",1, 210, "Revenue", 1, False, 0.250),
 ("TOTAL_EXPENSE",         "Total Expense",                             None,           0, 300, "Expense",-1, True,  0.010),
 ("FFS_CLAIMS",            "FFS Claims",                                "TOTAL_EXPENSE",1, 310, "Expense",-1, True,  0.020),
 ("FFS_INPATIENT",         "FFS Inpatient",                             "FFS_CLAIMS",   2, 311, "Expense",-1, False, 0.030),
 ("FFS_OUTPATIENT",        "FFS Outpatient",                            "FFS_CLAIMS",   2, 312, "Expense",-1, False, 0.030),
 ("FFS_PROFESSIONAL",      "FFS Professional",                          "FFS_CLAIMS",   2, 313, "Expense",-1, False, 0.030),
 ("FFS_CLAIMS_ADJ",        "FFS Claims Adjustments",                    "TOTAL_EXPENSE",1, 320, "Expense",-1, False, 0.300),
 ("PARTB_RX_MED_REBATES",  "Part B Rx Medical Rebates (CAS)",           "TOTAL_EXPENSE",1, 330, "Expense",-1, False, 0.100),
 ("PARTB_PHARMACY",        "Part B Pharmacy",                           "TOTAL_EXPENSE",1, 340, "Expense",-1, True,  0.050),
 ("PARTB_NET_PAID",        "Net Paid",                                  "PARTB_PHARMACY",2,341, "Expense",-1, False, 0.050),
 ("PARTB_PHARM_REBATES",   "Pharmacy Rebates (ARGUS)",                  "PARTB_PHARMACY",2,342, "Expense",-1, False, 0.100),
 ("PARTB_QUALITY_NETWORK", "Quality Network",                           "PARTB_PHARMACY",2,343, "Expense",-1, False, 0.200),
 ("PARTB_GER",             "Generic Effective Rate",                    "PARTB_PHARMACY",2,344, "Expense",-1, False, 0.200),
 ("PARTB_PHARM_ADJ",       "Part B Pharmacy Adjustments",               "PARTB_PHARMACY",2,345, "Expense",-1, False, 0.300),
 ("MSBS",                  "MSBs",                                      "TOTAL_EXPENSE",1, 350, "Expense",-1, True,  0.050),
 ("CAPITATED_MSBS",        "Capitated MSBs",                            "MSBS",         2, 351, "Expense",-1, False, 0.050),
 ("FFS_MSBS",              "FFS MSBs",                                  "MSBS",         2, 352, "Expense",-1, False, 0.100),
 ("PROVIDER_CAPITATION",   "Provider Capitation",                       "TOTAL_EXPENSE",1, 360, "Expense",-1, False, 0.020),
 ("VBC_INCENTIVES",        "Value-Based Incentives",                    "TOTAL_EXPENSE",1, 370, "Expense",-1, False, 0.100),
 ("PD_CLAIMS_DETAIL",      "Part D Claims",                             "TOTAL_EXPENSE",1, 380, "Expense",-1, True,  0.040),
 ("PD_GENERIC",            "Part D Generic",                            "PD_CLAIMS_DETAIL",2,381,"Expense",-1, False, 0.050),
 ("PD_BRAND",              "Part D Brand",                              "PD_CLAIMS_DETAIL",2,382,"Expense",-1, False, 0.050),
 ("PD_SPECIALTY",          "Part D Specialty",                          "PD_CLAIMS_DETAIL",2,383,"Expense",-1, False, 0.050),
]
dim_component = pd.DataFrame(C, columns=["component_code", "component_name", "parent_code", "level", "sort_order",
                                         "statement", "favorable_direction", "is_calculated", "materiality_pct"])
dim_component["materiality_abs_usd"] = 250_000.0     # a monthly $ variance below this is never "material"
dim_component["benefit"] = np.where(dim_component.component_code.str.startswith(("PD_", "PART_D")) |
                                    dim_component.component_code.isin(["PD_PREMIUM", "PD_CLAIMS", "PD_MER", "PD_CLAIMS_DETAIL"]),
                                    "Part D", "MA (Part C)")
dim_component.loc[dim_component.component_code.isin(["MEMBERSHIP", "UNDERWRITING_MARGIN", "MER", "TOTAL_REVENUE", "TOTAL_EXPENSE"]), "benefit"] = "Total"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Expected world vs actual world
# MAGIC `expected()` is what a careful actuary would project: trend, seasonality, known rate notices.
# MAGIC `stories()` returns the 2026 shocks. `cutoff` limits what a forecaster could have known when a version was built.

# COMMAND ----------

def members_path(mk, pr, m):
    base = BASE_MEMBERS * MARKETS[mk][3] * PRODUCTS[pr][0]
    yrs = m.year - 2023
    growth = {"HMO": 1.05, "PPO": 1.03, "DSNP": 1.07}[pr]           # annual enrollment-period step each January
    attrition = 0.998 if pr != "DSNP" else 1.004                       # DSNP keeps enrolling monthly
    return base * growth ** yrs * attrition ** (m.month - 1)

def pd_seasonality(m):            # Part D plan liability rises through the year (deductible, then coverage phases)
    return 0.86 + 0.025 * (m.month - 1)

def ffs_seasonality(m):
    return {1: 1.03, 2: 1.01, 3: 1.02, 4: 0.99, 5: 0.99, 6: 0.97, 7: 0.97, 8: 0.98, 9: 0.99, 10: 1.01, 11: 1.00, 12: 1.04}[m.month]

def stories(mk, pr, m, cutoff=None):
    reg = MARKETS[mk][0]
    e = dict(members=1.0, risk=1.0, retro=0.0, inpat_cost=1.0, partb=1.0, pd_brand=1.0, pd_spec=1.0, cap_msb=1.0)
    t = (m.year - 2026) * 12 + m.month          # 1 = Jan 2026
    knows = lambda start: cutoff is None or pd.Timestamp(start) <= cutoff
    # S1 D-SNP South growth: +1.5%/month extra from Jan 2026
    if pr == "DSNP" and reg == "South" and t >= 1 and knows("2026-01-01"):
        n = t if cutoff is None else min(t, 6) + max(t - 6, 0) * 0.5
        e["members"] *= 1.015 ** n
    # S2 mid-year sweep (Jul 2026): applies to the full year; Jan-Jun booked as a one-time retro in July
    if reg in ("Central", "East") and m.year == 2026 and cutoff is None:
        adj = -0.025 if reg == "Central" else 0.010
        if t >= 7:
            e["risk"] *= 1 + adj
        if t == 7:
            e["retro"] = adj * 6                   # six months of catch-up, as a share of one month's revenue
    # S3 Central hospital contract, inpatient unit cost +10% from Jul 2026
    if reg == "Central" and t >= 7 and cutoff is None:
        e["inpat_cost"] *= 1.10
    # S4 Part B drug surge from Aug 2026
    if t >= 8 and cutoff is None:
        e["partb"] *= {8: 1.25, 9: 2.05, 10: 2.45}.get(t, 2.45)
    # S5 GLP-1 / specialty uptake in Part D from Mar 2026 (+1.6% per month, capped)
    if t >= 3 and knows("2026-03-01"):
        n = t - 2 if cutoff is None else min(t - 2, 4)
        e["pd_brand"] *= 1 + min(0.016 * n, 0.15)
        e["pd_spec"] *= 1 + min(0.022 * n, 0.20)
    # S6 capitated MSB vendor change (HMO) from Apr 2026
    if pr == "HMO" and t >= 4 and knows("2026-04-01"):
        e["cap_msb"] *= 0.90
    return e

def expected(mk, pr, m):
    reg, contract, county26, _, cost_f = MARKETS[mk]
    _, risk26, reb_pct, ma_prem, cap, adm_f = PRODUCTS[pr]
    yr = m.year
    county = county26 * {2023: 0.885, 2024: 0.917, 2025: 0.951, 2026: 1.0, 2027: 1.048}[yr]
    risk = risk26 * {2023: 1.01, 2024: 1.00, 2025: 1.0, 2026: 1.0, 2027: 0.99}[yr] * (0.996 ** (m.month - 1))
    tf = 1.055 ** (mi(m) / 12.0 - 3.0)       # medical trend, indexed to Jan 2026
    admits = 255.0 * adm_f * ffs_seasonality(m)                          # per 1,000 per year
    cost_per_admit = 15_800 * cost_f * tf
    pdt = 1.08 ** (mi(m) / 12.0 - 3.0)
    return dict(county=county, risk=risk, reb_pct=reb_pct, ma_prem=ma_prem, admits=admits,
                cost_per_admit=cost_per_admit, outpat=272.0 * cost_f * tf * ffs_seasonality(m),
                prof=238.0 * cost_f * tf * ffs_seasonality(m), partb=12.4 * tf, cap=cap * (1.03 ** (mi(m) / 12.0 - 3.0)),
                cap_msb=36.9 * (1.0 if pr != "PPO" else 0.2), ffs_msb=1.7, vbc=29.0 * (1.0 if pr != "PPO" else 0.4) * tf,
                pd_generic=38.0 * pdt * pd_seasonality(m), pd_brand=98.0 * pdt * pd_seasonality(m),
                pd_spec=48.0 * pdt * pd_seasonality(m) * (1.4 if pr == "DSNP" else 1.0),
                pd_subsidy=177.0 * (1.35 if pr == "DSNP" else 1.0) * (1.0 if yr >= 2025 else 0.62),
                pd_member_prem=0.0 if pr == "DSNP" else 5.6, pd_ab=37.7 * (1.0 if pr != "PPO" else 0.6))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Build the component P&L for one "world" (actual or a forecast version)
# MAGIC Part D risk share follows a simplified CMS risk corridor on year-to-date claims against the bid target:
# MAGIC no sharing within ±5%; 50% sharing outside it. This produces the early-year negative / late-year positive pattern seen on the dashboard.

# COMMAND ----------

def build_world(month_list, cutoff=None, noise=True, bias=None, pd_target=None):
    """Returns (drivers_df, components_df) for the given months."""
    b = bias or {}
    drv, comp = [], []
    for p in plans:
        mk, pr = p["tier2_market"], p["product"]
        ytd = {}  # year -> [cum claims, cum target]
        for m in month_list:
            ex, st = expected(mk, pr, m), stories(mk, pr, m, cutoff)
            nz = (lambda s: rng.normal(1.0, s)) if noise else (lambda s: 1.0)
            mm = members_path(mk, pr, m) * st["members"] * nz(0.002) * b.get("members", 1.0)
            risk = ex["risk"] * st["risk"] * nz(0.003)
            v = {}
            v["MA_RAR_COMPUTED"] = ex["county"] * risk * 0.998
            v["PVR_SCALAR_IMPACT"] = -0.00082 * v["MA_RAR_COMPUTED"]
            v["MA_RAR_NONESRD_ADJ"] = 0.0
            v["MA_RAR_ESRD"] = 0.0788 * v["MA_RAR_COMPUTED"] * nz(0.02)
            v["MA_REBATES"] = ex["reb_pct"] * ex["county"] * ex["risk"] * 0.998 * 0.97   # set at bid; not moved by the sweep
            ma_cms = v["MA_RAR_COMPUTED"] + v["MA_RAR_ESRD"] + v["MA_REBATES"]
            v["MSP"] = -0.0042 * ma_cms * nz(0.05)
            v["MA_SEQUESTRATION"] = -0.02 * (ma_cms + v["MSP"])
            v["MA_MEMBER_PREMIUM"] = ex["ma_prem"]
            v["PD_MEMBER_PREMIUM"] = ex["pd_member_prem"]
            v["PD_DIRECT_SUBSIDY"] = ex["pd_subsidy"] * nz(0.004)
            v["PD_REBATES"] = ex["pd_ab"]
            v["PD_SEQUESTRATION"] = -0.02 * (v["PD_DIRECT_SUBSIDY"] + v["PD_REBATES"])
            v["PVR_REVENUE_ADJ"] = -0.50
            v["REVENUE_ADJ"] = 0.30 + st["retro"] * v["MA_RAR_COMPUTED"] / (1 + (st["risk"] - 1)) * 1.0
            # ---- expense ----
            admits_pm = ex["admits"] / 12 / 1000 * nz(0.03)
            v["FFS_INPATIENT"] = admits_pm * ex["cost_per_admit"] * st["inpat_cost"] * nz(0.015) * b.get("ffs", 1.0)
            v["FFS_OUTPATIENT"] = ex["outpat"] * nz(0.015) * b.get("ffs", 1.0)
            v["FFS_PROFESSIONAL"] = ex["prof"] * nz(0.012) * b.get("ffs", 1.0)
            v["FFS_CLAIMS_ADJ"] = 0.83
            v["PARTB_RX_MED_REBATES"] = -0.10 * ex["partb"] * st["partb"] * nz(0.05)
            v["PARTB_NET_PAID"] = ex["partb"] * st["partb"] * nz(0.04)
            v["PARTB_PHARM_REBATES"] = -0.125 * v["PARTB_NET_PAID"] * nz(0.05)
            v["PARTB_QUALITY_NETWORK"] = 0.29
            v["PARTB_GER"] = 0.15
            v["PARTB_PHARM_ADJ"] = -0.09
            v["CAPITATED_MSBS"] = ex["cap_msb"] * st["cap_msb"]
            v["FFS_MSBS"] = ex["ffs_msb"] * nz(0.05)
            v["PROVIDER_CAPITATION"] = ex["cap"]
            v["VBC_INCENTIVES"] = ex["vbc"] * nz(0.03)
            v["PD_GENERIC"] = ex["pd_generic"] * nz(0.015) * b.get("pd", 1.0)
            v["PD_BRAND"] = ex["pd_brand"] * st["pd_brand"] * nz(0.015) * b.get("pd", 1.0)
            v["PD_SPECIALTY"] = ex["pd_spec"] * st["pd_spec"] * nz(0.03) * b.get("pd", 1.0)
            # Part D risk corridor on YTD claims vs bid target
            pd_claims = (v["PD_GENERIC"] + v["PD_BRAND"] + v["PD_SPECIALTY"]) * mm
            target = (pd_target or {}).get((p["plan_id"], m), pd_claims)
            cy = ytd.setdefault(m.year, [0.0, 0.0, 0.0])
            cy[0] += pd_claims; cy[1] += target
            dev = cy[0] - cy[1]
            band = 0.05 * cy[1]
            rs_ytd = 0.5 * (dev - band) if dev > band else (0.5 * (dev + band) if dev < -band else 0.0)
            v["PD_RISK_SHARE"] = (rs_ytd - cy[2]) / mm
            cy[2] = rs_ytd
            drv.append(dict(month=m.date(), plan_id=p["plan_id"], member_months=round(mm), county_rate=ex["county"],
                            risk_score=risk, inpatient_admits=admits_pm * mm))
            for k, pmpm in v.items():
                comp.append((m.date(), p["plan_id"], k, pmpm * mm))
    return pd.DataFrame(drv), pd.DataFrame(comp, columns=["month", "plan_id", "component_code", "amount"])

# Bid targets for Part D (from the expected world without shocks) – used by every world's risk corridor
all_m = list(pd.date_range("2023-01-01", "2027-12-01", freq="MS"))
_, tgt = build_world(all_m, cutoff=pd.Timestamp("2000-01-01"), noise=False)
tgt = tgt[tgt.component_code.isin(["PD_GENERIC", "PD_BRAND", "PD_SPECIALTY"])].groupby(["plan_id", "month"]).amount.sum()
# The bid assumes a flat monthly liability across the year, which is why the corridor accrues negative early and positive late
tgt = tgt.reset_index()
tgt["year"] = pd.to_datetime(tgt.month).dt.year
tgt["amount"] = tgt.groupby(["plan_id", "year"]).amount.transform("mean")
PD_TARGET = {(r.plan_id, pd.Timestamp(r.month)): r.amount for r in tgt.itertuples()}

# COMMAND ----------

# ---------- Actuals ----------
act_months = list(pd.date_range("2023-01-01", ACTUAL_END, freq="MS"))
act_drv, act_comp = build_world(act_months, cutoff=None, noise=True, pd_target=PD_TARGET)

# S7: claims run-out — FFS and Part B paid to date are incomplete for the latest coverage months
completion = {pd.Timestamp("2026-10-01").date(): 0.92, pd.Timestamp("2026-09-01").date(): 0.985}
act_drv["claims_completion_pct"] = act_drv.month.map(completion).fillna(1.0)
act_drv["is_preliminary"] = act_drv.claims_completion_pct < 1.0
ffs_like = ["FFS_INPATIENT", "FFS_OUTPATIENT", "FFS_PROFESSIONAL", "PARTB_NET_PAID", "PARTB_PHARM_REBATES",
            "PARTB_RX_MED_REBATES", "FFS_MSBS", "VBC_INCENTIVES"]
f = act_comp.month.map(completion).fillna(1.0)
act_comp.loc[act_comp.component_code.isin(ffs_like), "amount"] *= f[act_comp.component_code.isin(ffs_like)]
act_drv.loc[:, "inpatient_admits"] *= act_drv.claims_completion_pct
act_drv["load_ts"] = pd.Timestamp("2026-11-12 06:00")

# ---------- Forecast versions ----------
def version(name, created, start, end, cutoff, bias):
    # Build from January of the start year so the Part D corridor accumulates year-to-date correctly,
    # then keep only the version's horizon (the reforecast's Jan-Jun months stand in for actuals-to-date).
    ms = list(pd.date_range(pd.Timestamp(start).replace(month=1), end, freq="MS"))
    d, c = build_world(ms, cutoff=pd.Timestamp(cutoff), noise=False, bias=bias, pd_target=PD_TARGET)
    d = d[pd.to_datetime(d.month) >= pd.Timestamp(start)].copy()
    c = c[pd.to_datetime(c.month) >= pd.Timestamp(start)].copy()
    for df in (d, c):
        df.insert(0, "forecast_version", name)
        df.insert(1, "forecast_created_month", pd.Timestamp(created).date())
    return d, c

fv = [version("BUD2025", "2024-06-01", "2025-01-01", "2025-12-01", "2024-05-01", {"ffs": 0.992, "pd": 0.99}),
      version("BUD2026", "2025-06-01", "2026-01-01", "2026-12-01", "2025-05-01", {"ffs": 0.995, "pd": 0.995}),
      version("RF2026Q3", "2026-07-01", "2026-07-01", "2027-06-01", "2026-06-01", {})]
fc_drv = pd.concat([d for d, _ in fv], ignore_index=True)
fc_comp = pd.concat([c for _, c in fv], ignore_index=True)

dim_forecast_version = pd.DataFrame([
    ("BUD2025", "Budget (bid)", "2024-06-01", "2025-01-01", "2025-12-01", False, "2025 budget aligned to the June 2024 bid; used to back-test accuracy"),
    ("BUD2026", "Budget (bid)", "2025-06-01", "2026-01-01", "2026-12-01", False, "2026 budget aligned to the June 2025 bid"),
    ("RF2026Q3", "Reforecast",  "2026-07-01", "2026-07-01", "2027-06-01", True,  "Q3 2026 reforecast using actuals through June 2026"),
], columns=["forecast_version", "version_type", "created_month", "horizon_start", "horizon_end", "is_latest", "description"])
for c_ in ["created_month", "horizon_start", "horizon_end"]:
    dim_forecast_version[c_] = pd.to_datetime(dim_forecast_version[c_]).dt.date
print("actual components:", act_comp.shape, "| forecast components:", fc_comp.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Business events (candidate explanations)
# MAGIC In the client environment these come from provider-contracting trackers, CMS notices, PBM reports and finance journals.
# MAGIC Some events are real drivers and some are background noise, so the analysis has to weigh candidates rather than accept the first match.

# COMMAND ----------

events = pd.DataFrame([
  ("EV01", "2026-01-01", "South",   None,  "DSNP", "Enrollment",  "Dual-eligible monthly special enrollment driving D-SNP sales in FL and TX",          "MEMBERSHIP,MA_RISK_ADJ_REV,MA_CLAIMS", "Sales operations"),
  ("EV02", "2026-03-01", None,      None,  None,   "Pharmacy",    "GLP-1 and specialty drug uptake rising in Part D (PBM monthly report)",              "PD_CLAIMS,PD_BRAND,PD_SPECIALTY,PD_RISK_SHARE", "PBM report"),
  ("EV03", "2026-04-01", None,      None,  "HMO",  "Vendor",      "New dental/vision vendor for capitated supplemental benefits (lower capitation)",     "CAPITATED_MSBS,MSBS",           "Vendor management"),
  ("EV04", "2026-07-01", "Central", None,  None,   "Provider",    "Hospital system contract renewal in OH and MI; inpatient rates up about 10%",       "FFS_INPATIENT,FFS_CLAIMS,MA_CLAIMS,MA_MER", "Provider contracting"),
  ("EV05", "2026-07-01", None,      None,  None,   "CMS",         "Mid-year risk-score sweep posted (2026 dates of service), with retro adjustment",     "MA_RISK_ADJ_REV,MA_RAR_COMPUTED,REVENUE_ADJ", "CMS MMR / finance"),
  ("EV06", "2026-08-01", None,      None,  None,   "Pharmacy",    "New Part B infusion therapies (anti-amyloid, oncology) launched in network",        "PARTB_NET_PAID,PARTB_PHARMACY,MA_CLAIMS", "Clinical pharmacy"),
  ("EV07", "2026-10-01", None,      None,  None,   "Data",        "October coverage-month claims extracted before run-out; completion about 92%",     "FFS_CLAIMS,PARTB_PHARMACY,MA_CLAIMS", "Data engineering"),
  ("EV08", "2026-02-01", "West",    "CA",  "PPO",  "Marketing",   "Broker incentive campaign for PPO in California",                                    "MEMBERSHIP",                    "Marketing"),
  ("EV09", "2026-05-01", "East",    "NY",  None,   "Clinical",    "Care-management outreach pilot for high-risk members in New York",                  "FFS_INPATIENT",                 "Clinical programs"),
  ("EV10", "2026-09-01", None,      None,  None,   "IT",          "Member portal upgrade released",                                                     "",                              "IT release notes"),
], columns=["event_id", "event_month", "tier1_region", "tier2_market", "product", "event_type", "description", "related_components", "source"])
events["event_month"] = pd.to_datetime(events.event_month).dt.date

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Knowledge-base memos (Phase 3 retrieval)

# COMMAND ----------

docs = [
 ("DOC01", "Forecast methodology – Medicare", "Methodology", "2025-06-15", None,
  "Forecasts are built by plan (tier 4) and rolled up to contract, market and region. Revenue = county rate (non-ESRD basis) x "
  "projected risk score x member months, plus ESRD revenue, MA rebates from the bid, Part D direct subsidy and member premiums, less "
  "2% sequestration on CMS payments. Risk scores decline slightly through the year as new enrollees carry demographic scores. "
  "FFS claims use utilisation x unit cost with 5.5% annual trend. Part D liability is lowest in January and rises through the year; "
  "the Part D risk share accrues on year-to-date claims against the bid with no sharing inside a 5% band and 50% outside it. "
  "Coverage-month claims are not complete until about three months after the month; months below 97% completion are preliminary."),
 ("DOC02", "Q3 2026 reforecast memo", "Forecast memo", "2026-07-08", None,
  "The Q3 reforecast uses actuals through June 2026. Changes versus budget: D-SNP growth in the South continues at half the "
  "first-half pace; Part D brand and specialty PMPM held at the June run-rate (GLP-1 uptake curve uncertain); capitated MSB "
  "savings from the new vendor included. Not included: the mid-year risk-score sweep (not yet received), the Central hospital "
  "contract renewal (still in negotiation) and any change in Part B drug trend."),
 ("DOC03", "Mid-year sweep results – 2026", "CMS revenue memo", "2026-08-05", "Central,East",
  "The July MMR included the mid-year sweep for 2026 dates of service. Central risk scores came in 2.5% below expectation, "
  "mainly from lower chronic-condition capture in new members. East came in 1.0% above. The retro amount for January-June was "
  "booked in July as a one-time revenue adjustment; the new score level applies from July onward. Final sweep for 2026 arrives in 2027."),
 ("DOC04", "Provider contracting update – Central", "Contracting update", "2026-07-30", "Central",
  "The renewal with the largest hospital system in Ohio and Michigan was signed on 24 July 2026, effective 1 July. Inpatient DRG "
  "rates rise about 10%; outpatient and professional rates are unchanged. A value-based arrangement starts in 2027."),
 ("DOC05", "Part B drug trend alert", "Clinical pharmacy memo", "2026-10-14", None,
  "Part B pharmacy spend rose sharply in August-October 2026 after network launch of new infusion therapies (anti-amyloid and two "
  "oncology agents). Site-of-care steering and prior authorisation updates are under review. Manufacturer rebates (ARGUS) cover only "
  "about 12% of the new spend."),
 ("DOC06", "Part D trend note: GLP-1 and specialty", "PBM memo", "2026-06-20", None,
  "GLP-1 claims for the cardiovascular indication and specialty oncology drugs are growing every month since March. Part D risk "
  "share partly offsets claims above the bid outside the 5% corridor. Utilisation management options are being evaluated."),
 ("DOC07", "D-SNP growth – South", "Sales memo", "2026-05-12", "South",
  "Monthly dual-eligible enrollment is running well above plan in Florida and Texas. D-SNP members carry higher risk scores and "
  "higher claims PMPM, so plan-level PMPMs shift with the mix even when each plan is on target."),
 ("DOC08", "Supplemental benefits vendor change", "Vendor memo", "2026-03-20", None,
  "From April 2026 the new dental and vision vendor reduces capitation for HMO plans by about 10%."),
 ("DOC09", "Metric definitions", "Glossary", "2025-06-15", None,
  "Underwriting margin = Total revenue - Total expense. MER = Total expense / Total revenue (MA MER = MA claims / MA premium; "
  "PD MER = PD claims / PD premium). PMPM = amount / member months. 'MA Rebates' are CMS Part C rebate dollars from bidding below "
  "the benchmark, not pharmacy manufacturer rebates. Favourable variance = better for margin."),
]
kb_documents = pd.DataFrame(docs, columns=["doc_id", "title", "doc_type", "effective_date", "scope", "body"])
kb_documents["effective_date"] = pd.to_datetime(kb_documents.effective_date).dt.date

# COMMAND ----------

# MAGIC %md ## 6 · Save as Unity Catalog tables

# COMMAND ----------

save_table(dim_plan, "dim_plan", "4-tier forecast granularity: region > market > contract > plan")
save_table(dim_component, "dim_component", "P&L component hierarchy mirroring the Power BI Forecast Summary")
save_table(dim_forecast_version, "dim_forecast_version", "Forecast versions and horizons")
save_table(act_drv, "fact_actual_drivers", "Actual member months, county rate, risk score, admits, claims completion by plan and coverage month")
save_table(act_comp, "fact_actual_components", "Actual component amounts (USD) by plan and coverage month (long format)")
save_table(fc_drv, "fact_forecast_drivers", "Forecast drivers by version, plan and coverage month")
save_table(fc_comp, "fact_forecast_components", "Forecast component amounts (USD) by version, plan and coverage month")
save_table(events, "fact_business_events", "Business event log used as candidate explanations")
save_table(kb_documents, "kb_documents", "Synthetic memos for retrieval (Phase 3)")

refresh_periods()   # sets REPORT_MONTH / LATEST_FORECAST / BUDGET_VERSION from the new tables
for t in ["dim_plan", "dim_component", "dim_forecast_version", "fact_actual_drivers", "fact_actual_components",
          "fact_forecast_drivers", "fact_forecast_components", "fact_business_events", "kb_documents"]:
    print(f"{t:26s} {spark.table(fqn(t)).count():>8,} rows")
