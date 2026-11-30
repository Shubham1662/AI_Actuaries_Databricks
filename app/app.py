"""Forecast Intelligence — Databricks App (Streamlit).
Tabs: Issues & explanations · Ask (chat over tools) · What-if · Approvals (human-in-the-loop).
Runs as the app's service principal; grant it SELECT on the schema, EXECUTE on the fi_* functions,
MODIFY on gold_recommendations / recommendation_audit, and CAN QUERY on the model endpoint."""
import os, json
import pandas as pd
import streamlit as st
from databricks import sql
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config

CAT, SCH = os.getenv("FI_CATALOG", "workspace"), os.getenv("FI_SCHEMA", "forecast_intel")
LLM = os.getenv("FI_LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")
FQ = lambda t: f"{CAT}.{SCH}.{t}"
cfg = Config()
st.set_page_config(page_title="Forecast Intelligence", layout="wide")

@st.cache_resource
def conn():
    return sql.connect(server_hostname=cfg.host, http_path=f"/sql/1.0/warehouses/{os.getenv('DATABRICKS_WAREHOUSE_ID')}",
                       credentials_provider=lambda: cfg.authenticate)

def q(query, params=None):
    with conn().cursor() as c:
        c.execute(query, params or {})
        return c.fetchall_arrow().to_pandas()

def run(statement, params=None):
    """v2: for UPDATE / INSERT (no result set to fetch)."""
    with conn().cursor() as c:
        c.execute(statement, params or {})

st.title("Forecast Intelligence — Summit Medicare")
tab1, tab2, tab3, tab4 = st.tabs(["Issues & explanations", "Ask", "What-if", "Approvals"])

with tab1:
    issues = q(f"""SELECT p.priority, p.component_name AS line, concat(p.level, ': ', p.member) AS where_, p.impact_usd,
                          e.headline, e.what_happened, e.drivers_json, e.caveats, e.grounding_pass, p.issue_id
                   FROM {FQ('gold_issue_priority')} p JOIN {FQ('gold_llm_explanations')} e USING (issue_id)
                   ORDER BY p.priority, p.priority_score DESC""")
    for r in issues.itertuples():
        with st.expander(f"{r.priority} · {r.headline}"):
            st.write(r.what_happened)
            for d in json.loads(r.drivers_json):
                badge = {"DATA_SUPPORTED": "🟢 Data-supported", "POSSIBLE_EXPLANATION": "🟡 Possible explanation", "HYPOTHESIS": "⚪ Hypothesis"}[d["evidence_type"]]
                st.markdown(f"**{badge}** — {d['statement']}")
            if json.loads(r.caveats):
                st.warning(" ".join(json.loads(r.caveats)))
            st.caption(f"Numbers validated against evidence: {'yes' if r.grounding_pass else 'NO — review'}")

with tab2:
    st.caption("Answers use governed tools only (Unity Catalog functions). Every number comes from a tool.")
    question = st.text_input("Ask about the forecast", "Why is Central margin below forecast?")
    if st.button("Ask") and question:
        client = WorkspaceClient().serving_endpoints.get_open_ai_client()
        tools = {"fi_top_issues": "SELECT * FROM {f}(8)", "fi_margin_bridge": "SELECT * FROM {f}('Region','Central','Month')"}
        context = {name: q(tpl.format(f=FQ(name))).to_dict(orient="records") for name, tpl in tools.items()}
        docs = q(f"SELECT * FROM {FQ('fi_search_docs')}(:qq)", {"qq": question}).to_dict(orient="records")
        ans = client.chat.completions.create(model=LLM, temperature=0, messages=[
            {"role": "system", "content": "Answer only from the tool results. Copy numbers exactly. Label statements DATA_SUPPORTED, "
                                          "POSSIBLE_EXPLANATION or HYPOTHESIS. If the data does not answer the question, say so."},
            {"role": "user", "content": f"Question: {question}\nTool results: {json.dumps(context, default=str)}\nDocuments: {json.dumps(docs, default=str)}"}])
        st.markdown(ans.choices[0].message.content)
        st.caption("For multi-step questions, deploy the supervisor agent from notebook 31 and call it here instead.")

with tab3:
    c1, c2, c3 = st.columns(3)
    region = c1.selectbox("Region", ["All", "East", "Central", "South", "West"])
    risk = c1.slider("Risk score change %", -5.0, 5.0, 0.0, 0.1) / 100
    ip = c2.slider("Inpatient unit cost change %", -10.0, 15.0, 0.0, 0.5) / 100
    partb = c2.slider("Part B drug change %", -50.0, 150.0, 0.0, 5.0) / 100
    pdc = c3.slider("Part D brand+specialty change %", -10.0, 15.0, 0.0, 0.5) / 100
    mem = c3.slider("Membership change %", -10.0, 10.0, 0.0, 0.5) / 100
    res = q(f"SELECT * FROM {FQ('fi_what_if')}(:r, :m, :rs, :ip, :pb, :pd)",
            {"r": None if region == "All" else region, "m": mem, "rs": risk, "ip": ip, "pb": partb, "pd": pdc}).iloc[0]
    k1, k2 = st.columns(2)
    k1.metric("Margin, Nov 2026 – Jun 2027", f"${res.scenario_margin/1e6:,.1f}M", f"{(res.scenario_margin-res.baseline_margin)/1e6:+,.1f}M vs reforecast")
    k2.metric("MER", f"{res.scenario_mer:.1%}", f"{(res.scenario_mer-res.baseline_mer)*100:+.2f} pts", delta_color="inverse")
    st.caption("Deterministic scenario on the RF2026Q3 baseline. The Part D risk-share offset is approximate.")

with tab4:
    recs = q(f"SELECT rec_id, title, owner, impact_type, expected_impact_usd, rationale, assumptions, status, reviewer, decision_comment FROM {FQ('gold_recommendations')} ORDER BY rec_id")
    st.dataframe(recs, hide_index=True, use_container_width=True)
    pending = recs[recs.status.isin(["Pending review", "Needs more evidence"])]
    if len(pending):
        rid = st.selectbox("Recommendation", pending.rec_id)
        decision = st.radio("Decision", ["Approved", "Rejected", "Needs more evidence"], horizontal=True)
        comment = st.text_area("Reason (required)")
        user = st.context.headers.get("X-Forwarded-Email", "unknown")       # the signed-in user, forwarded by Databricks Apps
        if st.button("Record decision", disabled=not comment):
            run(f"UPDATE {FQ('gold_recommendations')} SET status=:d, reviewer=:u, decision_ts=current_timestamp(), decision_comment=:c WHERE rec_id=:r",
              {"d": decision, "u": user, "c": comment, "r": rid})
            run(f"INSERT INTO {FQ('recommendation_audit')} (rec_id, decision, reviewer, comment, decision_ts) VALUES (:r, :d, :u, :c, current_timestamp())", {"r": rid, "d": decision, "u": user, "c": comment})
            st.success(f"{rid} → {decision} by {user}")
