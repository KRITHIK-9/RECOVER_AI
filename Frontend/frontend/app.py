import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(page_title="RecoverAI - Agentic Payment Recovery", page_icon="💳", layout="wide",
                   initial_sidebar_state="expanded")

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
APPROACH_COLORS = {"A: Rule-based (fixed retry)": "#94A3B8", "B: ML-only (risk tier)": "#60A5FA",
                   "C: Hybrid agentic (RecoverAI)": "#10B981"}
OUTCOME_COLORS = {"RECOVERED": "#10B981", "NOT_RECOVERED": "#EF4444", "ESCALATED": "#F59E0B"}

st.markdown("""
<style>
.main-header {font-size: 2.2rem; font-weight: 700; color: #1E293B; margin-bottom: 0.1rem;}
.sub-header {font-size: 1.05rem; color: #64748B; margin-bottom: 1rem;}
.sim-banner {background:#FEF3C7; border:1px solid #F59E0B; color:#92400E; padding:.7rem 1rem; border-radius:6px;
             font-size:.9rem; margin-bottom:1rem;}
.timeline {display:flex; flex-wrap:wrap; gap:6px; align-items:center; background:#F8FAFC; padding:10px; border-radius:8px;
           border:1px solid #E2E8F0; margin-bottom:12px; font-size:.8rem; font-weight:600; color:#334155;}
.timeline span.arrow {color:#94A3B8;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- API helpers
def api(method, path, **kw):
    try:
        r = requests.request(method, f"{BACKEND_URL}{path}", timeout=kw.pop("timeout", 600), **kw)
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot reach the backend at {BACKEND_URL}. Start it with `python -m uvicorn backend.app:app` "
                 f"(see README) and refresh this page.")
        st.stop()
    return r


def detail(r):
    try:
        return r.json().get("detail", r.text)
    except Exception:
        return r.text


health = api("GET", "/api/health").json()

# ----------------------------------------------------------------------------- header
st.markdown('<div class="main-header">💳 RecoverAI Agentic Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">ML failure prediction · failure diagnosis · Gemini recovery agent · '
            'deterministic policy gate · human review · approach comparison</div>', unsafe_allow_html=True)
st.markdown(f"""<div class="sim-banner">⚠️ <strong>Simulation notice:</strong> recovery outcomes are produced by a
probabilistic simulator (provider: <b>{health.get('payment_provider')}</b>). No real money moves. Razorpay Test Mode,
when enabled, only creates test orders / payment links.</div>""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- sidebar
st.sidebar.header("📁 Dataset & Agent Control")
source = st.sidebar.radio("Input source", ["Default 20,000-transaction dataset", "Upload custom CSV"])
uploaded = st.sidebar.file_uploader("Payments CSV", type=["csv"]) if source == "Upload custom CSV" else None
max_attempts = st.sidebar.slider("Max recovery attempts per transaction", 1, 3, 2)
llm_ok = health.get("llm_configured", False)
use_llm = st.sidebar.toggle("Use Gemini agent", value=llm_ok, disabled=not llm_ok,
                            help="Needs LLM_API_KEY in .env. Without it the deterministic rule engine decides.")
run_eval = st.sidebar.toggle("Compare rule-based vs ML-only vs agentic", value=True)
run_btn = st.sidebar.button("🚀 Run agentic recovery pipeline", type="primary")

st.sidebar.divider()
st.sidebar.caption("System status")
st.sidebar.markdown(f"- Gemini: **{'configured' if llm_ok else 'not configured (rule engine)'}**\n"
                    f"- Model: `{health.get('llm_model')}`\n"
                    f"- Provider: **{health.get('payment_provider')}**\n"
                    f"- Leakage mode: **{health.get('leakage_mode')}**")

if run_btn:
    if source == "Upload custom CSV" and not uploaded:
        st.sidebar.error("Choose a CSV file first.")
        st.stop()
    params = {"max_attempts": max_attempts, "use_llm": str(use_llm).lower(), "run_evaluation": str(run_eval).lower()}
    with st.spinner("Running: profile → train → predict → diagnose → agent + policy gate → evaluate → save audit trail…"):
        files = {"file": (uploaded.name, uploaded.getvalue(), "text/csv")} if uploaded else None
        r = api("POST", "/api/analyze", params=params, files=files)
    if r.status_code != 200:
        st.error(f"Pipeline failed: {detail(r)}")
        st.stop()
    st.session_state["summary"] = r.json()
    st.cache_data.clear()
    st.success("Pipeline finished.")

if "summary" not in st.session_state:
    r = api("GET", "/api/analysis/latest")
    if r.status_code == 200:
        st.session_state["summary"] = r.json()
    else:
        st.info("👈 Click **Run agentic recovery pipeline** in the sidebar to start (about 15–30 seconds for 20,000 rows).")
        st.stop()

S = st.session_state["summary"]
DS = S["dataset_id"]
rev = S["revenue_metrics"]
prof = S["profile"]
st.caption(f"Dataset **{S['filename']}** (`{DS}`) · run {S.get('run_at', '')} · agent mode: **{S.get('agent_mode')}** · "
           f"max attempts {S.get('max_attempts')}")


@st.cache_data(ttl=30)
def get_json(path, params=None):
    r = requests.get(f"{BACKEND_URL}{path}", params=params, timeout=120)
    return r.json() if r.status_code == 200 else None


tabs = st.tabs(["📊 Overview", "⚖️ Approach Comparison", "🎯 Strategies", "🤖 Model & Explainability",
                "🛡️ Policy & Safety", "🧑‍⚖️ Human Review", "⚠️ Risk & Diagnosis", "🔎 Transaction Explorer"])

# ============================================================================= 1 overview
with tabs[0]:
    st.subheader("Revenue impact")
    c = st.columns(4)
    c[0].metric("Revenue at risk (failed payments)", f"${rev['revenue_at_risk']:,.2f}")
    c[1].metric("Revenue recovered", f"${rev['revenue_recovered']:,.2f}", f"{rev['revenue_recovery_rate']:.1f}% of at-risk")
    c[2].metric("Still at risk", f"${rev['remaining_revenue_at_risk']:,.2f}")
    c[3].metric("Awaiting human review", f"{rev['escalated_transactions']}", f"${rev['escalated_amount']:,.2f}",
                delta_color="off")
    c = st.columns(4)
    c[0].metric("Transactions", f"{rev['total_transactions']:,}")
    c[1].metric("Failed payments", f"{rev['failed_transactions']:,}", f"{rev['failure_rate']:.1f}% failure rate",
                delta_color="off")
    c[2].metric("Recovered payments", f"{rev['recovered_transactions']:,}", f"{rev['recovery_rate']:.1f}% recovery rate")
    c[3].metric("Executed attempts", f"{rev['total_attempts']:,}",
                f"{rev['total_attempts'] / max(rev['failed_transactions'], 1):.2f} per failed payment", delta_color="off")
    st.divider()
    a, b = st.columns(2)
    with a:
        st.markdown("**Outcome of failed payments**")
        od = rev.get("outcome_distribution", {})
        if od:
            fig = px.pie(names=list(od), values=list(od.values()), hole=0.45, color=list(od),
                         color_discrete_map=OUTCOME_COLORS)
            st.plotly_chart(fig)
    with b:
        st.markdown("**Revenue ($)**")
        fig = px.bar(x=["At risk", "Recovered", "Escalated", "Still at risk"],
                     y=[rev["revenue_at_risk"], rev["revenue_recovered"], rev["escalated_amount"],
                        rev["remaining_revenue_at_risk"]],
                     color=["At risk", "Recovered", "Escalated", "Still at risk"],
                     color_discrete_sequence=["#F59E0B", "#10B981", "#FBBF24", "#EF4444"],
                     labels={"x": "", "y": "Amount ($)"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig)
    with st.expander("Pipeline timings & LLM usage"):
        st.json({"timings": S.get("timings"), "llm_usage": S.get("llm_usage")})

# ============================================================================= 2 comparison
with tabs[1]:
    st.subheader("Rule-based vs ML-only vs Hybrid agentic recovery")
    st.caption("Same failed transactions, same simulator and seed, same attempt budget. A and B run without the policy "
               "gate (like conventional systems); their actions are audited afterwards to measure policy violations.")
    with st.expander("Re-run comparison with other settings"):
        x1, x2, x3 = st.columns(3)
        e_att = x1.slider("Max attempts", 1, 3, int(S.get("max_attempts", 2)), key="eatt")
        e_pop = x2.selectbox("Population", ["test", "all_failed"],
                             help="test = failed payments in the model's held-out test split")
        e_llm = x3.toggle("Agent uses Gemini", value=False, disabled=not llm_ok, key="ellm")
        if st.button("Run comparison"):
            with st.spinner("Evaluating…"):
                r = api("POST", "/api/evaluate", params={"dataset_id": DS, "max_attempts": e_att, "population": e_pop,
                                                         "use_llm": str(e_llm).lower()})
            if r.status_code == 200:
                S["evaluation"] = r.json()
                st.session_state["summary"] = S
            else:
                st.error(detail(r))
    ev = S.get("evaluation") or get_json("/api/evaluation/latest", {"dataset_id": DS})
    if not ev:
        st.info("No comparison yet. Enable the comparison toggle and run the pipeline, or use the button above.")
    else:
        rows = []
        for k, m in ev["approaches"].items():
            rows.append({"Approach": m["label"], "Eligible": m["eligible_transactions"],
                         "Recovered": m["recovered_transactions"], "RSR %": m["RSR"], "ASR %": m["ASR"],
                         "Revenue recovered": m["TRR"], "RRR %": m["RRR"], "Attempts/txn (RAC)": m["RAC"],
                         "Revenue/attempt (RDE)": m["RDE"], "Policy violations %": m["PVR"],
                         "Policy rejections %": "N/A" if m["PRR"] is None else m["PRR"], "Escalated %": m["ESC"],
                         "Exceptions %": m["ER"]})
        df_ev = pd.DataFrame(rows)
        st.caption(f"{ev['eligible_transactions']} failed payments ({ev['population']}) · max {ev['max_attempts']} "
                   f"attempts · outcomes: {ev['outcome_source']} · agent used LLM: {ev['agent_used_llm']}")
        st.dataframe(df_ev, hide_index=True)
        g1, g2, g3 = st.columns(3)
        for col, metric, title in [(g1, "RSR %", "Recovery success rate (%)"), (g2, "Revenue/attempt (RDE)",
                                   "Revenue recovered per attempt ($)"), (g3, "Policy violations %",
                                   "Executed actions violating policy (%)")]:
            fig = px.bar(df_ev, x="Approach", y=metric, color="Approach", color_discrete_map=APPROACH_COLORS,
                         title=title, text=metric)
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
            col.plotly_chart(fig)
        st.markdown("**Recovery success rate by diagnosed failure cause (%)**")
        bc = ev.get("recovery_rate_by_cause", {})
        long = [{"Cause": f"{cause} (n={v['count']})", "Approach": ev["approaches"][k]["label"], "RSR %": v[k]}
                for cause, v in bc.items() for k in ("A_RULE_BASED", "B_ML_ONLY", "C_AGENTIC")]
        if long:
            fig = px.bar(pd.DataFrame(long), x="Cause", y="RSR %", color="Approach", barmode="group",
                         color_discrete_map=APPROACH_COLORS)
            st.plotly_chart(fig)
        st.caption("RSR = recovered / eligible failed payments · ASR = successful / executed attempts · RRR = recovered "
                   "revenue / revenue at risk · RAC = executed attempts per payment · RDE = recovered revenue per "
                   "attempt · PVR = executed actions that break policy · PRR = agent proposals rejected by the gate.")

# ============================================================================= 3 strategies
with tabs[2]:
    st.subheader("Recovery strategy performance (per executed attempt)")
    strat = rev.get("strategy_analytics", {})
    if strat:
        df_s = pd.DataFrame([{"Action": k, "Attempts": v["attempts"], "Successful": v["successful_recoveries"],
                              "Success rate %": v["recovery_rate"], "Revenue recovered": v["revenue_recovered"]}
                             for k, v in strat.items()])
        st.dataframe(df_s, hide_index=True)
        a, b = st.columns(2)
        a.plotly_chart(px.bar(df_s, x="Action", y="Attempts", color="Action", title="Executed attempts"))
        b.plotly_chart(px.bar(df_s, x="Action", y="Success rate %", color="Action", title="Success rate per attempt (%)"))

# ============================================================================= 4 model
with tabs[3]:
    m = S["model_metrics"]
    st.subheader(f"Selected model: {S['selected_model']}")
    st.caption(f"Target: {S.get('prediction_target')} · evaluated on a held-out test split · "
               f"failure base rate {m.get('positive_rate', 0):.1%}")
    c = st.columns(6)
    for col, (label, key) in zip(c, [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
                                     ("F1", "f1_score"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc")]):
        col.metric(label, f"{m.get(key, 0):.3f}")
    st.info("On imbalanced payment data, precision, recall, F1 and PR-AUC matter more than accuracy. "
            "Post-outcome fields are excluded, so scores reflect what can be predicted before a payment completes.")
    a, b = st.columns(2)
    with a:
        st.markdown("**Candidate models**")
        st.dataframe(pd.DataFrame([{"Model": n, **{k: v[k] for k in ["accuracy", "precision", "recall", "f1_score",
                                                                     "roc_auc", "pr_auc"]}}
                                   for n, v in S["candidate_models"].items()]), hide_index=True)
        st.markdown("**Confusion matrix (selected model)**")
        st.plotly_chart(px.imshow(m["confusion_matrix"], x=["Pred. Success", "Pred. Failed"],
                                  y=["Actual Success", "Actual Failed"], text_auto=True, color_continuous_scale="Blues"))
    with b:
        fi = S.get("feature_importance", {})
        if fi:
            st.markdown("**Global feature importance**")
            fig = px.bar(x=list(fi.values())[::-1], y=list(fi.keys())[::-1], orientation="h",
                         labels={"x": "Share of importance", "y": ""})
            st.plotly_chart(fig)
        st.markdown(f"**Leakage audit** (mode: `{S.get('leakage_mode')}`)")
        st.dataframe(pd.DataFrame(S.get("leakage_report", [])), hide_index=True)

# ============================================================================= 5 policy
with tabs[4]:
    st.subheader("Deterministic policy enforcement")
    st.caption("The agent only proposes actions. Every proposal is checked by code before execution: "
               "APPROVED → executed, REJECTED → agent must choose again, ESCALATED → human review.")
    ps = get_json("/api/policy/summary", {"dataset_id": DS}) or {}
    c = st.columns(4)
    v = ps.get("verdicts", {})
    c[0].metric("Proposals checked", f"{ps.get('total_proposals', 0):,}")
    c[1].metric("Approved", f"{v.get('APPROVED', 0):,}")
    c[2].metric("Rejected", f"{v.get('REJECTED', 0):,}", f"{ps.get('policy_rejection_rate', 0)}% rejection rate",
                delta_color="off")
    c[3].metric("Escalated", f"{v.get('ESCALATED', 0):,}")
    a, b = st.columns(2)
    with a:
        rules = ps.get("rules_triggered", {})
        if rules:
            st.plotly_chart(px.bar(x=list(rules), y=list(rules.values()), labels={"x": "Rule", "y": "Times triggered"},
                                   title="Rules triggered"))
        else:
            st.caption("No rule was triggered in this run.")
    with b:
        bs = ps.get("by_source", {})
        if bs:
            st.markdown("**Verdicts by who proposed the action**")
            st.dataframe(pd.DataFrame(bs).fillna(0).astype(int).T)
        if not llm_ok:
            st.caption("Without a Gemini key, proposals come from the rule engine, which is already policy-aware, "
                       "so rejections are rare. With Gemini enabled, the gate catches non-compliant LLM proposals.")
    st.markdown("**Recent rejected / escalated proposals**")
    recent = (get_json("/api/policy/decisions", {"dataset_id": DS, "verdict": "REJECTED", "limit": 100}) or []) + \
             (get_json("/api/policy/decisions", {"dataset_id": DS, "verdict": "ESCALATED", "limit": 100}) or [])
    if recent:
        st.dataframe(pd.DataFrame(recent), hide_index=True)
    st.divider()
    st.markdown("**Policy configuration** (saved to `config/policy.json`; applies to the next run)")
    pol = get_json("/api/policy") or {}
    with st.form("policy_form"):
        f = st.columns(4)
        max_att = f[0].number_input("Max attempts / transaction", 1, 10, int(pol.get("max_attempts_per_transaction", 3)))
        max_retry = f[1].number_input("Max RETRY_PAYMENT / transaction", 0, 10,
                                      int(pol.get("max_retry_payment_per_transaction", 2)))
        window = f[2].number_input("Recovery window (hours)", 1.0, 720.0, float(pol.get("recovery_window_hours", 72)))
        limit = f[3].number_input("Auto-recovery amount limit", 1.0, 1e9, float(pol.get("auto_recovery_amount_limit", 1000)))
        block = st.checkbox("Block repeating an action that already failed", value=bool(pol.get("block_repeat_failed_actions", True)))
        if st.form_submit_button("Save policy"):
            r = api("PUT", "/api/policy", json={"max_attempts_per_transaction": int(max_att),
                                                "max_retry_payment_per_transaction": int(max_retry),
                                                "recovery_window_hours": float(window),
                                                "auto_recovery_amount_limit": float(limit),
                                                "block_repeat_failed_actions": block})
            if r.status_code == 200:
                st.cache_data.clear()
                st.success("Policy saved. Re-run the pipeline to apply it.")
            else:
                st.error(detail(r))
    with st.expander("Action eligibility by failure cause & scheduled delays"):
        st.json({"ineligible_actions_by_cause": pol.get("ineligible_actions_by_cause"),
                 "action_delay_hours": pol.get("action_delay_hours")})

# ============================================================================= 6 human review
with tabs[5]:
    st.subheader("Human review queue")
    st.caption("Cases the policy engine escalated (e.g. amount above the auto-recovery limit). Approving executes the "
               "proposed action; every other policy rule still applies.")
    esc = get_json("/api/escalations", {"dataset_id": DS}) or []
    if not esc:
        st.success("Nothing to review.")
    else:
        df_e = pd.DataFrame(esc)
        st.dataframe(df_e[["id", "transaction_id", "amount", "failure_reason", "proposed_action", "status",
                           "resolution_outcome", "reason"]], hide_index=True)
        pending = df_e[df_e["status"] == "PENDING"]
        if len(pending):
            with st.form("review"):
                sel = st.selectbox("Escalation", pending["id"].tolist(),
                                   format_func=lambda i: f"{i} · ${pending.set_index('id').loc[i, 'amount']:,.2f}")
                decision = st.radio("Decision", ["APPROVE", "REJECT"], horizontal=True)
                note = st.text_input("Reviewer note")
                if st.form_submit_button("Submit decision"):
                    r = api("POST", f"/api/escalations/{sel}/resolve", json={"decision": decision, "reviewer_note": note})
                    if r.status_code == 200:
                        res = r.json()
                        st.success(f"{res['status']} · outcome: {res.get('resolution_outcome')}")
                        st.cache_data.clear()
                    else:
                        st.error(detail(r))

# ============================================================================= 7 risk & diagnosis
with tabs[6]:
    a, b = st.columns(2)
    with a:
        st.subheader("Predicted failure-risk tiers")
        rd = rev.get("risk_distribution", {})
        st.plotly_chart(px.bar(x=list(rd), y=list(rd.values()), color=list(rd),
                               color_discrete_map={"LOW": "#10B981", "MEDIUM": "#F59E0B", "HIGH": "#EF4444"},
                               labels={"x": "Risk tier", "y": "Transactions"}))
        st.caption("Risk tiers come from the model's failure score (LOW < 0.30 ≤ MEDIUM < 0.70 ≤ HIGH; configurable "
                   "with RISK_LOW_THRESHOLD / RISK_HIGH_THRESHOLD). Class-balanced models give relative risk scores.")
    with b:
        st.subheader("Diagnosed failure causes")
        reasons = prof.get("failure_reason_distribution", {})
        if reasons:
            st.plotly_chart(px.pie(names=list(reasons), values=list(reasons.values()), hole=0.35))
    fm = prof.get("failures_by_payment_method", {})
    if fm:
        st.plotly_chart(px.bar(pd.DataFrame(fm), barmode="group", title="Payment status by payment method"))

# ============================================================================= 8 explorer
with tabs[7]:
    st.subheader("Transaction explorer & agent decision trace")
    f1, f2, f3, f4 = st.columns(4)
    risk_f = f1.selectbox("Risk", ["All", "HIGH", "MEDIUM", "LOW"])
    status_f = f2.selectbox("Payment status", ["Failed", "All", "Success"])
    outcome_f = f3.selectbox("Recovery outcome", ["All", "RECOVERED", "NOT_RECOVERED", "ESCALATED"])
    search = f4.text_input("Transaction ID contains")
    params = {"dataset_id": DS, "limit": 1000}
    if risk_f != "All":
        params["risk_level"] = risk_f
    if status_f != "All":
        params["payment_status"] = status_f
    if outcome_f != "All":
        params["recovery_status"] = outcome_f
    if search.strip():
        params["search"] = search.strip()
    data = get_json("/api/transactions", params) or {"transactions": [], "total_count": 0}
    if not data["transactions"]:
        st.info("No matching transactions.")
    else:
        df_t = pd.DataFrame(data["transactions"])
        st.caption(f"Showing {len(df_t)} of {data['total_count']:,} matching transactions")
        st.dataframe(df_t[["transaction_id", "amount", "payment_method", "failure_probability", "risk_level",
                           "failure_reason", "recommended_action", "number_of_attempts", "policy_rejections",
                           "decision_source", "recovery_status", "recovered_amount"]], hide_index=True)
        tid = st.selectbox("Inspect transaction", df_t["transaction_id"].tolist())
        d = get_json(f"/api/recovery/{tid}")
        if d:
            st.markdown('<div class="timeline">1. Observe <span class="arrow">➔</span> 2. ML risk '
                        '<span class="arrow">➔</span> 3. Diagnose <span class="arrow">➔</span> 4. Agent proposes '
                        '<span class="arrow">➔</span> 5. Policy gate <span class="arrow">➔</span> 6. Tool executes '
                        '<span class="arrow">➔</span> 7. Observe & re-evaluate <span class="arrow">➔</span> '
                        '8. Outcome logged</div>', unsafe_allow_html=True)
            a, b = st.columns(2)
            with a:
                st.markdown(f"**Transaction:** `{d['transaction_id']}` · **Amount:** ${d['amount']:,.2f}")
                st.markdown(f"**Method / bank:** {d['payment_method']} · {d['bank']}")
                st.markdown(f"**Gateway:** {d['gateway']} ({d['gateway_status']}) · **Network:** {d['network_type']}")
                st.markdown(f"**Prior retries:** {d['retry_count']} · **Status:** {d['actual_payment_status']}")
                st.markdown("**ML contributing factors:**")
                for fct in d.get("contributing_factors", []):
                    st.markdown(f"• {fct}")
            with b:
                st.markdown(f"**Failure score:** `{d['failure_probability'] * 100:.1f}%` · **Risk:** `{d['risk_level']}`")
                st.markdown(f"**Diagnosed cause:** `{d['failure_reason']}`")
                st.markdown(f"**Final action:** `{d['recommended_action']}` · **Decided by:** `{d['decision_source']}`")
                st.markdown(f"**Outcome:** `{d['recovery_status']}` · **Recovered:** ${d['recovered_amount']:,.2f}")
                st.markdown(f"**Attempts:** {d['number_of_attempts']} · **Policy rejections:** {d['policy_rejections']}")
                if d.get("reevaluation_result"):
                    st.caption(d["reevaluation_result"])
            st.info(f"💡 **Agent rationale:** {d['agent_reasoning']}")
            if d.get("policy_decisions"):
                st.markdown("**Policy gate decisions**")
                st.dataframe(pd.DataFrame(d["policy_decisions"])[["attempt_number", "proposal_number", "proposed_by",
                                                                  "action", "verdict", "rules_violated", "reason"]],
                             hide_index=True)
            if d.get("attempts"):
                st.markdown("**Executed attempts**")
                for att in d["attempts"]:
                    icon = "🟢" if att["result_status"] == "RECOVERED" else "🔴"
                    st.markdown(f"- Attempt #{att['attempt_number']}: {icon} `{att['action']}` → **{att['result_status']}** "
                                f"(${att['recovered_amount']:,.2f}) · {att.get('provider')} · _{att['message']}_")
            if d.get("escalation"):
                st.warning(f"Escalated: {d['escalation']['reason']} · status **{d['escalation']['status']}**")
            with st.expander("Full decision trace (JSON)"):
                st.json(get_json(f"/api/agent/trace/{tid}") or d)
