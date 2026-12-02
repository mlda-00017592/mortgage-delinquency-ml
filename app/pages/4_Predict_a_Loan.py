import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import COLORS, F, MODEL_FILES, licence_note, load_calibrated, load_csv, load_meta, load_model, page_header

page_header("Predict a Loan", "Fill in an application as it looks on origination day → risk gauge, plain-English explanation and what-if scenarios",
            icon="🔮")
meta = load_meta()
pmms = load_csv("pmms_monthly.csv").dropna()
latest = pmms.iloc[-1]
BASE = meta["test_prevalence"]
FINAL = meta["final_model"]
cal = load_calibrated()

STATES = sorted(["AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "GU", "HI", "IA", "ID", "IL", "IN", "KS", "KY", "LA",
                 "MA", "MD", "ME", "MI", "MN", "MO", "MS", "MT", "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA",
                 "PR", "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VI", "VT", "WA", "WI", "WV", "WY"])
PRESETS = {
    "✏️ Custom": None,
    "🟢 Prime family buyer": dict(fico=790, dti=28, nb=2, fthb="N", upb=350000, ltv=75, cltv=75, mi=0, rate=6.6, purpose="P", occ="P", ptype="SF", state="CA"),
    "🟡 First-time buyer, low down payment": dict(fico=700, dti=43, nb=1, fthb="Y", upb=280000, ltv=97, cltv=97, mi=35, rate=7.1, purpose="P", occ="P", ptype="PU", state="TX"),
    "🔴 Layered risk cash-out": dict(fico=640, dti=49, nb=1, fthb="N", upb=220000, ltv=80, cltv=95, mi=0, rate=7.9, purpose="C", occ="P", ptype="MH", state="FL"),
    "🏢 Investor condo": dict(fico=760, dti=35, nb=1, fthb="N", upb=260000, ltv=75, cltv=75, mi=0, rate=7.4, purpose="P", occ="I", ptype="CO", state="FL"),
}
preset = st.radio("Start from a ready-made profile or build your own", list(PRESETS), horizontal=True)
p = PRESETS[preset] or dict(fico=720, dti=38, nb=1, fthb="N", upb=300000, ltv=80, cltv=80, mi=0, rate=round(float(latest.pmms_30y), 2),
                            purpose="P", occ="P", ptype="SF", state="TX")

with st.form("loan"):
    st.markdown("**👤 Borrower**")
    c1, c2, c3, c4 = st.columns(4)
    fico = c1.slider("Credit score (FICO)", 580, 850, p["fico"])
    dti = c2.slider("Debt-to-income %", 1, 65, p["dti"])
    nb = c3.selectbox("Number of borrowers", [1, 2, 3, 4], index=p["nb"] - 1)
    fthb = c4.selectbox("First-time homebuyer", ["N", "Y"], index=["N", "Y"].index(p["fthb"]))
    st.markdown("**💵 Loan**")
    c1, c2, c3, c4 = st.columns(4)
    upb = c1.number_input("Loan amount ($)", 30000, 1500000, p["upb"], 5000)
    ltv = c2.slider("Loan-to-value %", 5, 97, p["ltv"])
    cltv = c3.slider("Combined LTV % (incl. 2nd lien)", 5, 105, p["cltv"])
    mi = c4.selectbox("Mortgage insurance %", [0, 6, 12, 18, 25, 30, 35], index=[0, 6, 12, 18, 25, 30, 35].index(p["mi"]))
    c1, c2, c3, c4 = st.columns(4)
    term = c1.selectbox("Term (months)", [360, 240, 180, 120], index=0)
    rate = c2.number_input("Note rate %", 1.5, 12.0, float(p["rate"]), 0.125)
    purpose = c3.selectbox("Purpose", ["P", "C", "N"], index=["P", "C", "N"].index(p["purpose"]),
                           format_func={"P": "Purchase", "C": "Cash-out refi", "N": "No-cash-out refi"}.get)
    channel = c4.selectbox("Channel", ["R", "B", "C"], format_func={"R": "Retail", "B": "Broker", "C": "Correspondent"}.get)
    st.markdown("**🏡 Property**")
    c1, c2, c3, c4 = st.columns(4)
    occ = c1.selectbox("Occupancy", ["P", "I", "S"], index=["P", "I", "S"].index(p["occ"]),
                       format_func={"P": "Primary residence", "I": "Investor", "S": "Second home"}.get)
    ptype = c2.selectbox("Property type", ["SF", "PU", "CO", "MH", "CP"], index=["SF", "PU", "CO", "MH", "CP"].index(p["ptype"]),
                         format_func={"SF": "Single-family", "PU": "PUD", "CO": "Condo", "MH": "Manufactured", "CP": "Co-op"}.get)
    units = c3.selectbox("Units", [1, 2, 3, 4])
    state = c4.selectbox("State", STATES, index=STATES.index(p["state"]))
    c1, c2, c3 = st.columns(3)
    val = c1.selectbox("Valuation", ["2", "1", "4"], format_func={"2": "Full appraisal", "1": "Appraisal waiver (ACE)", "4": "ACE + property data"}.get)
    prog = c2.selectbox("Special programme", ["None", "H", "F", "R"], format_func={"None": "None", "H": "Home Possible", "F": "HFA Advantage", "R": "Refi Possible"}.get)
    pm30 = c3.number_input("Market rate PMMS 30y % (for SATO)", 1.0, 12.0, float(round(latest.pmms_30y, 2)), 0.01)
    submitted = st.form_submit_button("🔮 Estimate risk", type="primary", width="stretch")

spread15 = float(latest.pmms_30y - latest.pmms_15y)


def score(raw: dict) -> float:
    X = F.prepare_single(raw, pmms_30y=pm30, pmms_15y=pm30 - spread15)
    return float(cal.predict_proba(X)[:, 1][0])


def raw_threshold_to_pd() -> float:
    try:
        c = cal.calibrated_classifiers_[0].calibrators[0]
        return float(c.predict(np.array([meta["thresholds"][FINAL]]))[0])
    except Exception:  # pragma: no cover
        return 3 * BASE


if submitted or "last_raw" in st.session_state:
    if submitted:
        st.session_state["last_raw"] = dict(fico=fico, dti=dti, num_borrowers=nb, first_time_homebuyer=fthb, orig_upb=upb, ltv=ltv,
                                            cltv=max(cltv, ltv), mi_pct=mi, orig_term=term, orig_rate=rate, loan_purpose=purpose,
                                            channel=channel, occupancy=occ, property_type=ptype, num_units=units, state=state,
                                            valuation_method=val, special_program=prog, super_conforming="N", seller_name="OTHER", in_msa=1)
    raw = st.session_state["last_raw"]
    pd_ = score(raw)
    flag_pd = raw_threshold_to_pd()
    band, colour = (("HIGH — refer to manual review", "#e63946") if pd_ >= flag_pd else
                    ("ELEVATED — above average", "#f4a261") if pd_ > BASE else ("LOW — below average", "#2a9d8f"))

    st.divider()
    g, t = st.columns([1, 1.25])
    top = max(0.12, pd_ * 1.3)
    gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=pd_ * 100, number={"suffix": " %", "valueformat": ".2f", "font": {"size": 46}},
        delta={"reference": BASE * 100, "valueformat": ".2f", "suffix": " pp vs avg", "increasing": {"color": "#e63946"}, "decreasing": {"color": "#2a9d8f"}},
        title={"text": "Probability of 90+ days late within 24 months"},
        gauge={"axis": {"range": [0, top * 100], "ticksuffix": "%"}, "bar": {"color": colour, "thickness": .3},
               "steps": [{"range": [0, BASE * 100], "color": "#d8f3dc"}, {"range": [BASE * 100, flag_pd * 100], "color": "#ffe8cc"},
                         {"range": [flag_pd * 100, top * 100], "color": "#fde2e4"}],
               "threshold": {"line": {"color": "#1d3557", "width": 4}, "value": flag_pd * 100}}))
    gauge.update_layout(height=330, margin=dict(t=60, b=10, l=30, r=30))
    g.plotly_chart(gauge, width="stretch")

    # ---- "why" analysis: change one factor group to a typical-loan value and measure the PD change ----
    typical = {"Credit score (FICO)": dict(fico=756), "Debt-to-income": dict(dti=38),
               "Leverage (LTV / CLTV / MI)": dict(ltv=77, cltv=77, mi_pct=0), "Number of borrowers": dict(num_borrowers=2),
               "First-time buyer": dict(first_time_homebuyer="N"), "Occupancy": dict(occupancy="P"), "Loan purpose": dict(loan_purpose="P"),
               "Property type / units": dict(property_type="SF", num_units=1), "Rate vs market (SATO)": dict(orig_rate=pm30 if raw["orig_term"] > 180 else pm30 - spread15),
               "Loan amount": dict(orig_upb=268000), "State": dict(state="TX"), "Channel": dict(channel="R"),
               "Valuation method": dict(valuation_method="2"), "Special programme": dict(special_program="None"), "Term": dict(orig_term=360)}
    contrib = {}
    for name, ref in typical.items():
        alt = {**raw, **ref}
        if alt == raw:
            continue
        contrib[name] = pd_ - score(alt)
    cs = pd.Series(contrib).sort_values()
    cs = cs[cs.abs() > 1e-4]  # hide changes below 0.01 pp (numerical noise)
    ups, downs = cs[cs > 0].sort_values(ascending=False), cs[cs < 0]

    # ---- plain-English explainer ----
    ratio = pd_ / BASE
    lines = [f"This application has an estimated **{pd_:.2%}** chance of becoming 90+ days delinquent within two years — "
             f"**{ratio:.1f}×** the average 2023 Freddie Mac loan ({BASE:.2%})."]
    if len(ups):
        lines.append("The biggest factors **pushing risk up** are " + ", ".join(f"**{k}** (+{v * 100:.2f} pp)" for k, v in ups.head(3).items()) + ".")
    if len(downs):
        lines.append("Factors **holding risk down** are " + ", ".join(f"**{k}** ({v * 100:.2f} pp)" for k, v in downs.head(3).items()) + ".")
    if pd_ >= flag_pd:
        lines.append("➡️ The model would **flag this file for manual underwriting review** (its score is above the review threshold chosen on 2022 validation data, which flags about 5 % of 2023 loans).")
    elif pd_ > BASE:
        lines.append("➡️ Not flagged, but riskier than average — worth checking reserves and income stability.")
    else:
        lines.append("➡️ Below-average risk — a standard approval path would be appropriate.")
    pills = "".join(f'<span class="pill up">▲ {k}</span>' for k in ups.head(3).index) + "".join(f'<span class="pill down">▼ {k}</span>' for k in downs.head(3).index)
    t.markdown(f'<div class="explain"><h4>🧠 Risk explainer</h4><p style="font-size:1.25rem;font-weight:700;color:{colour};margin:.2rem 0 .6rem 0">{band}</p>'
               f'{pills}</div>', unsafe_allow_html=True)
    t.markdown("\n\n".join(lines))
    t.caption("How it works: each factor group is reset to the value of a typical loan and the change in predicted probability is measured "
              "(a one-at-a-time sensitivity analysis on the calibrated LightGBM). It describes the model, not causation.")

    tab1, tab2, tab3, tab4 = st.tabs(["📊 What drives this score", "🔁 What-if scenarios", "🤖 All three models", "🗂️ Compare applications"])
    with tab1:
        fig = go.Figure(go.Bar(x=cs.values * 100, y=cs.index, orientation="h",
                               marker_color=["#e63946" if v > 0 else "#2a9d8f" for v in cs.values],
                               text=[f"{v * 100:+.2f} pp" for v in cs.values], textposition="outside"))
        fig.update_layout(title="Contribution of each factor vs a typical loan (percentage points of PD)", height=max(300, 34 * len(cs)),
                          xaxis_title="Change in probability of default (pp)", plot_bgcolor="white", margin=dict(l=10))
        st.plotly_chart(fig, width="stretch")
    with tab2:
        scen = {"Current application": raw}
        if raw["fico"] < 810:
            scen[f"FICO +40 → {min(850, raw['fico'] + 40)}"] = {**raw, "fico": min(850, raw["fico"] + 40)}
        if raw["dti"] > 20:
            scen[f"DTI −10 → {raw['dti'] - 10}%"] = {**raw, "dti": raw["dti"] - 10}
        if raw["ltv"] > 60:
            nl = raw["ltv"] - 10
            scen[f"Bigger down payment: LTV → {nl}%"] = {**raw, "ltv": nl, "cltv": max(nl, raw["cltv"] - 10), "mi_pct": raw["mi_pct"] if nl > 80 else 0}
        if raw["num_borrowers"] == 1:
            scen["Add a co-borrower"] = {**raw, "num_borrowers": 2}
        mk = pm30 if raw["orig_term"] > 180 else pm30 - spread15
        if abs(raw["orig_rate"] - mk) > 0.1:
            scen[f"Rate at market ({mk:.2f}%)"] = {**raw, "orig_rate": round(mk, 3)}
        if raw["loan_purpose"] == "C":
            scen["Purchase instead of cash-out"] = {**raw, "loan_purpose": "P"}
        rows = [{"Scenario": k, "PD": score(v)} for k, v in scen.items()]
        sdf = pd.DataFrame(rows); sdf["Change vs current"] = sdf.PD - pd_
        fig = go.Figure(go.Bar(x=sdf.Scenario, y=sdf.PD * 100, marker_color=["#1d3557"] + ["#2a9d8f" if d < 0 else "#e63946" for d in sdf["Change vs current"][1:]],
                               text=[f"{v:.2%}" for v in sdf.PD], textposition="outside"))
        fig.add_hline(y=BASE * 100, line_dash="dash", line_color="grey", annotation_text="2023 average")
        fig.update_layout(title="How would the risk change?", yaxis_title="Probability of default (%)", height=380, plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch")
        best = sdf.iloc[1:].sort_values("PD").head(1)
        if len(best):
            st.success(f"💡 The single most effective change would be **{best.Scenario.iloc[0]}**: risk falls from {pd_:.2%} to {best.PD.iloc[0]:.2%}.")
    with tab3:
        X = F.prepare_single(raw, pmms_30y=pm30, pmms_15y=pm30 - spread15)
        probs = {m: float(load_model(m).predict_proba(X)[:, 1][0]) for m in MODEL_FILES}
        fig = go.Figure(go.Bar(x=list(probs), y=list(probs.values()), marker_color=[COLORS[m] for m in probs],
                               text=[f"{v:.1%}" for v in probs.values()], textposition="outside"))
        for i, m in enumerate(probs):
            fig.add_shape(type="line", x0=i - .4, x1=i + .4, y0=meta["thresholds"][m], y1=meta["thresholds"][m], line=dict(dash="dash", color="black"))
        fig.update_layout(title="Raw risk score of each tuned model (dashed line = its flagging threshold)", yaxis_tickformat=".0%", height=380, plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch")
        agree = sum(probs[m] >= meta["thresholds"][m] for m in probs)
        st.info(f"{agree} of 3 models would flag this loan. Raw scores are class-weighted (inflated) — they rank loans but are not probabilities; "
                "the gauge uses the calibrated final model.")
        with st.expander("Model-ready features for this application"):
            st.dataframe(X.T.rename(columns={0: "value"}).astype(str))
    with tab4:
        hist = st.session_state.setdefault("history", [])
        label = st.text_input("Name this application", value=f"Application {len(hist) + 1}")
        if st.button("➕ Add to comparison"):
            hist.append({"name": label, "PD": pd_, "band": band.split(" —")[0], "FICO": raw["fico"], "DTI": raw["dti"], "LTV": raw["ltv"],
                         "Borrowers": raw["num_borrowers"], "Purpose": raw["loan_purpose"], "Occupancy": raw["occupancy"], "Rate": raw["orig_rate"]})
        if hist:
            h = pd.DataFrame(hist)
            fig = go.Figure(go.Bar(x=h.name, y=h.PD * 100, text=[f"{v:.2%}" for v in h.PD], textposition="outside",
                                   marker_color=["#e63946" if v >= flag_pd else "#f4a261" if v > BASE else "#2a9d8f" for v in h.PD]))
            fig.add_hline(y=BASE * 100, line_dash="dash", line_color="grey", annotation_text="average")
            fig.update_layout(height=340, yaxis_title="PD (%)", plot_bgcolor="white")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(h.style.format({"PD": "{:.2%}"}), hide_index=True, width="stretch")
            if st.button("🗑️ Clear comparison"):
                st.session_state["history"] = []
                st.rerun()
        else:
            st.caption("Score a few different applications and add them here to compare them side by side.")
licence_note()
