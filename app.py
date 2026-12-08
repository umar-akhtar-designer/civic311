"""
Civic311 - a resident-facing and city-facing front end for the triage model.

Run:  streamlit run app.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from predict import ABSTAIN_THRESHOLD, log_report, recent_reports, triage  # noqa: E402
from schema import CATEGORY_LABELS  # noqa: E402

st.set_page_config(page_title="Civic311 - Cupertino", page_icon="🏙️", layout="wide")

CSS = """
<style>
  .block-container {padding-top: 2rem; max-width: 1180px;}
  .hero {background: linear-gradient(135deg,#0f2f4f 0%,#1d5b8c 55%,#2a9d8f 100%);
         padding: 26px 30px; border-radius: 18px; color: #fff; margin-bottom: 18px;}
  .hero h1 {margin: 0 0 4px 0; font-size: 2rem; letter-spacing:-.02em;}
  .hero p {margin: 0; opacity: .88; font-size: .95rem;}
  .pill {display:inline-block; padding:3px 11px; border-radius:999px; font-size:.75rem;
         font-weight:600; letter-spacing:.02em;}
  .urgent {background:#fee2e2; color:#991b1b;}
  .routine {background:#e0f2fe; color:#075985;}
  .review {background:#fef3c7; color:#92400e;}
  .ok {background:#dcfce7; color:#166534;}
  .card {border:1px solid #e5e7eb; border-radius:14px; padding:16px 18px; background:#fff;}
  .dept {font-size:1.35rem; font-weight:700; color:#0f2f4f; margin:2px 0 2px;}
  .muted {color:#6b7280; font-size:.85rem;}
  .chip {display:inline-block; background:#eef2ff; color:#3730a3; border-radius:8px;
         padding:3px 9px; margin:2px 4px 2px 0; font-size:.8rem; font-family:ui-monospace;}
  div[data-testid="stMetricValue"] {font-size:1.5rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data
def metrics():
    p = ROOT / "metrics" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


EXAMPLES = [
    "There is a huge pothole on De Anza Blvd right by the library, it bent my rim",
    "The streetlight at Bollinger and Miller has been out for three weeks, it's pitch black at night",
    "Someone dumped a mattress and old tires in the alley behind Main Street",
    "The stop sign at the Monta Vista crosswalk is missing, kids are crossing into traffic",
    "Water is gushing out of a broken pipe near the Quinlan Community Center",
    "The swing at Memorial Park is broken and has a sharp edge",
    "A van with flat tires and expired tags has been parked on Stern Ave since October",
    "Graffiti all over the utility box at Prospect and Stelling",
]


def badge(html, cls):
    return f'<span class="pill {cls}">{html}</span>'


st.markdown(
    """
    <div class="hero">
      <h1>🏙️ Civic311</h1>
      <p>Type a problem the way you'd tell a neighbour. We route it to the right Cupertino
      department, flag how urgent it is, and show the city exactly why.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m = metrics()
tab_report, tab_city, tab_about = st.tabs(["📝 Report an issue", "🏛️ City dashboard", "🔬 How it works"])

# --------------------------------------------------------------------------
with tab_report:
    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.markdown("#### What did you notice?")
        if "report_text" not in st.session_state:
            st.session_state.report_text = EXAMPLES[0]

        cols = st.columns(2)
        for i, ex in enumerate(EXAMPLES):
            if cols[i % 2].button(f"Example {i + 1}", key=f"ex{i}", width="stretch",
                                  help=ex):
                st.session_state.report_text = ex

        text = st.text_area("Describe it in your own words", key="report_text", height=150,
                            label_visibility="collapsed")
        go = st.button("Triage my report  →", type="primary", width="stretch")

        with st.expander("How this is scored"):
            st.caption(
                f"The model abstains (sends to a human) below **{ABSTAIN_THRESHOLD:.0%}** confidence. "
                "On unseen phrasing it is ~84% accurate end-to-end; when it is ≥80% confident it is "
                "~91% accurate. Abstention is a feature, not a bug: a wrong auto-route is worse "
                "than a 2-second human glance."
            )

    with right:
        if go and text.strip():
            with st.spinner("Classifying…"):
                r = triage(text)
            st.session_state.result = r
        r = st.session_state.get("result")

        if r:
            st.markdown("#### Triage result")
            urg = badge("URGENT · same-day", "urgent") if r["urgency"] == "urgent" else badge("Routine", "routine")
            conf_cls = "ok" if not r["needs_human_review"] else "review"
            conf_txt = "Auto-routed" if not r["needs_human_review"] else "Needs human review"
            st.markdown(
                f"""<div class="card">
                <div>{urg} {badge(conf_txt, conf_cls)}</div>
                <div class="dept">{r['department']}</div>
                <div class="muted">{r['label']} · target first response in {r['sla_days']} working day(s)</div>
                </div>""",
                unsafe_allow_html=True,
            )
            st.write("")
            c1, c2 = st.columns(2)
            c1.metric("Confidence", f"{r['confidence']:.0%}")
            c2.metric("Urgency score", f"{r['urgency_probability']:.0%}")
            st.progress(min(1.0, r["confidence"]))

            st.markdown("**Why this department?**")
            if r["explanation"]:
                chips = " ".join(
                    f'<span class="chip">{e["term"]}</span>' for e in r["explanation"][:6]
                )
                st.markdown(chips, unsafe_allow_html=True)
            else:
                st.caption("Explanation unavailable for this model type.")

            if r["duplicates"]:
                st.warning(
                    "**Possible duplicate.** {n} similar report(s) already logged — the city can "
                    "merge these instead of dispatching twice.".format(n=len(r["duplicates"]))
                )
                for d in r["duplicates"]:
                    st.caption(f"· {d['id']} · {d['text'][:90]}… ({d['similarity']:.0%} similar)")

            with st.expander("All candidate categories"):
                for t in r["top3"]:
                    st.progress(min(1.0, t["probability"]),
                                text=f"{t['label']} — {t['probability']:.0%}")

            if st.button("Submit to the city", width="stretch"):
                log_report(r)
                st.success(f"Submitted. Ticket **{r['id']}** routed to {r['department']}.")
        else:
            st.info("Your result will appear here. Try one of the example buttons on the left.")

# --------------------------------------------------------------------------
with tab_city:
    st.markdown("#### Model health (held-out, unseen phrasings)")
    if m:
        t = m["test"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{t['accuracy']:.1%}")
        c2.metric("Macro F1", f"{t['macro_f1']:.1%}")
        c3.metric("Urgency acc.", f"{m['urgency_test']['accuracy']:.1%}")
        c4.metric("Training rows", f"{m['dataset']['rows']:,}")
        st.caption(
            f"Grouped split: {m['dataset']['templates']} templates, none of which crosses a split. "
            f"Deployed model: {m['deployed']}."
        )
    else:
        st.warning("Run `python src/train.py` first.")

    st.divider()
    st.markdown("#### Where the model gets confused")
    cm_path = ROOT / "figures" / "confusion_matrix.png"
    if cm_path.exists():
        st.image(str(cm_path), caption="Rows = what the resident reported, columns = where we routed it",
                 width="stretch")

    st.markdown("#### Live queue")
    rows = recent_reports()
    if rows:
        df = pd.DataFrame(rows)[["id", "created_at", "label", "urgency", "confidence", "department"]]
        df["confidence"] = df["confidence"].map(lambda v: f"{v:.0%}")
        st.dataframe(df.iloc[::-1], width="stretch", hide_index=True)
        st.bar_chart(pd.Series([r["label"] for r in rows]).value_counts())
    else:
        st.caption("No reports submitted in this session yet. Submit one from the first tab.")

    st.divider()
    curve = m.get("abstention_curve", [])
    if curve:
        st.markdown("#### The abstention trade-off")
        st.caption(
            "Instead of always guessing, the city can choose how much work to auto-route. "
            "Higher confidence cut-offs mean fewer auto-routed tickets but fewer mistakes."
        )
        st.dataframe(
            pd.DataFrame(curve).rename(columns={
                "threshold": "Min confidence", "coverage": "Share auto-routed",
                "accuracy_when_answered": "Accuracy on auto-routed"}),
            hide_index=True, width="stretch",
        )

# --------------------------------------------------------------------------
with tab_about:
    st.markdown("### How Civic311 works")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(
            """
**The problem.** Cupertino residents report potholes, dumping, streetlight outages and
more through 311 — but in free text. Someone has to read each one and decide which
department owns it. That is slow, inconsistent, and duplicates get dispatched twice.

**What we built.** Two models trained from scratch, locally, on a labelled corpus of
Cupertino-specific report text:

1. **Category model** — 10 public-works categories → owning department + SLA.
2. **Urgency model** — binary, flags same-day safety risks.

**Why we didn't just call an LLM.** A city cannot send resident text to a third-party
API without a data agreement, cannot audit a black box, and cannot run it offline in
a service counter. A 30k-parameter linear model runs in milliseconds on a laptop,
gives ranked probabilities, and tells you *which words* drove the decision.
            """
        )
    with b:
        st.markdown(
            """
**Modelling choices.**
- Word TF-IDF (1–2 grams) + character TF-IDF (2–5 grams, handles typos).
- Plus an explicit civic **lexicon** so the model generalises to new wording.
- Compared LogisticRegression, LinearSVC, ComplementNB and SGD; tuned `C` by CV.
- **Grouped split by template** so the test set measures generalisation, not memorisation.

**Honest limits.**
- Training text is templated, not scraped from real 311 tickets, so real-world
  accuracy will be lower than 84% until the city supplies a seed set.
- Urgency is coarse; it does not model injury risk or time of day.
- The duplicate detector compares wording, not location — two potholes on the same
  street read as similar.
            """
        )
    st.divider()
    st.caption("Built for Artificiathon 2026 · Cupertino · trained and served locally")
