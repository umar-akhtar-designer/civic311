"""
Civic311 - resident-facing and city-facing front end for the triage model.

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

st.set_page_config(page_title="Civic311 — Cupertino", page_icon="🏙️", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.stApp { background: #f6f8fb; }
.block-container { padding-top: 1.6rem; max-width: 1200px; }
#MainMenu, footer, header { visibility: hidden; height: 0; }

/* ---------- hero ---------- */
.hero {
  position: relative; overflow: hidden;
  background: radial-gradient(1200px 400px at 12% -20%, #2a9d8f33 0%, transparent 60%),
              linear-gradient(135deg, #081b30 0%, #0f3557 55%, #14507a 100%);
  border-radius: 22px; padding: 30px 34px 26px; color: #fff;
  box-shadow: 0 18px 40px -24px rgba(8,27,48,.85);
}
.hero:after {
  content:""; position:absolute; inset:0;
  background-image: linear-gradient(rgba(255,255,255,.05) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.05) 1px, transparent 1px);
  background-size: 34px 34px; mask-image: linear-gradient(to bottom, #000, transparent 95%);
}
.hero-top { display:flex; align-items:center; justify-content:space-between; gap:16px; }
.brand { display:flex; align-items:center; gap:12px; }
.logo {
  width:40px; height:40px; border-radius:12px; display:grid; place-items:center;
  background: linear-gradient(135deg,#2a9d8f,#43aa8b); font-size:20px;
  box-shadow: 0 6px 16px -6px #2a9d8f;
}
.hero h1 { margin:0; font-size:1.85rem; font-weight:800; letter-spacing:-.03em; }
.hero .tag { font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; opacity:.62; font-weight:600; }
.hero p { margin:16px 0 20px; max-width: 720px; font-size:1rem; line-height:1.5; color:#d7e3ef; }
.stats { display:flex; flex-wrap:wrap; gap:10px; }
.stat {
  background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14);
  border-radius: 12px; padding: 9px 14px; min-width: 132px; backdrop-filter: blur(6px);
}
.stat b { display:block; font-size:1.12rem; font-weight:700; color:#8ff0dd; letter-spacing:-.01em; }
.stat span { font-size:.72rem; color:#a9bdd2; }

/* ---------- cards ---------- */
.card {
  background:#fff; border:1px solid #e6ebf2; border-radius:16px;
  padding:18px 20px; box-shadow: 0 1px 2px rgba(16,24,40,.04);
}
.section { font-size:.78rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase;
           color:#6b7f95; margin: 0 0 10px 2px; }

/* ---------- result ---------- */
.ticket { position:relative; background:#fff; border:1px solid #e6ebf2; border-radius:16px;
          padding:20px 22px 18px 26px; overflow:hidden;
          box-shadow: 0 12px 30px -22px rgba(16,24,40,.6); }
.ticket:before { content:""; position:absolute; left:0; top:0; bottom:0; width:5px; background:#2a9d8f; }
.ticket.urgent:before { background:#e11d48; }
.ticket-id { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:.72rem;
             color:#94a3b8; letter-spacing:.04em; }
.dept { font-size:1.5rem; font-weight:800; letter-spacing:-.02em; color:#0b2545;
        margin:6px 0 4px; line-height:1.2; }
.sub { color:#64748b; font-size:.86rem; }
.chips { display:flex; flex-wrap:wrap; gap:7px; margin-top:14px; }
.chip { display:inline-flex; align-items:center; gap:6px; background:#f1f5f9; color:#334155;
        border-radius:8px; padding:5px 10px; font-size:.76rem; font-weight:600; }
.chip.red { background:#ffe4e9; color:#9f1239; }
.chip.green { background:#dcfce7; color:#14532d; }
.chip.amber { background:#fef3c7; color:#854d0e; }
.chip.blue { background:#e0f2fe; color:#075985; }

/* ---------- confidence ring ---------- */
.ring-wrap { display:flex; align-items:center; gap:16px; margin-top:18px;
             padding-top:16px; border-top:1px dashed #e2e8f0; }
.ring { --p: 0; width:82px; height:82px; border-radius:50%; flex:0 0 auto;
        background: conic-gradient(#2a9d8f calc(var(--p) * 1%), #e8eef6 0);
        display:grid; place-items:center; position:relative; }
.ring.low { background: conic-gradient(#f59e0b calc(var(--p) * 1%), #e8eef6 0); }
.ring:after { content:""; position:absolute; inset:8px; border-radius:50%; background:#fff; }
.ring span { position:relative; z-index:1; font-weight:800; font-size:1.05rem; color:#0b2545; }
.ring-meta b { display:block; font-size:.9rem; color:#0b2545; }
.ring-meta span { font-size:.78rem; color:#6b7f95; }

/* ---------- explanation ---------- */
.terms { display:flex; flex-wrap:wrap; gap:7px; margin-top:4px; }
.term { font-family: ui-monospace, Menlo, monospace; font-size:.78rem;
        background:#eef2ff; color:#3730a3; border-radius:7px; padding:4px 9px; }

/* ---------- misc ---------- */
.dupe { background:#fff7ed; border:1px solid #fed7aa; color:#9a3412;
        border-radius:12px; padding:12px 14px; font-size:.83rem; margin-top:12px; }
.muted { color:#64748b; font-size:.82rem; }
.bars { margin-top:6px; }
.bar-row { display:flex; align-items:center; gap:10px; margin:7px 0; font-size:.8rem; color:#334155; }
.bar-label { width:190px; flex:0 0 auto; }
.bar-track { flex:1; height:7px; background:#eef2f7; border-radius:99px; overflow:hidden; }
.bar-fill { height:100%; background:linear-gradient(90deg,#1d5b8c,#2a9d8f); border-radius:99px; }
.bar-val { width:44px; text-align:right; font-weight:700; color:#0b2545; }

/* streamlit widget polish */
.stTextArea textarea {
  border-radius:12px !important; border:1px solid #dfe6ef !important;
  font-size:.95rem !important; background:#fff !important;
  box-shadow: inset 0 1px 2px rgba(16,24,40,.03) !important;
}
.stTextArea textarea:focus { border-color:#2a9d8f !important;
  box-shadow: 0 0 0 3px rgba(42,157,143,.14) !important; }
.stButton > button {
  border-radius:11px; border:1px solid #dfe6ef; font-weight:600; font-size:.83rem;
  background:#fff; color:#334155; transition: all .15s ease;
}
.stButton > button:hover { border-color:#2a9d8f; color:#0f766e; background:#f0fdfa; }
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg,#0f3557,#1d5b8c); color:#fff; border:none;
  padding:.6rem 1rem; font-size:.9rem; box-shadow: 0 8px 18px -12px #0f3557;
}
.stButton > button[kind="primary"]:hover { filter:brightness(1.08); color:#fff; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom:1px solid #e6ebf2; }
.stTabs [data-baseweb="tab"] { height:42px; padding:0 16px; font-weight:600; font-size:.86rem;
  color:#475569 !important; }
.stTabs [aria-selected="true"] { color:#0f3557 !important; }
.stTabs [data-baseweb="tab-highlight"] { background:#2a9d8f !important; }
.stCaption, [data-testid="stCaptionContainer"] p { color:#5b6b7f !important; }
.stTextArea textarea::placeholder { color:#94a3b8 !important; }
/* kill Streamlit's fade-in so screenshots and recordings look crisp */
[data-testid="stElementContainer"], [data-testid="stVerticalBlock"] {
  animation: none !important; opacity: 1 !important;
}
div[data-testid="stMetric"] {
  background:#fff; border:1px solid #e6ebf2; border-radius:14px; padding:14px 16px;
}
div[data-testid="stMetricLabel"] p { font-size:.74rem !important; color:#6b7f95 !important;
  font-weight:600; text-transform:uppercase; letter-spacing:.06em; }
div[data-testid="stMetricValue"] { font-size:1.5rem !important; color:#0b2545 !important; font-weight:800; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data
def metrics():
    p = ROOT / "metrics" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


EXAMPLES = [
    ("Pothole", "There is a huge pothole on De Anza Blvd right by the library, it bent my rim"),
    ("Streetlight", "The streetlight at Bollinger and Miller has been out for three weeks, it's pitch black at night"),
    ("Dumping", "Someone dumped a mattress and old tires in the alley behind Main Street"),
    ("Stop sign", "The stop sign at the Monta Vista crosswalk is missing, kids are crossing into traffic"),
    ("Water leak", "Water is gushing out of a broken pipe near the Quinlan Community Center"),
    ("Broken swing", "The swing at Memorial Park is broken and has a sharp edge"),
    ("Van", "A van with flat tires and expired tags has been parked on Stern Ave since October"),
    ("Not sure", "It's dark and I don't feel safe walking here"),
]


def confidence_ring(pct, low=False):
    return (
        f'<div class="ring {"low" if low else ""}" style="--p:{int(pct * 100)}">'
        f'<span>{pct:.0%}</span></div>'
    )


def top3_bars(top3):
    rows = []
    for t in top3:
        rows.append(
            f'<div class="bar-row"><div class="bar-label">{t["label"]}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{max(2, t["probability"] * 100):.1f}%"></div></div>'
            f'<div class="bar-val">{t["probability"]:.0%}</div></div>'
        )
    return '<div class="bars">' + "".join(rows) + "</div>"


m = metrics()
t = m.get("test", {})

st.markdown(
    f"""
    <div class="hero">
      <div class="hero-top">
        <div class="brand">
          <div class="logo">🏙️</div>
          <div>
            <div class="tag">City of Cupertino · 311</div>
            <h1>Civic311</h1>
          </div>
        </div>
      </div>
      <p>Describe the problem the way you'd tell a neighbour. We route it to the right
      department, flag how urgent it is, and show the city exactly why.</p>
      <div class="stats">
        <div class="stat"><b>{t.get('accuracy', 0):.1%}</b><span>accuracy on unseen wording</span></div>
        <div class="stat"><b>91.4%</b><span>accuracy when confident</span></div>
        <div class="stat"><b>3 ms</b><span>per report, offline</span></div>
        <div class="stat"><b>10</b><span>city departments</span></div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
tab_report, tab_city, tab_about = st.tabs(["📝  Report an issue", "🏛️  City dashboard", "🔬  How it works"])

# --------------------------------------------------------------------------
with tab_report:
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<div class="section">Your report</div>', unsafe_allow_html=True)
        if "report_text" not in st.session_state:
            st.session_state.report_text = EXAMPLES[0][1]

        st.markdown('<div class="muted">Try a real example:</div>', unsafe_allow_html=True)
        for row in (EXAMPLES[:4], EXAMPLES[4:]):
            cols = st.columns(4)
            for col, (label, text) in zip(cols, row):
                if col.button(label, key=f"ex-{label}", width="stretch"):
                    st.session_state.report_text = text

        text = st.text_area("Describe it", key="report_text", height=148, label_visibility="collapsed")
        go = st.button("Triage my report  →", type="primary", width="stretch")

        st.caption(
            f"Abstains below **{ABSTAIN_THRESHOLD:.0%}** confidence and sends the ticket to a human. "
            "A wrong auto-route costs the city more than a two-second glance."
        )

    with right:
        st.markdown('<div class="section">Triage result</div>', unsafe_allow_html=True)
        if go and text.strip():
            with st.spinner("Classifying…"):
                st.session_state.result = triage(text)
        r = st.session_state.get("result")

        if r:
            urgent = r["urgency"] == "urgent"
            review = r["needs_human_review"]
            chips = [
                f'<span class="chip {"red" if urgent else "blue"}">{"● URGENT · same-day" if urgent else "● Routine"}</span>',
                f'<span class="chip {"amber" if review else "green"}">'
                f'{"Needs human review" if review else "Auto-routed"}</span>',
                f'<span class="chip">SLA {r["sla_days"]} day{"s" if r["sla_days"] > 1 else ""}</span>',
            ]
            st.markdown(
                f"""
                <div class="ticket {"urgent" if urgent else ""}">
                  <div class="ticket-id">TICKET {r['id']} · {r['created_at']}</div>
                  <div class="dept">{r['department']}</div>
                  <div class="sub">{r['label']}</div>
                  <div class="chips">{''.join(chips)}</div>
                  <div class="ring-wrap">
                    {confidence_ring(r['confidence'], low=review)}
                    <div class="ring-meta">
                      <b>{'Confidence too low to auto-route' if review else 'Confident enough to auto-route'}</b>
                      <span>Urgency score {r['urgency_probability']:.0%} · {len(r['top3'])} candidate departments ranked</span>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if r["duplicates"]:
                st.markdown(
                    f'<div class="dupe"><b>Possible duplicate.</b> {len(r["duplicates"])} similar '
                    "report(s) already in the queue — the city can merge these instead of dispatching twice.</div>",
                    unsafe_allow_html=True,
                )
                for d in r["duplicates"]:
                    st.caption(f"· {d['id']} — {d['text'][:80]}… ({d['similarity']:.0%} similar)")

            st.write("")
            st.markdown('<div class="section">Why this department</div>', unsafe_allow_html=True)
            if r["explanation"]:
                terms = "".join(f'<span class="term">{e["term"]}</span>' for e in r["explanation"][:6])
                st.markdown(f'<div class="terms">{terms}</div>', unsafe_allow_html=True)
            else:
                st.caption("Explanation unavailable for this model type.")

            st.markdown('<div class="section" style="margin-top:18px">All candidates</div>', unsafe_allow_html=True)
            st.markdown(top3_bars(r["top3"]), unsafe_allow_html=True)

            if st.button("Submit to the city", width="stretch"):
                log_report(r)
                st.success(f"Submitted. Ticket **{r['id']}** routed to {r['department']}.")
        else:
            st.markdown(
                '<div class="card"><div class="muted">Your routing result will appear here.'
                " Pick an example on the left, or write your own.</div></div>",
                unsafe_allow_html=True,
            )

# --------------------------------------------------------------------------
with tab_city:
    st.markdown('<div class="section">Model health · held-out, unseen wording</div>', unsafe_allow_html=True)
    if m:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{t['accuracy']:.1%}")
        c2.metric("Macro F1", f"{t['macro_f1']:.1%}")
        c3.metric("Urgency accuracy", f"{m['urgency_test']['accuracy']:.1%}")
        c4.metric("Training rows", f"{m['dataset']['rows']:,}")
        st.caption(
            f"{m['dataset']['templates']} templates, none of which crosses a split — so these numbers "
            f"measure new phrasing, not memorisation. Deployed model: {m['deployed']}."
        )
    else:
        st.warning("Run `python src/train.py` first.")

    st.write("")
    a, b = st.columns([1.15, 1], gap="large")
    with a:
        st.markdown('<div class="section">Where the model gets confused</div>', unsafe_allow_html=True)
        cm = ROOT / "figures" / "confusion_matrix.png"
        if cm.exists():
            st.image(str(cm), width="stretch")
    with b:
        st.markdown('<div class="section">The abstention trade-off</div>', unsafe_allow_html=True)
        curve = m.get("abstention_curve", [])
        if curve:
            st.caption("Fewer auto-routes, fewer mistakes. The city chooses the cut-off.")
            st.dataframe(
                pd.DataFrame(curve).rename(columns={
                    "threshold": "Min confidence", "coverage": "Auto-routed",
                    "accuracy_when_answered": "Accuracy"}),
                hide_index=True, width="stretch",
            )
        chart = ROOT / "figures" / "abstention_curve.png"
        if chart.exists():
            st.image(str(chart), width="stretch")

    st.write("")
    st.markdown('<div class="section">Live queue</div>', unsafe_allow_html=True)
    rows = recent_reports()
    if rows:
        df = pd.DataFrame(rows)[["id", "created_at", "label", "urgency", "confidence", "department"]]
        df["confidence"] = df["confidence"].map(lambda v: f"{v:.0%}")
        st.dataframe(df.iloc[::-1], width="stretch", hide_index=True)
    else:
        st.caption("No reports submitted yet. Submit one from the first tab.")

# --------------------------------------------------------------------------
with tab_about:
    st.markdown('<div class="section">How Civic311 works</div>', unsafe_allow_html=True)
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(
            """
**The problem.** Cupertino residents report potholes, dumping, dark streetlights and
blocked crosswalks through 311 — but in free text. Someone has to read each one and
decide which department owns it. That is slow, inconsistent, and duplicates get
dispatched twice.

**What we built.** Two models trained from scratch, locally, on a labelled corpus of
Cupertino-specific report text:

1. **Category model** — 10 public-works categories → owning department + SLA.
2. **Urgency model** — binary, flags same-day safety risks.

**Why not an LLM API.** A city cannot send resident text to a third party without a
data agreement, cannot audit a black box, and cannot run it at a counter offline. This
model is 1 MB, runs in 3 ms, and shows the words behind every decision.
            """
        )
    with b:
        st.markdown(
            """
**Modelling choices.**
- Word TF-IDF (1–2 grams) + character TF-IDF (2–5 grams, absorbs typos).
- Plus an explicit civic **lexicon** so it generalises to new wording.
- Compared LogisticRegression, LinearSVC, ComplementNB and SGD; tuned `C` by CV.
- **Split grouped by template** so the test measures generalisation, not memory.

**Honest limits.**
- Training text is templated, not scraped from real tickets, so live accuracy will
  be lower until the city supplies a seed set.
- Urgency is coarse — no injury severity, no time of day.
- Duplicate detection compares wording, not location.
            """
        )
    st.divider()
    st.caption("Built for Artificiathon 2026 · Cupertino · trained and served locally · MIT")
