"""
Inference engine for Civic311.

Loads the two locally-trained models and turns a free-text resident report
into an actionable triage record: owning department, response SLA, urgency,
confidence, a plain-language explanation, and possible duplicate reports.
"""

import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse

from schema import CATEGORY_LABELS, DEPARTMENTS, SLA_DAYS

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
STORE = ROOT / "storage"
STORE.mkdir(exist_ok=True)
LOG = STORE / "reports.jsonl"

# Below this probability the app routes to a human instead of guessing.
ABSTAIN_THRESHOLD = 0.55
# Cosine similarity above which two reports are treated as the same issue.
DUPLICATE_THRESHOLD = 0.62

_cache = {}


def _load():
    if "cat" not in _cache:
        _cache["cat"] = joblib.load(MODELS / "category_model.joblib")
        _cache["urg"] = joblib.load(MODELS / "urgency_model.joblib")
    return _cache["cat"], _cache["urg"]


def _explain(pipe, text, class_index, k=6):
    """Top positive n-gram contributions for the predicted class."""
    try:
        transformers = pipe.named_steps["features"]
        clf = pipe.named_steps["clf"]
        row = transformers.transform([text])
        names = transformers.get_feature_names_out()
        coef = clf.coef_[class_index]
        contrib = np.asarray(row.multiply(coef).todense()).ravel()
        idx = np.argsort(contrib)[::-1][:k]
        out = []
        for i in idx:
            if contrib[i] <= 0:
                break
            name = str(names[i])
            for pref in ("lexicon__", "word__", "char__"):
                name = name.replace(pref, "topic: " if pref == "lexicon__" else "")
            if len(name) < 3:
                continue
            out.append({"term": name, "weight": round(float(contrib[i]), 3)})
        return out
    except Exception:
        return []


def _similarity(text, recent):
    """Cosine similarity between the new report and stored ones."""
    if not recent:
        return []
    pipe, _ = _load()
    tf = pipe.named_steps["features"].transformer_list[0][1]
    vecs = tf.transform([text] + [r["text"] for r in recent])
    vecs = sparse.csr_matrix(vecs)
    norms = np.sqrt(vecs.multiply(vecs).sum(axis=1)).A.ravel()
    norms[norms == 0] = 1e-9
    new = vecs[0].toarray().ravel() / norms[0]
    sims = (vecs[1:].toarray() @ new) / norms[1:]
    hits = []
    for r, s in zip(recent, sims):
        if s >= DUPLICATE_THRESHOLD:
            hits.append({"id": r.get("id"), "text": r["text"], "category": r.get("category"),
                         "similarity": round(float(s), 3)})
    hits.sort(key=lambda d: -d["similarity"])
    return hits[:3]


def recent_reports(limit=200):
    if not LOG.exists():
        return []
    rows = []
    for line in LOG.read_text().splitlines()[-limit:]:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def log_report(record):
    with LOG.open("a") as f:
        f.write(json.dumps(record) + "\n")


def triage(text: str, remember: bool = False) -> dict:
    cat_pipe, urg_pipe = _load()
    text = (text or "").strip()
    if not text:
        raise ValueError("empty report")

    proba = cat_pipe.predict_proba([text])[0]
    classes = list(cat_pipe.classes_)
    order = np.argsort(proba)[::-1]
    top = [{"category": classes[i],
            "label": CATEGORY_LABELS[classes[i]],
            "probability": round(float(proba[i]), 4)} for i in order[:3]]

    best = classes[order[0]]
    confidence = float(proba[order[0]])
    urgent_proba = float(urg_pipe.predict_proba([text])[0][list(urg_pipe.classes_).index("urgent")])

    result = {
        "category": best,
        "label": CATEGORY_LABELS[best],
        "department": DEPARTMENTS[best],
        "sla_days": SLA_DAYS[best],
        "confidence": round(confidence, 4),
        "needs_human_review": confidence < ABSTAIN_THRESHOLD,
        "top3": top,
        "urgency": "urgent" if urgent_proba >= 0.5 else "routine",
        "urgency_probability": round(urgent_proba, 4),
        "explanation": _explain(cat_pipe, text, int(order[0])),
        "duplicates": _similarity(text, recent_reports()),
        "text": text,
        "id": f"C-{int(time.time() * 1000) % 10_000_000}",
        "created_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    if remember:
        log_report(result)
    return result


if __name__ == "__main__":
    import sys
    msg = " ".join(sys.argv[1:]) or "There is a huge pothole on De Anza Blvd near the library"
    r = triage(msg)
    print(json.dumps({k: v for k, v in r.items() if k != "text"}, indent=2))
