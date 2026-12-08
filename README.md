# Civic311

**Free-text 311 reports → the right Cupertino department, in milliseconds, with the reasoning shown.**

Built for **Artificiathon 2026** (Monta Vista AI, Cupertino).

**Code:** https://github.com/umar-akhtar-designer/civic311
**One-page report:** `submission/Civic311_Report.pdf` · **Thumbnail:** `submission/thumbnail.png` · **Video script:** `DEMO_SCRIPT.md`

Millions of residents describe civic problems the way they'd tell a neighbour: *"huge pothole on De Anza, bent my rim."* Someone at the city still has to read that, decide it's Public Works - Streets, judge whether it's a safety emergency, and check whether it's a duplicate. Civic311 does that instantly with two models we trained ourselves, and it is honest about when it doesn't know.

---

## Results (held-out, unseen phrasing)

| Metric | Value |
|---|---|
| Category accuracy | **84.4%** |
| Category macro-F1 | **84.5%** |
| Urgency accuracy | **83.2%** |
| Auto-routed at ≥80% confidence | 87% of reports |
| Accuracy on those auto-routed | **91.4%** |
| Training rows / templates | 2,179 / 260 |
| Inference latency | ~3 ms, CPU, offline |

**The important part:** the test set is split **by template**, so no test sentence shares its wording with any training sentence. These numbers measure generalisation to new phrasing, not memorisation. A naive row-wise split scores 99% and means nothing.

### Abstention curve

| Min confidence | Share auto-routed | Accuracy on auto-routed |
|---|---|---|
| 0.0 | 100% | 84.4% |
| 0.6 | 93% | 89.0% |
| 0.8 | 87% | 91.4% |
| 0.9 | 85% | 92.0% |

A city can dial this. Wrong auto-routes cost more than a two-second human glance, so the app abstains below 55% and says "needs human review".

---

## What it does

1. Resident types a report in plain language (typos, caps, panic all fine).
2. **Category model** → one of 10 public-works categories → owning department + SLA.
3. **Urgency model** → routine vs same-day safety risk.
4. **Explanation** → the exact words/phrases that drove the routing decision.
5. **Duplicate detection** → cosine similarity against the live queue, so the city can merge instead of dispatching twice.
6. **City dashboard** → model health, confusion matrix, live queue, abstention trade-off.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/generate_dataset.py    # build the labelled corpus
python src/train.py               # train + evaluate, writes models/ metrics/ figures/
streamlit run app.py              # http://localhost:8501
```

Single report from the CLI:

```bash
python src/predict.py "water is gushing from a broken pipe near the Quinlan center"
```

## Repo layout

```
src/schema.py            categories -> department + SLA mapping (auditable)
src/generate_dataset.py  260 hand-written report templates, Cupertino streets,
                         template-grouped + category-stratified split
src/lexicon.py           explicit civic vocabulary features (generalisation)
src/train.py             model comparison, tuning, evaluation, figures
src/predict.py           inference: routing, urgency, explanation, duplicates
app.py                   Streamlit app (resident + city views)
metrics/                 metrics.json, per-class table, confusion matrix CSV
figures/                 confusion matrix PNG
REPORT.md                one-page technical report
MODEL_CARD.md            intended use, limits, ethical notes
DEMO_SCRIPT.md           90-second video script
```

## Modelling in one paragraph

Word TF-IDF (1–2 grams) + character TF-IDF (2–5 grams, which absorbs typos) + 10 dense features from a hand-written civic lexicon, feeding a class-balanced multinomial logistic regression. We benchmarked LogisticRegression, LinearSVC, ComplementNB and SGD; tuned `C ∈ {1,3,10,30,100}` with 5-fold CV; kept LR because it is within 1.4 points of the best model on validation and uniquely gives calibrated probabilities (needed for abstention) and signed coefficients (needed for explanations). Urgency is a second binary LR on the same features.

## Honest limitations

- Training text is **templated**, not scraped from real 311 tickets (privacy + no public bulk feed). Expect a drop on live data until the city contributes a seed set.
- Urgency is coarse: no injury severity, no time-of-day, no location risk model.
- Duplicate detection compares wording, not geography.
- English only.

## Why not an LLM API?

A city can't ship resident text to a third-party API without a data agreement, can't audit a black box, and can't run it at a service counter offline. This model is ~1 MB, runs in 3 ms on a laptop, and every decision can be explained word by word.

## Data & privacy

No real resident reports, names, addresses or personal data are used. Streets and landmarks are public geography. Submitted demo reports are stored locally in `storage/reports.jsonl` and never leave the machine.

## License

MIT.
